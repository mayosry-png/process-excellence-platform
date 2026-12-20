"""SQLite storage: schema, connections and the few writes the pipeline needs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id     TEXT NOT NULL,
    activity    TEXT NOT NULL,
    ts          TEXT NOT NULL,
    end_ts      TEXT,
    resource    TEXT,
    priority    TEXT NOT NULL DEFAULT 'normal',
    UNIQUE (case_id, activity, ts, resource)
);

CREATE INDEX IF NOT EXISTS idx_events_case ON events (case_id);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events (ts);
CREATE INDEX IF NOT EXISTS idx_events_activity ON events (activity);

CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    kind        TEXT NOT NULL,
    payload     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS risk_scores (
    case_id     TEXT PRIMARY KEY,
    scored_at   TEXT NOT NULL,
    risk        REAL NOT NULL,
    band        TEXT NOT NULL,
    drivers     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS findings (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    generated_at TEXT NOT NULL,
    markdown     TEXT NOT NULL
);
"""

EVENT_COLUMNS = ["case_id", "activity", "ts", "end_ts", "resource", "priority"]


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a connection, creating the database file and schema if needed."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def insert_events(conn: sqlite3.Connection, events: pd.DataFrame) -> int:
    """Insert events, skipping exact duplicates. Returns the number inserted."""
    if events.empty:
        return 0
    rows = [
        (
            str(row.case_id),
            str(row.activity),
            str(row.ts),
            None if pd.isna(row.end_ts) else str(row.end_ts),
            None if pd.isna(row.resource) else str(row.resource),
            str(row.priority),
        )
        for row in events[EVENT_COLUMNS].itertuples(index=False)
    ]
    before = conn.total_changes
    conn.executemany(
        "INSERT OR IGNORE INTO events (case_id, activity, ts, end_ts, resource, priority) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    return conn.total_changes - before


def fetch_events(conn: sqlite3.Connection) -> pd.DataFrame:
    """Read the whole event log as a typed DataFrame."""
    df = pd.read_sql_query(
        "SELECT case_id, activity, ts, end_ts, resource, priority FROM events ORDER BY case_id, ts",
        conn,
    )
    for column in ("ts", "end_ts"):
        df[column] = pd.to_datetime(df[column], errors="coerce")
    df["priority"] = df["priority"].fillna("normal")
    return df


def record_run(conn: sqlite3.Connection, started_at: str, kind: str, payload: dict) -> int:
    cur = conn.execute(
        "INSERT INTO runs (started_at, kind, payload) VALUES (?, ?, ?)",
        (started_at, kind, json.dumps(payload, default=str)),
    )
    conn.commit()
    return int(cur.lastrowid)


def save_risk_scores(conn: sqlite3.Connection, scores: pd.DataFrame) -> int:
    """Replace the stored risk scores with a fresh set."""
    conn.execute("DELETE FROM risk_scores")
    if scores.empty:
        conn.commit()
        return 0
    rows = [
        (str(r.case_id), str(r.scored_at), float(r.risk), str(r.band), str(r.drivers))
        for r in scores.itertuples(index=False)
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO risk_scores (case_id, scored_at, risk, band, drivers) VALUES (?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    return len(rows)


def save_findings(conn: sqlite3.Connection, generated_at: str, markdown: str) -> int:
    cur = conn.execute(
        "INSERT INTO findings (generated_at, markdown) VALUES (?, ?)", (generated_at, markdown)
    )
    conn.commit()
    return int(cur.lastrowid)


def latest_findings(conn: sqlite3.Connection) -> str | None:
    row = conn.execute("SELECT markdown FROM findings ORDER BY id DESC LIMIT 1").fetchone()
    return None if row is None else str(row["markdown"])


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    counts = {}
    for table in ("events", "risk_scores", "findings", "runs"):
        counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    return counts


def insert_rows(conn: sqlite3.Connection, sql: str, rows: Iterable[tuple]) -> int:
    rows = list(rows)
    if not rows:
        return 0
    conn.executemany(sql, rows)
    conn.commit()
    return len(rows)
