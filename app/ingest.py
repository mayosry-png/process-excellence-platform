"""Reading and validating a process event log.

The log is the only input the platform takes: one row per activity occurrence
with a case id, an activity name, a start timestamp and, when the source system
records it, an end timestamp, the resource that did the work and a priority.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("case_id", "activity", "timestamp")
OPTIONAL_COLUMNS = ("end_timestamp", "resource", "priority")

COLUMN_ALIASES = {
    "case": "case_id",
    "caseid": "case_id",
    "case_id": "case_id",
    "case id": "case_id",
    "activity": "activity",
    "step": "activity",
    "task": "activity",
    "event": "activity",
    "timestamp": "timestamp",
    "time": "timestamp",
    "start": "timestamp",
    "start_timestamp": "timestamp",
    "start_time": "timestamp",
    "end_timestamp": "end_timestamp",
    "end": "end_timestamp",
    "end_time": "end_timestamp",
    "complete_timestamp": "end_timestamp",
    "resource": "resource",
    "agent": "resource",
    "user": "resource",
    "worker": "resource",
    "priority": "priority",
    "urgency": "priority",
}


@dataclass
class IngestResult:
    """What happened while loading one file."""

    source: str
    rows_read: int = 0
    rows_loaded: int = 0
    duplicates: int = 0
    rejected: int = 0
    cases: int = 0
    activities: int = 0
    first_ts: str | None = None
    last_ts: str | None = None
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "source": self.source,
            "rows_read": self.rows_read,
            "rows_loaded": self.rows_loaded,
            "duplicates": self.duplicates,
            "rejected": self.rejected,
            "cases": self.cases,
            "activities": self.activities,
            "first_ts": self.first_ts,
            "last_ts": self.last_ts,
            "warnings": self.warnings,
        }


class InvalidLogError(ValueError):
    """The file cannot be read as an event log at all."""


def _read_raw(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, dtype=str, keep_default_na=False).astype(str)
    if suffix in (".json", ".jsonl", ".ndjson"):
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
        else:
            payload = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if isinstance(payload, dict):
            for key in ("events", "rows", "records", "data"):
                if key in payload and isinstance(payload[key], list):
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise InvalidLogError("JSON input must be a list of event objects")
        return pd.DataFrame(payload).astype(str)
    raise InvalidLogError(f"Unsupported file type {suffix!r}: use .csv, .xlsx, .json or .jsonl")


def read_event_log(path: str | Path) -> tuple[pd.DataFrame, IngestResult]:
    """Read a log file and return clean events plus a report of what changed."""
    path = Path(path)
    if not path.exists():
        raise InvalidLogError(f"File not found: {path}")

    raw = _read_raw(path)
    result = IngestResult(source=str(path), rows_read=len(raw))

    renamed = {}
    for column in raw.columns:
        key = str(column).strip().lower().replace("-", "_")
        renamed[column] = COLUMN_ALIASES.get(key, key)
    raw = raw.rename(columns=renamed)

    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise InvalidLogError(
            "Missing required column(s): "
            + ", ".join(missing)
            + ". A log needs case_id, activity and timestamp"
            + " (end_timestamp, resource and priority are optional)."
        )

    for column in OPTIONAL_COLUMNS:
        if column not in raw.columns:
            raw[column] = ""

    df = raw[list(REQUIRED_COLUMNS) + list(OPTIONAL_COLUMNS)].copy()
    for column in df.columns:
        df[column] = df[column].astype(str).str.strip()

    empty_key = (df["case_id"] == "") | (df["activity"] == "")
    if empty_key.any():
        result.rejected += int(empty_key.sum())
        result.warnings.append(f"{int(empty_key.sum())} row(s) dropped: empty case_id or activity")
        df = df[~empty_key]

    df["ts"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=False)
    bad_ts = df["ts"].isna()
    if bad_ts.any():
        result.rejected += int(bad_ts.sum())
        result.warnings.append(f"{int(bad_ts.sum())} row(s) dropped: timestamp could not be parsed")
        df = df[~bad_ts]

    df["end_ts"] = pd.to_datetime(df["end_timestamp"], errors="coerce", utc=False)
    negative = df["end_ts"].notna() & (df["end_ts"] < df["ts"])
    if negative.any():
        result.rejected += int(negative.sum())
        result.warnings.append(
            f"{int(negative.sum())} row(s) dropped: end timestamp earlier than start timestamp"
        )
        df = df[~negative]

    df["resource"] = df["resource"].replace("", pd.NA)
    df["priority"] = df["priority"].str.lower().replace({"": "normal", "nan": "normal"}).fillna("normal")

    before = len(df)
    df = df.drop_duplicates(subset=["case_id", "activity", "ts", "resource"], keep="first")
    result.duplicates = before - len(df)

    df = df.sort_values(["case_id", "ts"], kind="mergesort").reset_index(drop=True)

    result.rows_loaded = len(df)
    result.cases = int(df["case_id"].nunique())
    result.activities = int(df["activity"].nunique())
    if not df.empty:
        result.first_ts = df["ts"].min().isoformat()
        result.last_ts = df["end_ts"].max().isoformat() if df["end_ts"].notna().any() else df["ts"].max().isoformat()
    if df["end_ts"].isna().all():
        result.warnings.append(
            "No end_timestamp column values: waiting time is measured start-to-start and "
            "service time is unavailable, so utilisation is not reported."
        )
    return df[["case_id", "activity", "ts", "end_ts", "resource", "priority"]], result
