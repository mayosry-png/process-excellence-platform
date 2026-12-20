-- Schema created by app/db.py on first connection.
-- Kept here as documentation so the database can be inspected or recreated by hand.

CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id     TEXT NOT NULL,           -- the case, contract, ticket or order the work belongs to
    activity    TEXT NOT NULL,           -- the stage or step that happened
    ts          TEXT NOT NULL,           -- ISO-8601 start timestamp
    end_ts      TEXT,                    -- ISO-8601 completion timestamp (optional)
    resource    TEXT,                    -- who did the work (optional)
    priority    TEXT NOT NULL DEFAULT 'normal',
    UNIQUE (case_id, activity, ts, resource)
);

CREATE INDEX IF NOT EXISTS idx_events_case ON events (case_id);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events (ts);
CREATE INDEX IF NOT EXISTS idx_events_activity ON events (activity);

CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    kind        TEXT NOT NULL,           -- 'ingest' or 'pipeline'
    payload     TEXT NOT NULL            -- JSON summary of the run
);

CREATE TABLE IF NOT EXISTS risk_scores (
    case_id     TEXT PRIMARY KEY,
    scored_at   TEXT NOT NULL,
    risk        REAL NOT NULL,           -- predicted probability of an SLA breach
    band        TEXT NOT NULL,           -- high / medium / low
    drivers     TEXT NOT NULL            -- the features that pushed the score up
);

CREATE TABLE IF NOT EXISTS findings (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    generated_at TEXT NOT NULL,
    markdown     TEXT NOT NULL
);
