"""Shared fixtures: a small hand-built log with numbers you can check by hand."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402

# Case A: 09:00 -> 19:05 on the same day  = 10.08 h, within a 24 h SLA
# Case B: 09:00 -> 15:05 the next day     = 30.08 h, breaches a 24 h SLA
# Case C: open (no closing event)
RAW_ROWS = [
    ("A", "Intake", "2026-01-01T09:00:00", "2026-01-01T09:30:00", "R1", "normal"),
    ("A", "Review", "2026-01-01T14:00:00", "2026-01-01T19:00:00", "R2", "normal"),
    ("A", "Case Closed", "2026-01-01T19:00:00", "2026-01-01T19:05:00", "R3", "normal"),
    ("B", "Intake", "2026-01-01T09:00:00", "2026-01-01T09:30:00", "R1", "high"),
    ("B", "Review", "2026-01-02T10:00:00", "2026-01-02T12:00:00", "R2", "high"),
    ("B", "Case Closed", "2026-01-02T15:00:00", "2026-01-02T15:05:00", "R3", "high"),
    ("C", "Intake", "2026-01-02T09:00:00", "2026-01-02T09:30:00", "R1", "normal"),
    ("C", "Review", "2026-01-02T11:00:00", None, "R2", "normal"),
]


def rows_to_frame(rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["case_id", "activity", "timestamp", "end_timestamp", "resource", "priority"])
    frame["ts"] = pd.to_datetime(frame["timestamp"])
    frame["end_ts"] = pd.to_datetime(frame["end_timestamp"])
    return frame[["case_id", "activity", "ts", "end_ts", "resource", "priority"]]


@pytest.fixture()
def small_events() -> pd.DataFrame:
    return rows_to_frame(RAW_ROWS)


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return Settings(
        db_path=tmp_path / "test.db",
        sla_hours=24.0,
        end_activities=("Case Closed",),
        stage_sla_hours={"Review": 4.0},
    )


@pytest.fixture(scope="session")
def generated_log(tmp_path_factory):
    """A slightly larger synthetic log, generated once for the model tests."""
    from scripts.generate_sample_data import generate

    rows = generate(cases_per_day=10, days=90, seed=42, start=pd.Timestamp("2026-02-01").to_pydatetime())
    directory = tmp_path_factory.mktemp("generated")
    path = directory / "log.csv"
    frame = pd.DataFrame(
        rows, columns=["case_id", "activity", "timestamp", "end_timestamp", "resource", "priority"]
    )
    frame.to_csv(path, index=False)
    return path
