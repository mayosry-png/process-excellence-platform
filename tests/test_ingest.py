from __future__ import annotations

import pandas as pd
import pytest

from app.ingest import InvalidLogError, read_event_log
from tests.conftest import RAW_ROWS


def _write(tmp_path, rows, name="log.csv", columns=None):
    frame = pd.DataFrame(rows, columns=columns or ["case_id", "activity", "timestamp", "end_timestamp", "resource", "priority"])
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return path


def test_reads_csv_and_reports_counts(tmp_path):
    path = _write(tmp_path, RAW_ROWS)
    events, result = read_event_log(path)
    assert result.rows_read == 8
    assert result.rows_loaded == 8
    assert result.cases == 3
    assert result.rejected == 0
    assert set(events.columns) == {"case_id", "activity", "ts", "end_ts", "resource", "priority"}
    assert events["ts"].dtype.kind == "M"


def test_column_aliases_are_accepted(tmp_path):
    frame = pd.DataFrame(
        {
            "Case": ["X-1"],
            "Step": ["Intake"],
            "Start": ["2026-01-01T09:00:00"],
            "End": ["2026-01-01T10:00:00"],
            "Agent": ["R9"],
        }
    )
    path = tmp_path / "aliases.csv"
    frame.to_csv(path, index=False)
    events, result = read_event_log(path)
    assert result.rows_loaded == 1
    assert events.iloc[0]["activity"] == "Intake"
    assert events.iloc[0]["resource"] == "R9"
    assert events.iloc[0]["priority"] == "normal"


def test_missing_required_column_raises(tmp_path):
    frame = pd.DataFrame({"case_id": ["A"], "timestamp": ["2026-01-01T09:00:00"]})
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(InvalidLogError) as error:
        read_event_log(path)
    assert "activity" in str(error.value)


def test_duplicates_and_bad_rows_are_handled(tmp_path):
    rows = [
        ("A", "Intake", "2026-01-01T09:00:00", "2026-01-01T09:30:00", "R1", "normal"),
        ("A", "Intake", "2026-01-01T09:00:00", "2026-01-01T09:30:00", "R1", "normal"),  # duplicate
        ("A", "Review", "not-a-date", "", "R2", "normal"),  # unparseable
        ("A", "Close", "2026-01-01T08:00:00", "2026-01-01T07:00:00", "R2", "normal"),  # end before start
        ("", "Intake", "2026-01-01T09:00:00", "", "R1", "normal"),  # empty case id
    ]
    path = _write(tmp_path, rows)
    events, result = read_event_log(path)
    assert result.rows_loaded == 1
    assert result.duplicates == 1
    assert result.rejected == 3
    assert any("timestamp" in warning for warning in result.warnings)


def test_excel_input(tmp_path):
    frame = pd.DataFrame(
        RAW_ROWS, columns=["case_id", "activity", "timestamp", "end_timestamp", "resource", "priority"]
    )
    path = tmp_path / "log.xlsx"
    frame.to_excel(path, index=False)
    events, result = read_event_log(path)
    assert result.rows_loaded == 8
    assert result.cases == 3


def test_unsupported_extension(tmp_path):
    path = tmp_path / "log.txt"
    path.write_text("nothing", encoding="utf-8")
    with pytest.raises(InvalidLogError):
        read_event_log(path)
