from __future__ import annotations

import pandas as pd

from app.bottlenecks import activity_bottlenecks, detect, rework_paths, rework_summary


def test_waiting_stage_ranks_first(small_events):
    table = activity_bottlenecks(small_events)
    assert table.iloc[0]["activity"] == "Review"
    assert table.iloc[0]["wait_hours_total"] > table.iloc[1]["wait_hours_total"]


def test_utilisation_is_bounded(small_events):
    table = activity_bottlenecks(small_events)
    assert (table["utilisation"] >= 0).all()
    assert (table["bottleneck_score"] <= 1.0 + 1e-9).all()


def test_rework_is_detected_from_repeated_activity():
    rows = [
        ("X", "Intake", "2026-01-01T09:00:00", "2026-01-01T09:30:00", "R1", "normal"),
        ("X", "Review", "2026-01-01T10:00:00", "2026-01-01T12:00:00", "R2", "normal"),
        ("X", "Clarify", "2026-01-01T13:00:00", "2026-01-01T14:00:00", "R2", "normal"),
        ("X", "Review", "2026-01-01T15:00:00", "2026-01-01T17:00:00", "R2", "normal"),
        ("X", "Case Closed", "2026-01-01T18:00:00", "2026-01-01T18:05:00", "R3", "normal"),
    ]
    frame = pd.DataFrame(rows, columns=["case_id", "activity", "timestamp", "end_timestamp", "resource", "priority"])
    frame["ts"] = pd.to_datetime(frame["timestamp"])
    frame["end_ts"] = pd.to_datetime(frame["end_timestamp"])
    events = frame[["case_id", "activity", "ts", "end_ts", "resource", "priority"]]

    summary = rework_summary(events)
    review = summary[summary["activity"] == "Review"].iloc[0]
    assert review["cases_affected"] == 1
    assert review["extra_occurrences"] == 1

    paths = rework_paths(events)
    assert set(zip(paths["from_activity"], paths["to_activity"])) >= {("Clarify", "Review")}


def test_detect_bundle(small_events):
    found = detect(small_events)
    assert found["top_bottleneck"] == "Review"
    assert not found["activities"].empty
    assert "resources" in found
