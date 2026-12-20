from __future__ import annotations

import pytest

from app.analytics import case_frame, cycle_time_stats, load_and_measure, sla_summary, stage_summary


def test_case_frame_measures_cycle_time(small_events, settings):
    cases = case_frame(small_events, settings)
    assert set(cases.index) == {"A", "B", "C"}
    assert cases.loc["A", "completed"]
    assert not cases.loc["C", "completed"]
    assert cases.loc["A", "cycle_hours"] == pytest.approx(10.0833, abs=1e-3)
    assert cases.loc["B", "cycle_hours"] == pytest.approx(30.0833, abs=1e-3)
    assert cases.loc["A", "priority"] == "normal"
    assert cases.loc["B", "priority"] == "high"


def test_cycle_time_statistics(small_events, settings):
    cases = case_frame(small_events, settings)
    stats = cycle_time_stats(cases, settings)
    assert stats["completed_cases"] == 2
    assert stats["median_hours"] == pytest.approx(20.083, abs=1e-2)
    assert stats["mean_hours"] == pytest.approx(20.083, abs=1e-2)
    assert stats["min_hours"] == pytest.approx(10.083, abs=1e-2)
    assert stats["max_hours"] == pytest.approx(30.083, abs=1e-2)


def test_sla_compliance_counts_open_cases(small_events, settings):
    cases = case_frame(small_events, settings)
    sla = sla_summary(cases, settings)
    assert sla["completed_cases"] == 2
    assert sla["met_sla"] == 1
    assert sla["breached_sla"] == 1
    assert sla["compliance_pct"] == 50.0
    assert sla["open_cases"] == 1


def test_waiting_time_is_measured_between_steps(small_events, settings):
    stages = stage_summary(small_events, settings)
    review = stages[stages["activity"] == "Review"].iloc[0]
    # A waits 4.5 h, B waits 24.5 h, C waits 1.5 h -> mean 10.166...
    assert review["wait_hours_mean"] == pytest.approx(10.167, abs=1e-2)
    intake = stages[stages["activity"] == "Intake"].iloc[0]
    assert intake["wait_hours_mean"] == 0.0
    assert review["sla_target_hours"] == 4.0


def test_measure_bundle_has_every_section(small_events, settings):
    measure = load_and_measure(small_events, settings)
    for key in ("cases", "cycle_time", "throughput", "throughput_series", "sla", "performance", "stages"):
        assert key in measure
    assert measure["performance"]["process_performance_index"] is not None
