from __future__ import annotations

import pandas as pd

from app.analytics import case_frame
from app.config import Settings
from app.ingest import read_event_log
from app.risk import score_open_cases, train_risk_model


def _settings(tmp_path) -> Settings:
    return Settings(db_path=tmp_path / "risk.db", sla_hours=24.0, end_activities=("Case Closed",))


def test_model_trains_and_scores(generated_log, tmp_path):
    events, _ = read_event_log(generated_log)
    settings = _settings(tmp_path)
    cases = case_frame(events, settings)
    model = train_risk_model(events, cases, settings)

    assert 0.0 < model.threshold < 1.0
    assert model.metrics["train_rows"] > 0
    assert model.metrics["test_rows"] > 0
    if "roc_auc" in model.metrics:
        assert 0.6 <= model.metrics["roc_auc"] <= 1.0

    scores = score_open_cases(events, cases, settings, model)
    assert not scores.empty
    assert scores["risk"].between(0, 1).all()
    assert set(scores["band"]) <= {"high", "medium", "low"}
    assert scores["risk"].is_monotonic_decreasing


def test_training_needs_both_outcomes(generated_log, tmp_path):
    events, _ = read_event_log(generated_log)
    # A 10,000 hour SLA means nothing breaches, so the model has one class only.
    settings = Settings(db_path=tmp_path / "risk2.db", sla_hours=10000.0, end_activities=("Case Closed",))
    cases = case_frame(events, settings)
    try:
        train_risk_model(events, cases, settings)
    except ValueError as error:
        assert "one SLA outcome" in str(error) or "completed cases" in str(error)
    else:  # pragma: no cover - defensive: this should raise
        raise AssertionError("expected a ValueError when every case has the same outcome")
