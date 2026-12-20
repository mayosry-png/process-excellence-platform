from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import app
from tests.conftest import RAW_ROWS


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PEP_DB_PATH", str(tmp_path / "api.db"))
    monkeypatch.setenv("PEP_SLA_HOURS", "24")
    with TestClient(app) as test_client:
        yield test_client


def _csv_bytes() -> bytes:
    frame = pd.DataFrame(
        RAW_ROWS, columns=["case_id", "activity", "timestamp", "end_timestamp", "resource", "priority"]
    )
    return frame.to_csv(index=False).encode("utf-8")


def test_health_before_any_data(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_then_metrics(client):
    upload = client.post("/ingest/upload", files={"file": ("log.csv", _csv_bytes(), "text/csv")})
    assert upload.status_code == 200
    assert upload.json()["rows_loaded"] == 8

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    body = metrics.json()
    assert body["sla"]["compliance_pct"] == 50.0
    assert body["cycle_time"]["completed_cases"] == 2

    stages = client.get("/stages")
    assert stages.status_code == 200
    assert any(row["activity"] == "Review" for row in stages.json())

    bottlenecks = client.get("/bottlenecks")
    assert bottlenecks.json()["top_bottleneck"] == "Review"


def test_pipeline_run_and_reports(client):
    client.post("/ingest/upload", files={"file": ("log.csv", _csv_bytes(), "text/csv")})
    run = client.post("/pipeline/run", json={"train_model": False})
    assert run.status_code == 200
    assert "cases:" in run.json()["summary"]

    html = client.get("/report.html")
    assert html.status_code == 200
    assert "<html" in html.text and "<svg" in html.text

    markdown = client.get("/report.md")
    assert markdown.status_code == 200
    assert "Bottlenecks" in markdown.text


def test_missing_file_returns_404(client):
    response = client.post("/ingest", json={"path": "/nonexistent/log.csv"})
    assert response.status_code == 404
