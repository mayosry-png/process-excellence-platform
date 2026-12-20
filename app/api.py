"""FastAPI surface: ingest a log, measure it, and read the results.

Run it with:
    uvicorn app.api:app --reload
Interactive docs at /docs.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from . import db
from .config import Settings
from .ingest import InvalidLogError
from .pipeline import ingest_file, run_pipeline, summary_text

app = FastAPI(
    title="Business Process Excellence API",
    version="0.1.0",
    description="Ingest a process event log, measure performance, find bottlenecks, score SLA risk.",
)


def settings() -> Settings:
    return Settings.from_env()


def connection():
    return db.connect(settings().db_path)


def _records(frame: pd.DataFrame) -> list[dict]:
    if frame is None or frame.empty:
        return []
    clean = frame.copy()
    for column in clean.columns:
        if pd.api.types.is_datetime64_any_dtype(clean[column]):
            clean[column] = clean[column].astype(str)
    clean = clean.astype(object).where(pd.notna(clean), None)
    rows = []
    for record in clean.to_dict(orient="records"):
        rows.append({key: (None if isinstance(value, float) and math.isnan(value) else value) for key, value in record.items()})
    return rows


class PathIngest(BaseModel):
    path: str


class PipelineRun(BaseModel):
    train_model: bool = True
    write_reports: bool = True


@app.get("/health")
def health() -> dict:
    cfg = settings()
    try:
        conn = db.connect(cfg.db_path)
        counts = db.table_counts(conn)
        conn.close()
    except Exception as exc:  # noqa: BLE001
        return {"status": "degraded", "error": str(exc)}
    return {"status": "ok", "database": str(cfg.db_path), "counts": counts, "sla_hours": cfg.sla_hours}


@app.post("/ingest")
def ingest_path(payload: PathIngest) -> dict:
    path = Path(payload.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    conn = connection()
    try:
        result = ingest_file(conn, path, settings())
    except InvalidLogError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        conn.close()
    return result.as_dict()


@app.post("/ingest/upload")
async def ingest_upload(file: UploadFile) -> dict:
    suffix = Path(file.filename or "upload.csv").suffix or ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(await file.read())
        temp_path = Path(handle.name)
    conn = connection()
    try:
        result = ingest_file(conn, temp_path, settings())
    except InvalidLogError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        conn.close()
        temp_path.unlink(missing_ok=True)
    return result.as_dict()


@app.post("/pipeline/run")
def pipeline_run(payload: PipelineRun | None = None) -> dict:
    payload = payload or PipelineRun()
    cfg = settings()
    conn = connection()
    try:
        result = run_pipeline(conn, cfg, train_model=payload.train_model, output_dir=None)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        conn.close()
    bundle = result.bundle
    return {
        "summary": summary_text(bundle),
        "cycle_time": bundle["measure"]["cycle_time"],
        "throughput": bundle["measure"]["throughput"],
        "sla": bundle["measure"]["sla"],
        "performance": bundle["measure"]["performance"],
        "top_bottleneck": bundle["bottlenecks"].get("top_bottleneck"),
        "risk_model": (bundle.get("risk") or {}).get("model"),
        "risk_error": (bundle.get("risk") or {}).get("error"),
    }


@app.get("/metrics")
def metrics() -> dict:
    cfg = settings()
    conn = connection()
    try:
        events = db.fetch_events(conn)
    finally:
        conn.close()
    if events.empty:
        raise HTTPException(status_code=404, detail="No events in the database: ingest a log first")
    from .analytics import load_and_measure

    measure = load_and_measure(events, cfg)
    return {
        "cycle_time": measure["cycle_time"],
        "throughput": measure["throughput"],
        "sla": measure["sla"],
        "performance": measure["performance"],
    }


@app.get("/stages")
def stages() -> list[dict]:
    cfg = settings()
    conn = connection()
    try:
        events = db.fetch_events(conn)
    finally:
        conn.close()
    if events.empty:
        raise HTTPException(status_code=404, detail="No events in the database: ingest a log first")
    from .analytics import stage_summary

    return _records(stage_summary(events, cfg))


@app.get("/bottlenecks")
def bottlenecks() -> dict:
    conn = connection()
    try:
        events = db.fetch_events(conn)
    finally:
        conn.close()
    if events.empty:
        raise HTTPException(status_code=404, detail="No events in the database: ingest a log first")
    from .bottlenecks import detect

    found = detect(events)
    return {
        "top_bottleneck": found["top_bottleneck"],
        "activities": _records(found["activities"]),
        "resources": _records(found["resources"]),
        "rework": _records(found["rework"]),
        "rework_paths": _records(found["rework_paths"]),
    }


@app.get("/risk/open-cases")
def risk_open_cases() -> dict:
    cfg = settings()
    conn = connection()
    try:
        events = db.fetch_events(conn)
        stored = pd.read_sql_query("SELECT * FROM risk_scores ORDER BY risk DESC", conn)
    finally:
        conn.close()
    if events.empty:
        raise HTTPException(status_code=404, detail="No events in the database: ingest a log first")
    return {
        "scored_cases": int(len(stored)),
        "scores": _records(stored),
        "note": "Run POST /pipeline/run to refresh the scores with the current model.",
    }


@app.get("/report.html", response_class=HTMLResponse)
def report_html() -> str:
    from .report import build_html
    from .pipeline import build_bundle
    from .risk import train_risk_model

    cfg = settings()
    conn = connection()
    try:
        events = db.fetch_events(conn)
    finally:
        conn.close()
    if events.empty:
        raise HTTPException(status_code=404, detail="No events in the database: ingest a log first")
    from .analytics import load_and_measure

    cases = load_and_measure(events, cfg)["cases"]
    model = None
    error = None
    try:
        model = train_risk_model(events, cases, cfg)
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
    meta = {
        "source": str(cfg.db_path),
        "synthetic": False,
        "rows_read": int(len(events)),
        "events": int(len(events)),
        "duplicates": 0,
        "rejected": 0,
        "cases": int(events["case_id"].nunique()),
        "activities": int(events["activity"].nunique()),
        "period": f"{events['ts'].min():%Y-%m-%d} to {events['ts'].max():%Y-%m-%d}",
    }
    bundle = build_bundle(events, cfg, meta, model=model, risk_error=error)
    return build_html(bundle)


@app.get("/report.md", response_class=PlainTextResponse)
def report_markdown() -> str:
    conn = connection()
    try:
        markdown = db.latest_findings(conn)
    finally:
        conn.close()
    if not markdown:
        raise HTTPException(status_code=404, detail="No report yet: run POST /pipeline/run")
    return markdown
