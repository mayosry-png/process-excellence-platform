"""The end-to-end run: ingest -> measure -> find bottlenecks -> score risk -> report."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import db
from .analytics import load_and_measure
from .bottlenecks import detect
from .config import PROJECT_ROOT, Settings
from .ingest import IngestResult, read_event_log
from .report import write_reports
from .risk import RiskModel, model_summary, score_open_cases, train_risk_model


@dataclass
class PipelineResult:
    bundle: dict
    markdown_path: Path | None = None
    html_path: Path | None = None


def ingest_file(conn: sqlite3.Connection, path: str | Path, settings: Settings) -> IngestResult:
    """Read a log file, load it into SQLite and return what happened."""
    events, result = read_event_log(path)
    db.insert_events(conn, events)
    db.record_run(conn, datetime.now().isoformat(timespec="seconds"), "ingest", result.as_dict())
    return result


def build_bundle(
    events: pd.DataFrame,
    settings: Settings,
    ingest_meta: dict,
    model: RiskModel | None = None,
    risk_error: str | None = None,
) -> dict:
    measure = load_and_measure(events, settings)
    cases = measure["cases"]
    bottlenecks = detect(events)
    window_days = 1.0
    if not events.empty:
        span = events["ts"].max() - events["ts"].min()
        window_days = max(span.total_seconds() / 86400.0, 1.0)

    risk: dict = {}
    if model is not None:
        risk = {
            "model": model_summary(model),
            "scores": score_open_cases(events, cases, settings, model),
        }
    elif risk_error:
        risk = {"error": risk_error, "scores": None}

    bundle = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "settings": {
            "sla_hours": settings.sla_hours,
            "stage_sla": settings.stage_sla_hours,
            "end_activities": list(settings.end_activities),
            "db_path": str(settings.db_path),
        },
        "ingest": ingest_meta,
        "window_days": window_days,
        "measure": {k: v for k, v in measure.items() if k != "cases"},
        "cases": cases,
        "bottlenecks": bottlenecks,
        "risk": risk,
    }
    return bundle


def run_pipeline(
    conn: sqlite3.Connection,
    settings: Settings,
    ingest_meta: dict | None = None,
    output_dir: str | Path | None = PROJECT_ROOT / "reports",
    train_model: bool = True,
) -> PipelineResult:
    """Compute everything from the events already in the database."""
    events = db.fetch_events(conn)
    if events.empty:
        raise ValueError("The database has no events: ingest a log first")

    if ingest_meta is None:
        ingest_meta = {
            "source": str(settings.db_path),
            "synthetic": False,
            "rows_read": int(len(events)),
            "events": int(len(events)),
            "duplicates": 0,
            "rejected": 0,
            "cases": int(events["case_id"].nunique()),
            "activities": int(events["activity"].nunique()),
            "period": f"{events['ts'].min():%Y-%m-%d} to {events['ts'].max():%Y-%m-%d}",
        }

    ingest_meta.setdefault("period", f"{events['ts'].min():%Y-%m-%d} to {events['ts'].max():%Y-%m-%d}")
    ingest_meta.setdefault("events", int(len(events)))
    ingest_meta.setdefault("synthetic", False)

    measure = load_and_measure(events, settings)
    cases = measure["cases"]

    model: RiskModel | None = None
    risk_error: str | None = None
    if train_model:
        try:
            model = train_risk_model(events, cases, settings)
        except Exception as exc:  # noqa: BLE001 - a missing model must not sink the report
            risk_error = f"{type(exc).__name__}: {exc}"

    bundle = build_bundle(events, settings, ingest_meta, model=model, risk_error=risk_error)

    if model is not None:
        db.save_risk_scores(conn, bundle["risk"]["scores"])

    result = PipelineResult(bundle=bundle)
    if output_dir is not None:
        paths = write_reports(bundle, output_dir)
        result.markdown_path = paths["markdown"]
        result.html_path = paths["html"]
        markdown = result.markdown_path.read_text(encoding="utf-8")
    else:
        from .report import build_markdown

        markdown = build_markdown(bundle)
    db.save_findings(conn, bundle["generated_at"], markdown)

    db.record_run(
        conn,
        bundle["generated_at"],
        "pipeline",
        {
            "cases": int(len(cases)),
            "events": int(len(events)),
            "sla_compliance": measure["sla"].get("compliance_pct"),
            "top_bottleneck": bundle["bottlenecks"].get("top_bottleneck"),
            "risk_model": bool(model),
        },
    )
    return result


def summary_text(bundle: dict) -> str:
    """A short console summary used by the demo script and the API."""
    measure = bundle["measure"]
    cycle = measure["cycle_time"]
    sla = measure["sla"]
    throughput = measure["throughput"]
    perf = measure["performance"]
    activities = bundle["bottlenecks"]["activities"]
    lines = [
        f"cases: {bundle['ingest']['cases']:,}   events: {bundle['ingest']['events']:,}   period: {bundle['ingest']['period']}",
        f"cycle time: median {cycle.get('median_hours')} h, p90 {cycle.get('p90_hours')} h",
        f"throughput: {throughput.get('average_per_day')} cases/day",
        f"SLA {sla['sla_hours']:g} h: {sla.get('compliance_pct')}% compliance "
        f"({sla.get('breached_sla')} breached of {sla.get('completed_cases')})",
        f"process performance index: {perf.get('process_performance_index')}",
    ]
    if activities is not None and not activities.empty:
        lines.append("top bottlenecks:")
        for row in activities.head(3).itertuples():
            lines.append(
                f"  - {row.activity}: wait {row.wait_hours_total:,.0f} h total, "
                f"utilisation {row.utilisation:.0%}, score {row.bottleneck_score:.2f}"
            )
    risk = bundle.get("risk") or {}
    if risk.get("model"):
        metrics = risk["model"]["metrics"]
        lines.append(
            f"risk model: ROC AUC {metrics.get('roc_auc')} on hold-out, "
            f"threshold {risk['model']['threshold']}, {len(risk.get('scores', []))} open cases scored"
        )
    elif risk.get("error"):
        lines.append(f"risk model: not trained ({risk['error']})")
    return "\n".join(lines)
