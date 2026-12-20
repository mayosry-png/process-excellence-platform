"""Streamlit dashboard.

Run it with:
    streamlit run app/dashboard.py

It reads the same SQLite database the API writes to, so what you see is what the
pipeline computed - no second copy of the numbers.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app import db  # noqa: E402
from app.analytics import load_and_measure  # noqa: E402
from app.bottlenecks import detect  # noqa: E402
from app.config import Settings  # noqa: E402
from app.pipeline import run_pipeline  # noqa: E402
from app.risk import score_open_cases, train_risk_model  # noqa: E402

ACCENT = "#2f6f8f"
WARN = "#c25b3a"
GOOD = "#4b8b6b"
MUTED = "#7b8794"

st.set_page_config(page_title="Process Excellence", page_icon="📄", layout="wide")


def current_settings() -> Settings:
    cfg = Settings.from_env()
    return Settings(
        db_path=Path(st.session_state.get("db_path", str(cfg.db_path))),
        sla_hours=float(st.session_state.get("sla_hours", cfg.sla_hours)),
        end_activities=cfg.end_activities,
        priority_rank=cfg.priority_rank,
        stage_sla_hours=dict(st.session_state.get("stage_sla", cfg.stage_sla_hours)),
    )


@st.cache_data(show_spinner=False)
def load_data(db_path: str, sla_hours: float, stage_sla: tuple, mtime: float):
    cfg = Settings(
        db_path=Path(db_path),
        sla_hours=sla_hours,
        end_activities=("Case Closed",),
        stage_sla_hours=dict(stage_sla),
    )
    conn = db.connect(cfg.db_path)
    try:
        events = db.fetch_events(conn)
    finally:
        conn.close()
    if events.empty:
        return None
    measure = load_and_measure(events, cfg)
    found = detect(events)
    scores = pd.DataFrame()
    model_metrics: dict = {}
    try:
        model = train_risk_model(events, measure["cases"], cfg)
        scores = score_open_cases(events, measure["cases"], cfg, model)
        model_metrics = model.metrics
    except Exception as exc:  # noqa: BLE001
        model_metrics = {"error": str(exc)}
    return {
        "events": events,
        "measure": measure,
        "bottlenecks": found,
        "scores": scores,
        "model_metrics": model_metrics,
    }


def kpi_row(measure: dict, sla_hours: float) -> None:
    cycle = measure["cycle_time"]
    throughput = measure["throughput"]
    sla = measure["sla"]
    perf = measure["performance"]
    columns = st.columns(6)
    columns[0].metric("Completed cases", f"{cycle.get('completed_cases', 0):,}", help="Cases whose last recorded stage is a closing stage")
    columns[1].metric(
        "Median cycle time",
        f"{cycle.get('median_hours', 0):.1f} h",
        f"p90 {cycle.get('p90_hours', 0):.1f} h",
        delta_color="off",
    )
    columns[2].metric(
        "Throughput",
        f"{throughput.get('average_per_day', 0):.1f}/day",
        f"{throughput.get('trend_pct', 0):+.1f}% vs prior week",
        delta_color="off",
    )
    columns[3].metric("SLA compliance", f"{sla.get('compliance_pct') or 0:.1f}%", f"target {sla_hours:g} h", delta_color="off")
    columns[4].metric("First-pass yield", f"{perf.get('first_pass_yield_pct', 0):.1f}%", "no rework", delta_color="off")
    columns[5].metric("Performance index", f"{perf.get('process_performance_index') or 0:.1f}", "0-100", delta_color="off")


def main() -> None:
    cfg = Settings.from_env()
    st.session_state.setdefault("db_path", str(cfg.db_path))
    st.session_state.setdefault("sla_hours", cfg.sla_hours)
    st.session_state.setdefault("stage_sla", cfg.stage_sla_hours)

    with st.sidebar:
        st.header("Settings")
        st.session_state["db_path"] = st.text_input("SQLite database", st.session_state["db_path"])
        st.session_state["sla_hours"] = st.number_input(
            "SLA target (hours)", min_value=1.0, max_value=720.0, value=float(st.session_state["sla_hours"]), step=1.0
        )
        stage_text = st.text_input(
            "Stage targets (Stage=hours, comma separated)",
            ",".join(f"{name}={hours:g}" for name, hours in st.session_state["stage_sla"].items()),
        )
        targets = {}
        for part in stage_text.split(","):
            if "=" in part:
                name, value = part.split("=", 1)
                try:
                    targets[name.strip()] = float(value)
                except ValueError:
                    pass
        st.session_state["stage_sla"] = targets
        st.divider()
        st.caption("Recompute runs the full pipeline and rewrites the HTML report.")
        if st.button("Recompute now", type="primary"):
            conn = db.connect(Path(st.session_state["db_path"]))
            try:
                run_pipeline(conn, current_settings())
                st.success("Pipeline recomputed. Report refreshed in reports/.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Pipeline failed: {exc}")
            finally:
                conn.close()
            load_data.clear()
        st.divider()
        st.caption(f"Database: {st.session_state['db_path']}")

    db_path = Path(st.session_state["db_path"])
    if not db_path.exists():
        st.error(f"No database at {db_path}. Run `python scripts/run_demo.py` first.")
        return
    mtime = db_path.stat().st_mtime
    stage_tuple = tuple(sorted(st.session_state["stage_sla"].items()))
    data = load_data(str(db_path), float(st.session_state["sla_hours"]), stage_tuple, mtime)
    if data is None:
        st.warning("The database has no events. Run `python scripts/run_demo.py` or POST /ingest.")
        return

    measure = data["measure"]
    cases = measure["cases"]
    found = data["bottlenecks"]
    sla_hours = float(st.session_state["sla_hours"])

    st.title("Business process excellence")
    st.caption(
        f"{len(data['events']):,} events · {len(cases):,} cases · "
        f"{cases['start_ts'].min():%d %b %Y} to {cases['end_ts'].max():%d %b %Y} · SLA {sla_hours:g} h"
    )
    kpi_row(measure, sla_hours)

    tabs = st.tabs(["Overview", "Stages & SLA", "Bottlenecks", "Rework", "Risk", "Report"])

    with tabs[0]:
        left, right = st.columns(2)
        with left:
            done = cases[cases["completed"]]
            figure = px.histogram(done, x="cycle_hours", nbins=30, labels={"cycle_hours": "cycle time (hours)"})
            figure.update_traces(marker_color=ACCENT, marker_line_color="white", marker_line_width=0.6)
            figure.add_vline(x=sla_hours, line_dash="dash", line_color=WARN)
            figure.update_layout(title="Cycle time distribution", showlegend=False, height=340,
                                 margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(figure, use_container_width=True)
        with right:
            series = measure["throughput_series"]
            figure = px.area(series, x="period", y="completed", labels={"period": "", "completed": "cases completed"})
            figure.update_traces(line_color=ACCENT, fillcolor="rgba(47,111,143,0.15)")
            figure.update_layout(title="Throughput per day", height=340, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(figure, use_container_width=True)
        st.subheader("Headline numbers")
        st.dataframe(
            pd.DataFrame(
                [
                    {"metric": "Median cycle time (h)", "value": measure["cycle_time"].get("median_hours")},
                    {"metric": "Mean cycle time (h)", "value": measure["cycle_time"].get("mean_hours")},
                    {"metric": "p90 cycle time (h)", "value": measure["cycle_time"].get("p90_hours")},
                    {"metric": "p95 cycle time (h)", "value": measure["cycle_time"].get("p95_hours")},
                    {"metric": "Throughput (cases/day)", "value": measure["throughput"].get("average_per_day")},
                    {"metric": "SLA met", "value": measure["sla"].get("met_sla")},
                    {"metric": "SLA breached", "value": measure["sla"].get("breached_sla")},
                    {"metric": "Open cases past SLA", "value": measure["sla"].get("open_overdue")},
                    {"metric": "Touch-time ratio (%)", "value": measure["performance"].get("touch_time_ratio_pct")},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tabs[1]:
        stages = measure["stages"].copy()
        columns = ["activity", "occurrences", "wait_hours_mean", "service_hours_mean", "total_hours_mean"]
        if st.session_state["stage_sla"]:
            columns += ["sla_target_hours", "within_stage_sla"]
        st.dataframe(stages[columns], use_container_width=True, hide_index=True)
        view = stages.sort_values("total_hours_mean")
        figure = go.Figure()
        figure.add_bar(y=view["activity"], x=view["service_hours_mean"], name="working", marker_color=ACCENT, orientation="h")
        figure.add_bar(y=view["activity"], x=view["wait_hours_mean"], name="waiting", marker_color=WARN, orientation="h")
        figure.update_layout(barmode="stack", title="Stage time: working vs waiting", height=420,
                             margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(figure, use_container_width=True)
        st.caption("Stage time = waiting before the stage + handling at the stage.")

    with tabs[2]:
        activities = found["activities"]
        figure = px.bar(
            activities.head(8).sort_values("bottleneck_score"),
            x="bottleneck_score", y="activity", orientation="h", color_discrete_sequence=[WARN],
        )
        figure.update_layout(title="Ranked bottlenecks", height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(figure, use_container_width=True)
        st.dataframe(
            activities[["activity", "cases", "wait_hours_total", "wait_hours_mean", "wait_hours_p90",
                        "utilisation", "rework_rate", "bottleneck_score"]],
            use_container_width=True, hide_index=True,
        )
        st.caption("Score = 0.5 x share of total waiting + 0.3 x normalised utilisation + 0.2 x normalised rework volume (extra passes).")
        st.subheader("By person")
        st.dataframe(found["resources"].head(15), use_container_width=True, hide_index=True)

    with tabs[3]:
        st.subheader("Repeated stages")
        st.dataframe(found["rework"], use_container_width=True, hide_index=True)
        st.subheader("Backward transitions")
        st.dataframe(found["rework_paths"], use_container_width=True, hide_index=True)

    with tabs[4]:
        scores = data["scores"]
        metrics = data["model_metrics"]
        if metrics.get("error"):
            st.warning(f"Risk model not available: {metrics['error']}")
        else:
            columns = st.columns(4)
            columns[0].metric("Hold-out ROC AUC", metrics.get("roc_auc", "n/a"))
            columns[1].metric("Precision", metrics.get("precision_at_threshold", "n/a"))
            columns[2].metric("Recall", metrics.get("recall_at_threshold", "n/a"))
            columns[3].metric("Open cases scored", len(scores))
            st.caption(
                f"Trained on {metrics.get('train_rows')} snapshots, tested on {metrics.get('test_rows')} "
                f"later snapshots · threshold {metrics.get('threshold')} · "
                f"time-series CV AUC {metrics.get('time_series_cv_auc_mean', 'n/a')}"
            )
        if not scores.empty:
            figure = px.histogram(scores, x="risk", nbins=12, range_x=[0, 1], color="band",
                                  color_discrete_map={"high": WARN, "medium": "#c9a227", "low": GOOD})
            figure.update_layout(title="Risk across open cases", height=300, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(figure, use_container_width=True)
            st.dataframe(scores, use_container_width=True, hide_index=True)
        else:
            st.info("No open cases in the current data.")

    with tabs[5]:
        report_path = ROOT / "reports" / "findings.html"
        if report_path.exists():
            st.download_button("Download HTML report", report_path.read_bytes(), file_name="findings.html", mime="text/html")
            markdown_path = ROOT / "reports" / "findings.md"
            if markdown_path.exists():
                st.download_button("Download Markdown report", markdown_path.read_bytes(), file_name="findings.md")
                st.markdown(markdown_path.read_text(encoding="utf-8"))
        else:
            st.info("No report yet. Press Recompute now in the sidebar.")


if __name__ == "__main__":
    main()
