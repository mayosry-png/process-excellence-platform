"""Automatic reporting: a Markdown report and a self-contained HTML report.

The HTML file has its charts embedded as inline SVG and its styles inline, so
it opens in any browser with no network access and no missing assets.
"""

from __future__ import annotations

import html as html_module
import io
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
import pandas as pd  # noqa: E402

from .analytics import ACT, CASE, END, TS, enrich_events  # noqa: E402

PALETTE = {
    "ink": "#1f2933",
    "muted": "#7b8794",
    "accent": "#2f6f8f",
    "warn": "#c25b3a",
    "good": "#4b8b6b",
    "bar": "#8fb3c7",
}
SERIES = ["#2f6f8f", "#c25b3a", "#4b8b6b", "#9a7fb5", "#c9a227", "#6b7b8c"]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------


def _md_table(frame: pd.DataFrame, columns: list[str] | None = None, max_rows: int | None = None) -> str:
    if frame is None or frame.empty:
        return "_No data._\n"
    view = frame if columns is None else frame[[c for c in columns if c in frame.columns]]
    if max_rows:
        view = view.head(max_rows)
    headers = [str(c).replace("_", " ") for c in view.columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in view.itertuples(index=False):
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:,.2f}".rstrip("0").rstrip("."))
            elif value is None or (isinstance(value, float) and pd.isna(value)):
                cells.append("")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _fmt(value, digits: int = 1, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    try:
        if pd.isna(value):
            return "n/a"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int,)):
        return f"{value:,}{suffix}"
    return f"{value:,.{digits}f}{suffix}"


def _svg(fig) -> str:
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight", transparent=False, facecolor="white")
    plt.close(fig)
    svg = buffer.getvalue()
    start = svg.find("<svg")
    return svg[start:] if start >= 0 else svg


def _style_axes(ax) -> None:
    ax.set_facecolor("white")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#cbd2d9")
    ax.spines["bottom"].set_color("#cbd2d9")
    ax.tick_params(colors=PALETTE["muted"], labelsize=9)
    ax.grid(axis="y", color="#eef1f4", linewidth=0.8)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------


def chart_cycle_time(cases: pd.DataFrame, sla_hours: float) -> str:
    done = cases[cases["completed"]]
    if done.empty:
        return ""
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=120)
    ax.hist(done["cycle_hours"], bins=30, color=PALETTE["bar"], edgecolor="white", linewidth=0.6)
    ax.axvline(sla_hours, color=PALETTE["warn"], linestyle="--", linewidth=1.4)
    ax.annotate(
        f"SLA {sla_hours:g}h",
        xy=(sla_hours, ax.get_ylim()[1] * 0.92),
        xytext=(4, 0),
        textcoords="offset points",
        color=PALETTE["warn"],
        fontsize=9,
    )
    ax.set_xlabel("cycle time (hours)", color=PALETTE["muted"], fontsize=9)
    ax.set_ylabel("cases", color=PALETTE["muted"], fontsize=9)
    ax.set_title("Cycle time distribution (completed cases)", color=PALETTE["ink"], fontsize=11, loc="left")
    _style_axes(ax)
    return _svg(fig)


def chart_throughput(series: pd.DataFrame) -> str:
    if series is None or series.empty:
        return ""
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=120)
    ax.plot(series["period"], series["completed"], color=PALETTE["accent"], linewidth=1.6)
    ax.fill_between(series["period"], series["completed"], color=PALETTE["accent"], alpha=0.12)
    ax.set_ylabel("cases completed", color=PALETTE["muted"], fontsize=9)
    ax.set_title("Throughput per day", color=PALETTE["ink"], fontsize=11, loc="left")
    fig.autofmt_xdate(rotation=0, ha="center")
    _style_axes(ax)
    return _svg(fig)


def chart_stage_time(stages: pd.DataFrame) -> str:
    if stages is None or stages.empty:
        return ""
    view = stages.sort_values("total_hours_mean", ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(view) + 1.4), dpi=120)
    ax.barh(view["activity"], view["service_hours_mean"].fillna(0), color=PALETTE["accent"], label="working time")
    ax.barh(
        view["activity"],
        view["wait_hours_mean"].fillna(0),
        left=view["service_hours_mean"].fillna(0),
        color=PALETTE["warn"],
        label="waiting time",
    )
    ax.set_xlabel("average hours per occurrence", color=PALETTE["muted"], fontsize=9)
    ax.set_title("Stage time: working vs waiting", color=PALETTE["ink"], fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style_axes(ax)
    return _svg(fig)


def chart_bottlenecks(activities: pd.DataFrame) -> str:
    if activities is None or activities.empty:
        return ""
    view = activities.head(8).sort_values("bottleneck_score", ascending=True)
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(view) + 1.4), dpi=120)
    ax.barh(view["activity"], view["bottleneck_score"], color=PALETTE["warn"], alpha=0.85)
    ax.set_xlabel("bottleneck score (0-1)", color=PALETTE["muted"], fontsize=9)
    ax.set_title("Ranked bottlenecks", color=PALETTE["ink"], fontsize=11, loc="left")
    _style_axes(ax)
    return _svg(fig)


def chart_risk(scores: pd.DataFrame) -> str:
    if scores is None or scores.empty:
        return ""
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=120)
    ax.hist(scores["risk"], bins=12, range=(0, 1), color=PALETTE["bar"], edgecolor="white")
    ax.set_xlabel("predicted breach probability", color=PALETTE["muted"], fontsize=9)
    ax.set_ylabel("open cases", color=PALETTE["muted"], fontsize=9)
    ax.set_title("SLA-breach risk across open cases", color=PALETTE["ink"], fontsize=11, loc="left")
    _style_axes(ax)
    return _svg(fig)


# --------------------------------------------------------------------------
# narrative
# --------------------------------------------------------------------------


def recommendations(bundle: dict) -> list[str]:
    """Rule-based recommendations, each one tied to a number in the report."""
    measure = bundle["measure"]
    activities = bundle["bottlenecks"]["activities"]
    rework = bundle["bottlenecks"]["rework"]
    sla = measure["sla"]
    cycle = measure["cycle_time"]
    notes: list[str] = []

    if activities is not None and not activities.empty:
        top = activities.iloc[0]
        share = float(top["wait_hours_total"]) / max(float(activities["wait_hours_total"].sum()), 1e-9)
        if share >= 0.30:
            capacity = None
            resources = float(top["resources"])
            mean_service = float(top["service_hours_mean"] or 0)
            if mean_service > 0:
                capacity = resources * 24 / mean_service
            demand = float(top["occurrences"]) / max(bundle.get("window_days", 1) or 1, 1e-9)
            text = (
                f"**{top['activity']} is the constraint.** It accounts for {share * 100:.0f}% of all waiting time "
                f"({top['wait_hours_total']:,.0f} hours over {int(top['cases'])} cases, mean wait "
                f"{top['wait_hours_mean']:.1f} h, p90 {top['wait_hours_p90']:.1f} h)."
            )
            if capacity:
                text += (
                    f" Its measured capacity is about {capacity:.1f} cases/day "
                    f"({resources:.0f} people, {mean_service:.1f} h average handling) against roughly "
                    f"{demand:.1f} arrivals/day at that stage."
                )
            text += " Check whether adding a reviewer, splitting the review by contract type, or removing the queue step before it moves the number."
            notes.append(text)

    if rework is not None and not rework.empty:
        top_rework = rework.iloc[0]
        if float(top_rework["share_of_cases"]) >= 0.08:
            notes.append(
                f"**Rework on {top_rework['activity']} affects {float(top_rework['share_of_cases']) * 100:.0f}% of cases** "
                f"({int(top_rework['cases_affected'])} cases, {int(top_rework['extra_occurrences'])} extra passes, "
                f"roughly {top_rework['estimated_extra_hours']:,.0f} extra hours at current wait and handling times). "
                "The cheapest fix is usually upstream: the reason the case comes back (missing document, wrong template) "
                "rather than the loop itself."
            )

    if sla.get("compliance_pct") is not None and sla["compliance_pct"] < 95:
        notes.append(
            f"**SLA compliance is {sla['compliance_pct']:.1f}%** ({sla['breached_sla']} of {sla['completed_cases']} completed cases "
            f"missed the {sla['sla_hours']:g} h target). Median cycle time is {cycle.get('median_hours', 0):.1f} h and p90 is "
            f"{cycle.get('p90_hours', 0):.1f} h, so the tail, not the average, is what breaks the promise."
        )

    perf = measure["performance"]
    touch = perf.get("touch_time_ratio_pct")
    if touch is not None:
        reference = perf.get("touch_time_target_pct", 25)
        if touch < reference:
            notes.append(
                f"**Only {touch:.0f}% of elapsed time is hands-on work** (reference {reference:.0f}%). "
                "The rest is queueing, so process design and staffing, not effort, are what the cycle time responds to."
            )
        else:
            notes.append(
                f"**{touch:.0f}% of elapsed time is hands-on work**, above the {reference:.0f}% reference: "
                "this process is dominated by doing the work rather than waiting for it, so the lever is capacity "
                "and handling time at the constrained stage."
            )

    scores = bundle.get("risk", {}).get("scores")
    if scores is not None and not scores.empty:
        high = int((scores["band"] == "high").sum())
        if high:
            notes.append(
                f"**{high} open case(s) are above the risk threshold right now.** They are listed below with the "
                "features that pushed them up; treat the list as a work queue to check, not a verdict."
            )
    return notes


def executive_summary(bundle: dict) -> str:
    measure = bundle["measure"]
    cycle = measure["cycle_time"]
    sla = measure["sla"]
    perf = measure["performance"]
    top = bundle["bottlenecks"].get("top_bottleneck") or "no single stage"
    parts = [
        f"{bundle['ingest']['cases']:,} cases and {bundle['ingest']['events']:,} events were analysed "
        f"for the period {bundle['ingest']['period']}.",
        f"Completed cases take {cycle.get('median_hours', 0):.1f} h (median) and {cycle.get('p90_hours', 0):.1f} h at the 90th percentile.",
        f"SLA compliance at {sla['sla_hours']:g} h is {_fmt(sla.get('compliance_pct'), 1, '%')}.",
        f"The dominant constraint is {top}.",
        f"The composite process performance index is {_fmt(perf.get('process_performance_index'), 1)} out of 100.",
    ]
    return " ".join(parts)


# --------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------


def build_markdown(bundle: dict) -> str:
    measure = bundle["measure"]
    ingest = bundle["ingest"]
    cycle = measure["cycle_time"]
    throughput = measure["throughput"]
    sla = measure["sla"]
    perf = measure["performance"]
    stages = measure["stages"]
    activities = bundle["bottlenecks"]["activities"]
    resources = bundle["bottlenecks"]["resources"]
    rework = bundle["bottlenecks"]["rework"]
    paths = bundle["bottlenecks"]["rework_paths"]
    risk = bundle.get("risk") or {}
    model = risk.get("model") or {}
    scores = risk.get("scores")
    settings = bundle["settings"]

    lines: list[str] = []
    lines.append("# Business analysis report: process performance and bottlenecks")
    lines.append("")
    lines.append(f"Generated {bundle['generated_at']} by the Business Process Excellence Platform.")
    lines.append("")
    lines.append("## Executive summary")
    lines.append("")
    lines.append(executive_summary(bundle))
    lines.append("")

    lines.append("## 1. Data and scope")
    lines.append("")
    lines.append(
        f"- Source: `{str(ingest['source']).split('/')[-1]}`"
        f"{' (synthetic sample data)' if ingest.get('synthetic') else ''}\n"
        f"- Rows loaded: {ingest['events']:,} of {ingest['rows_read']:,} read"
        f" ({ingest['duplicates']} duplicates dropped, {ingest['rejected']} rejected)\n"
        f"- Cases: {ingest['cases']:,} across {ingest['activities']} activities\n"
        f"- Period: {ingest['period']}\n"
        f"- SLA target: {settings['sla_hours']:g} hours per case"
        + (f", stage targets: {settings['stage_sla']}" if settings.get("stage_sla") else "")
    )
    lines.append("")

    lines.append("## 2. Process performance")
    lines.append("")
    lines.append(_md_table(pd.DataFrame([
        {"metric": "Completed cases", "value": cycle.get("completed_cases")},
        {"metric": "Cycle time, median (h)", "value": cycle.get("median_hours")},
        {"metric": "Cycle time, mean (h)", "value": cycle.get("mean_hours")},
        {"metric": "Cycle time, p90 (h)", "value": cycle.get("p90_hours")},
        {"metric": "Cycle time, p95 (h)", "value": cycle.get("p95_hours")},
        {"metric": "Throughput, average cases/day", "value": throughput.get("average_per_day")},
        {"metric": "Throughput trend, last 7 days vs prior (%)", "value": throughput.get("trend_pct")},
        {"metric": "SLA compliance (%)", "value": sla.get("compliance_pct")},
        {"metric": "First-pass yield (%)", "value": perf.get("first_pass_yield_pct")},
        {"metric": "Touch-time ratio (%)", "value": perf.get("touch_time_ratio_pct")},
        {"metric": "Process performance index (0-100)", "value": perf.get("process_performance_index")},
    ])))
    lines.append(f"Index definition: `{perf.get('index_formula')}`.")
    lines.append("")

    lines.append("## 3. Actual vs SLA by stage")
    lines.append("")
    stage_cols = ["activity", "occurrences", "wait_hours_mean", "service_hours_mean", "total_hours_mean"]
    if settings.get("stage_sla"):
        stage_cols += ["sla_target_hours", "within_stage_sla"]
    lines.append(_md_table(stages, columns=stage_cols))
    lines.append("")

    lines.append("## 4. Bottlenecks")
    lines.append("")
    lines.append("### By stage")
    lines.append("")
    lines.append(
        _md_table(
            activities,
            columns=[
                "activity", "cases", "wait_hours_total", "wait_hours_mean", "wait_hours_p90",
                "utilisation", "rework_rate", "bottleneck_score",
            ],
            max_rows=10,
        )
    )
    lines.append(
        "Score = 0.5 x share of total waiting + 0.3 x normalised utilisation + 0.2 x normalised rework volume (extra passes)."
    )
    lines.append("")
    lines.append("### By resource")
    lines.append("")
    lines.append(_md_table(resources, columns=["resource", "activity", "cases", "service_hours_total", "utilisation"], max_rows=10))
    lines.append("")

    lines.append("## 5. Rework")
    lines.append("")
    lines.append(_md_table(rework, columns=["activity", "cases_affected", "share_of_cases", "extra_occurrences", "estimated_extra_hours"]))
    lines.append("")
    if paths is not None and not paths.empty:
        lines.append("Backward transitions observed in the log:")
        lines.append("")
        lines.append(_md_table(paths, columns=["from_activity", "to_activity", "occurrences", "cases"]))
        lines.append("")

    lines.append("## 6. SLA-breach risk on open cases")
    lines.append("")
    if model:
        metrics = model.get("metrics", {})
        lines.append(
            f"Model: logistic regression on {len(model.get('features', []))} features known at scoring time, "
            f"trained on completed cases from the earlier part of the period and tested on cases that started after "
            f"{metrics.get('test_period_start', 'the training cut')}. Decision threshold {model.get('threshold')}."
        )
        lines.append("")
        lines.append(_md_table(pd.DataFrame([
            {"metric": "Training rows", "value": metrics.get("train_rows")},
            {"metric": "Hold-out rows", "value": metrics.get("test_rows")},
            {"metric": "Hold-out ROC AUC", "value": metrics.get("roc_auc")},
            {"metric": "Hold-out Brier score", "value": metrics.get("brier_score")},
            {"metric": "Precision at threshold", "value": metrics.get("precision_at_threshold")},
            {"metric": "Recall at threshold", "value": metrics.get("recall_at_threshold")},
            {"metric": "Positive rate, train", "value": metrics.get("positive_rate_train")},
            {"metric": "Positive rate, hold-out", "value": metrics.get("positive_rate_test")},
        ])))
        if metrics.get("time_series_cv_auc_mean") is not None:
            lines.append(
                f"Time-series cross-validation across the whole period: mean ROC AUC "
                f"{metrics['time_series_cv_auc_mean']} over {metrics.get('time_series_cv_folds')} folds."
            )
            lines.append("")
        lines.append("Strongest coefficients (not causal, just association in this data):")
        lines.append("")
        lines.append(_md_table(pd.DataFrame(model.get("top_drivers", []))))
        lines.append("")
    else:
        lines.append("No risk model was trained for this run.")
        lines.append("")
    if scores is not None and not scores.empty:
        lines.append("Highest-risk open cases:")
        lines.append("")
        lines.append(_md_table(scores.head(15), columns=["case_id", "risk", "band", "current_activity", "elapsed_hours", "priority", "drivers"]))
        lines.append("")

    lines.append("## 7. Recommendations")
    lines.append("")
    for note in recommendations(bundle):
        lines.append(f"- {note}")
    lines.append("")

    lines.append("## 8. Limits of this analysis")
    lines.append("")
    lines.append(
        "- The bundled data is synthetic: a simulation of a document review and approval process. It is useful for "
        "exercising the platform, not as evidence about any real organisation.\n"
        "- Cycle time is measured from the first event to the last event of a case; time before the first recorded "
        "event and after the last one is invisible to the log.\n"
        "- Waiting time is the gap between the previous step's end and the next step's start. If the source log has no "
        "end timestamps, waiting is measured start-to-start and service time is reported as unavailable.\n"
        "- Utilisation is service hours divided by (people x observed window). It assumes people work only on the "
        "logged cases and ignores leave, part-time schedules and work outside the log.\n"
        "- The bottleneck score is a ranking device, not a proof of cause. Use it to decide where to look.\n"
        "- The risk model is trained on this period's own history. Retrain and re-evaluate it on real data before "
        "acting on individual scores, and never treat a score as a decision about a person."
    )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# HTML report
# --------------------------------------------------------------------------

CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #f6f8fa; color: #1f2933;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.55; }
.wrap { max-width: 1040px; margin: 0 auto; padding: 32px 20px 64px; }
header { border-bottom: 3px solid #2f6f8f; padding-bottom: 16px; margin-bottom: 24px; }
h1 { font-size: 26px; margin: 0 0 6px; letter-spacing: -0.2px; }
h2 { font-size: 19px; margin: 36px 0 10px; padding-bottom: 6px; border-bottom: 1px solid #dde3e8; }
h3 { font-size: 15px; margin: 22px 0 8px; color: #3e4c59; }
p, li { font-size: 14px; }
.sub { color: #7b8794; font-size: 13px; margin: 0; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 18px 0 8px; }
.kpi { background: #fff; border: 1px solid #e1e7ec; border-radius: 10px; padding: 14px 16px; }
.kpi .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: #7b8794; }
.kpi .value { font-size: 24px; font-weight: 600; margin-top: 4px; color: #1f2933; }
.kpi .hint { font-size: 11px; color: #7b8794; margin-top: 2px; }
.card { background: #fff; border: 1px solid #e1e7ec; border-radius: 10px; padding: 18px 20px; margin: 14px 0; }
table { width: 100%; border-collapse: collapse; margin: 10px 0 4px; font-size: 13px; }
th { text-align: left; font-weight: 600; color: #3e4c59; border-bottom: 2px solid #e1e7ec; padding: 7px 8px; }
td { border-bottom: 1px solid #eef1f4; padding: 6px 8px; }
tr:hover td { background: #fafbfc; }
.band-high { color: #c25b3a; font-weight: 600; }
.band-medium { color: #c9a227; font-weight: 600; }
.band-low { color: #4b8b6b; }
.callout { border-left: 3px solid #2f6f8f; background: #f2f7fa; padding: 12px 16px; border-radius: 0 8px 8px 0; }
ul.recs { padding-left: 20px; }
ul.recs li { margin-bottom: 10px; }
.chart { background: #fff; border: 1px solid #e1e7ec; border-radius: 10px; padding: 12px; margin: 14px 0; overflow-x: auto; }
.chart svg { width: 100%; height: auto; display: block; }
footer { margin-top: 40px; color: #7b8794; font-size: 12px; border-top: 1px solid #dde3e8; padding-top: 14px; }
"""


def _html_table(frame: pd.DataFrame, columns: list[str] | None = None, max_rows: int | None = None, band_col: str | None = None) -> str:
    if frame is None or frame.empty:
        return "<p class='sub'>No data.</p>"
    view = frame if columns is None else frame[[c for c in columns if c in frame.columns]]
    if max_rows:
        view = view.head(max_rows)
    head = "".join(f"<th>{html_module.escape(str(c).replace('_', ' '))}</th>" for c in view.columns)
    body_rows = []
    for row in view.itertuples(index=False):
        cells = []
        for column, value in zip(view.columns, row):
            if isinstance(value, float):
                text = f"{value:,.2f}".rstrip("0").rstrip(".")
            elif value is None or (isinstance(value, float) and pd.isna(value)):
                text = ""
            else:
                text = str(value)
            css = ""
            if band_col and column == band_col and text in ("high", "medium", "low"):
                css = f" class='band-{text}'"
            cells.append(f"<td{css}>{html_module.escape(text)}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def _kpi(label: str, value: str, hint: str = "") -> str:
    return (
        f"<div class='kpi'><div class='label'>{html_module.escape(label)}</div>"
        f"<div class='value'>{html_module.escape(value)}</div>"
        f"<div class='hint'>{html_module.escape(hint)}</div></div>"
    )


def build_html(bundle: dict) -> str:
    measure = bundle["measure"]
    ingest = bundle["ingest"]
    cycle = measure["cycle_time"]
    throughput = measure["throughput"]
    sla = measure["sla"]
    perf = measure["performance"]
    stages = measure["stages"]
    activities = bundle["bottlenecks"]["activities"]
    resources = bundle["bottlenecks"]["resources"]
    rework = bundle["bottlenecks"]["rework"]
    paths = bundle["bottlenecks"]["rework_paths"]
    risk = bundle.get("risk") or {}
    model = risk.get("model") or {}
    scores = risk.get("scores")
    settings = bundle["settings"]

    charts = {
        "cycle": chart_cycle_time(bundle["cases"], settings["sla_hours"]),
        "throughput": chart_throughput(measure["throughput_series"]),
        "stages": chart_stage_time(stages),
        "bottlenecks": chart_bottlenecks(activities),
        "risk": chart_risk(scores if scores is not None else pd.DataFrame()),
    }

    kpis = "".join(
        [
            _kpi("Cases", f"{ingest['cases']:,}", f"{ingest['events']:,} events"),
            _kpi("Median cycle time", f"{_fmt(cycle.get('median_hours'), 1)} h", f"p90 {_fmt(cycle.get('p90_hours'), 1)} h"),
            _kpi("Throughput", f"{_fmt(throughput.get('average_per_day'), 1)}/day", f"{_fmt(throughput.get('trend_pct'), 1)}% vs prior week"),
            _kpi("SLA compliance", f"{_fmt(sla.get('compliance_pct'), 1)}%", f"target {settings['sla_hours']:g} h"),
            _kpi("First-pass yield", f"{_fmt(perf.get('first_pass_yield_pct'), 1)}%", "cases with no rework"),
            _kpi("Performance index", _fmt(perf.get('process_performance_index'), 1), "0-100 composite"),
        ]
    )

    recs = "".join(f"<li>{note}</li>" for note in recommendations(bundle))

    stage_cols = ["activity", "occurrences", "wait_hours_mean", "service_hours_mean", "total_hours_mean"]
    if settings.get("stage_sla"):
        stage_cols += ["sla_target_hours", "within_stage_sla"]

    risk_block = "<p class='sub'>No risk model was trained for this run.</p>"
    if model:
        metrics = model.get("metrics", {})
        risk_block = (
            "<p>The model is a logistic regression over features that are known at the moment of scoring "
            "(time open so far, current stage, queue at that stage, work in progress, waiting accumulated, "
            "rework already seen, priority, day and hour the case started). It is trained on completed cases "
            "from the earlier part of the period and tested on cases that started later, so the hold-out number "
            "is an honest out-of-sample result for this data.</p>"
            + _html_table(
                pd.DataFrame([
                    {"metric": "Training rows", "value": metrics.get("train_rows")},
                    {"metric": "Hold-out rows", "value": metrics.get("test_rows")},
                    {"metric": "Hold-out ROC AUC", "value": metrics.get("roc_auc")},
                    {"metric": "Hold-out Brier score", "value": metrics.get("brier_score")},
                    {"metric": "Precision at threshold", "value": metrics.get("precision_at_threshold")},
                    {"metric": "Recall at threshold", "value": metrics.get("recall_at_threshold")},
                    {"metric": "Time-series CV mean AUC", "value": metrics.get("time_series_cv_auc_mean")},
                ])
            )
            + "<h3>Strongest associations</h3>"
            + _html_table(pd.DataFrame(model.get("top_drivers", [])))
        )

    scores_block = ""
    if scores is not None and not scores.empty:
        scores_block = (
            "<h3>Highest-risk open cases</h3>"
            + _html_table(
                scores.head(15),
                columns=["case_id", "risk", "band", "current_activity", "elapsed_hours", "priority", "drivers"],
                band_col="band",
            )
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Process performance report</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>Process performance and bottlenecks</h1>
  <p class="sub">Generated {html_module.escape(bundle['generated_at'])} &middot; source {html_module.escape(str(ingest['source']).split('/')[-1])}
  {'&middot; synthetic sample data' if ingest.get('synthetic') else ''} &middot; SLA {settings['sla_hours']:g} h</p>
</header>

<section id="summary">
<h2>Executive summary</h2>
<div class="card"><p>{html_module.escape(executive_summary(bundle))}</p></div>
<div class="kpis">{kpis}</div>

</section>
<section id="scope">
<h2>1. Data and scope</h2>
<div class="card">
{_html_table(pd.DataFrame([
    {"item": "Rows read", "value": f"{ingest['rows_read']:,}"},
    {"item": "Rows loaded", "value": f"{ingest['events']:,}"},
    {"item": "Duplicates dropped", "value": f"{ingest['duplicates']:,}"},
    {"item": "Rows rejected", "value": f"{ingest['rejected']:,}"},
    {"item": "Cases", "value": f"{ingest['cases']:,}"},
    {"item": "Activities", "value": f"{ingest['activities']:,}"},
    {"item": "Period", "value": ingest['period']},
    {"item": "SLA target", "value": f"{settings['sla_hours']:g} hours per case"},
]))}
</div>

</section>
<section id="performance">
<h2>2. Cycle time and throughput</h2>
<div class="chart">{charts['cycle']}</div>
<div class="chart">{charts['throughput']}</div>
<div class="card">
{_html_table(pd.DataFrame([
    {"metric": "Cycle time, median (h)", "value": cycle.get("median_hours")},
    {"metric": "Cycle time, mean (h)", "value": cycle.get("mean_hours")},
    {"metric": "Cycle time, p90 (h)", "value": cycle.get("p90_hours")},
    {"metric": "Cycle time, p95 (h)", "value": cycle.get("p95_hours")},
    {"metric": "Throughput (cases/day)", "value": throughput.get("average_per_day")},
    {"metric": "Throughput trend (%)", "value": throughput.get("trend_pct")},
    {"metric": "Touch-time ratio (%)", "value": perf.get("touch_time_ratio_pct")},
    {"metric": "Process performance index", "value": perf.get("process_performance_index")},
]))}
<p class="sub">Index = {html_module.escape(str(perf.get('index_formula')))}</p>
</div>

</section>
<section id="sla">
<h2>3. Actual vs SLA</h2>
<div class="card">
<p>Case-level SLA: <strong>{settings['sla_hours']:g} hours</strong>. {sla['met_sla']} of {sla['completed_cases']} completed cases
met it ({_fmt(sla.get('compliance_pct'), 1)}%); {sla['breached_sla']} breached it. {sla['open_cases']} cases are still open,
{sla['open_overdue']} of them already past the target.</p>
{_html_table(stages, columns=stage_cols)}
<p class="sub">Stage time = waiting before the stage + handling time at the stage. Stage SLA targets are configuration
(<code>PEP_STAGE_SLA</code>); stages without a target show an empty cell.</p>
</div>

</section>
<section id="bottlenecks">
<h2>4. Bottlenecks</h2>
<div class="chart">{charts['bottlenecks']}</div>
<div class="card">
<h3>By stage</h3>
{_html_table(activities, columns=["activity","cases","wait_hours_total","wait_hours_mean","wait_hours_p90","utilisation","rework_rate","bottleneck_score"], max_rows=10)}
<p class="sub">Score = 0.5 x share of total waiting + 0.3 x normalised utilisation + 0.2 x normalised rework volume (extra passes).</p>
<h3>By person</h3>
{_html_table(resources, columns=["resource","activity","cases","service_hours_total","utilisation"], max_rows=12)}
</div>

</section>
<section id="rework">
<h2>5. Rework and loops</h2>
<div class="card">
{_html_table(rework, columns=["activity","cases_affected","share_of_cases","extra_occurrences","estimated_extra_hours"])}
{('<h3>Backward transitions</h3>' + _html_table(paths, columns=["from_activity","to_activity","occurrences","cases"])) if (paths is not None and not paths.empty) else ''}
</div>

</section>
<section id="risk">
<h2>6. SLA-breach risk on open cases</h2>
<div class="chart">{charts['risk']}</div>
<div class="card">{risk_block}{scores_block}</div>

</section>
<section id="recommendations">
<h2>7. Recommendations</h2>
<div class="card"><ul class="recs">{recs}</ul></div>

</section>
<section id="limits">
<h2>8. Limits of this analysis</h2>
<div class="card"><ul>
<li>The bundled data is synthetic: a simulation of a document review and approval process, not a real organisation.</li>
<li>Cycle time runs from the first recorded event to the last; anything before or after the log is invisible.</li>
<li>Waiting is measured between the previous step's end and the next step's start; without end timestamps the log supports start-to-start only.</li>
<li>Utilisation assumes people work only on the logged cases and ignores leave, part-time work and unlogged work.</li>
<li>The bottleneck score ranks where to look; it does not prove cause.</li>
<li>Risk scores come from a model trained on this period. Retrain and re-evaluate on real data, and never use a score as a decision about a person.</li>
</ul></div>

</section>
<footer>Business Process Excellence Platform &middot; report generated automatically &middot; no external assets, this file works offline.</footer>
</div>
</body>
</html>
"""


def write_reports(bundle: dict, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    markdown = build_markdown(bundle)
    html = build_html(bundle)
    md_path = out / "findings.md"
    html_path = out / "findings.html"
    md_path.write_text(markdown, encoding="utf-8")
    html_path.write_text(html, encoding="utf-8")
    return {"markdown": md_path, "html": html_path}
