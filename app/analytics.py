"""Process measurements: cycle time, stage times, throughput, SLA and performance.

Every number here is computed from the event log itself. Nothing is a target or
an assumption except the SLA, which is configuration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Settings

CASE = "case_id"
ACT = "activity"
TS = "ts"
END = "end_ts"
RES = "resource"
PRIO = "priority"


def enrich_events(events: pd.DataFrame) -> pd.DataFrame:
    """Add waiting and service hours to every event.

    Waiting time for an event is the gap between the previous step's end and
    this step's start. Service time is this step's end minus its start. When a
    log has no end timestamps, waiting is measured start-to-start and service
    time is NaN (reported as unavailable, never invented).
    """
    if events.empty:
        out = events.copy()
        out["wait_hours"] = pd.Series(dtype=float)
        out["service_hours"] = pd.Series(dtype=float)
        out["step"] = pd.Series(dtype=int)
        return out

    ev = events.sort_values([CASE, TS], kind="mergesort").copy()
    grouped = ev.groupby(CASE, sort=False)
    prev_end = grouped[END].shift(1)
    prev_start = grouped[TS].shift(1)
    reference = prev_end.where(prev_end.notna(), prev_start)
    ev["wait_start"] = reference
    wait = (ev[TS] - reference).dt.total_seconds() / 3600.0
    ev["wait_hours"] = wait.clip(lower=0).fillna(0.0)
    service = (ev[END] - ev[TS]).dt.total_seconds() / 3600.0
    ev["service_hours"] = service.where(ev[END].notna())
    ev["step"] = grouped.cumcount() + 1
    return ev


def case_frame(events: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """One row per case: start, end, elapsed time, SLA outcome, rework count."""
    if events.empty:
        return pd.DataFrame(
            columns=[
                "start_ts", "end_ts", "last_activity", "priority", "completed",
                "elapsed_hours", "cycle_hours", "age_hours", "wait_hours",
                "service_hours", "n_events", "rework_events", "breached", "overdue",
            ]
        )

    ev = enrich_events(events)
    first = ev.groupby(CASE, sort=True).head(1).set_index(CASE)
    last = ev.groupby(CASE, sort=True).tail(1).set_index(CASE)
    as_of = ev[END].max() if ev[END].notna().any() else ev[TS].max()

    cases = pd.DataFrame(index=first.index)
    cases.index.name = CASE
    cases["start_ts"] = first[TS]
    cases["end_ts"] = last[END].where(last[END].notna(), last[TS])
    cases["last_activity"] = last[ACT]
    cases["priority"] = first[PRIO].fillna("normal")
    cases["completed"] = cases["last_activity"].isin(settings.end_activities)
    cases["elapsed_hours"] = (cases["end_ts"] - cases["start_ts"]).dt.total_seconds() / 3600.0
    cases["cycle_hours"] = cases["elapsed_hours"].where(cases["completed"])
    cases["age_hours"] = ((as_of - cases["start_ts"]).dt.total_seconds() / 3600.0).where(~cases["completed"])
    cases["wait_hours"] = ev.groupby(CASE, sort=True)["wait_hours"].sum()
    cases["service_hours"] = ev.groupby(CASE, sort=True)["service_hours"].sum(min_count=1)
    cases["n_events"] = ev.groupby(CASE, sort=True).size()
    repeated = ev.groupby([CASE, ACT], sort=True).size().reset_index(name="n")
    cases["rework_events"] = (
        repeated.assign(extra=lambda frame: (frame["n"] - 1).clip(lower=0))
        .groupby(CASE, sort=True)["extra"]
        .sum()
        .reindex(cases.index)
        .fillna(0)
        .astype(int)
    )
    cases["breached"] = cases["completed"] & (cases["cycle_hours"] > settings.sla_hours)
    cases["overdue"] = (~cases["completed"]) & (cases["age_hours"] > settings.sla_hours)
    cases["as_of"] = as_of
    return cases


def cycle_time_stats(cases: pd.DataFrame, settings: Settings) -> dict:
    """Distribution of end-to-end cycle time for completed cases."""
    done = cases[cases["completed"]]
    if done.empty:
        return {"completed_cases": 0}
    cycle = done["cycle_hours"]
    return {
        "completed_cases": int(len(done)),
        "mean_hours": round(float(cycle.mean()), 2),
        "median_hours": round(float(cycle.median()), 2),
        "p90_hours": round(float(cycle.quantile(0.90)), 2),
        "p95_hours": round(float(cycle.quantile(0.95)), 2),
        "min_hours": round(float(cycle.min()), 2),
        "max_hours": round(float(cycle.max()), 2),
        "std_hours": round(float(cycle.std(ddof=0)), 2),
        "sla_hours": settings.sla_hours,
    }


def throughput_series(cases: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """Cases completed per period, by the time they were closed."""
    done = cases[cases["completed"]].copy()
    if done.empty:
        return pd.DataFrame(columns=["period", "completed"])
    done["period"] = done["end_ts"].dt.to_period("D" if freq == "D" else "W").dt.start_time
    series = done.groupby("period").size().reset_index(name="completed")
    return series.sort_values("period")


def throughput_stats(cases: pd.DataFrame) -> dict:
    """Average daily throughput and the recent trend."""
    done = cases[cases["completed"]]
    if done.empty:
        return {"completed_cases": 0}
    series = throughput_series(cases)
    per_day = float(series["completed"].mean()) if not series.empty else 0.0
    if len(series) >= 14:
        recent = float(series["completed"].tail(7).mean())
        prior = float(series["completed"].tail(14).head(7).mean())
    else:
        recent = prior = per_day
    trend = (recent - prior) / prior * 100 if prior else 0.0
    return {
        "average_per_day": round(per_day, 2),
        "last_7_days_per_day": round(recent, 2),
        "previous_7_days_per_day": round(prior, 2),
        "trend_pct": round(trend, 1),
        "active_days": int(series["period"].nunique()),
    }


def stage_summary(events: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Time spent per stage: waiting, working, and total."""
    ev = enrich_events(events)
    grouped = ev.groupby(ACT, sort=False)
    stage = pd.DataFrame(
        {
            "occurrences": grouped.size(),
            "cases": grouped[CASE].nunique(),
            "wait_hours_total": grouped["wait_hours"].sum(),
            "wait_hours_mean": grouped["wait_hours"].mean(),
            "wait_hours_p90": grouped["wait_hours"].quantile(0.90),
            "service_hours_total": grouped["service_hours"].sum(),
            "service_hours_mean": grouped["service_hours"].mean(),
            "service_hours_p90": grouped["service_hours"].quantile(0.90),
        }
    )
    stage["total_hours_mean"] = stage["wait_hours_mean"].fillna(0) + stage["service_hours_mean"].fillna(0)
    stage["share_of_total_wait"] = (
        stage["wait_hours_total"] / stage["wait_hours_total"].sum()
        if stage["wait_hours_total"].sum()
        else 0.0
    )
    if settings.stage_sla_hours:
        targets = stage.index.map(settings.stage_sla_hours).astype(float)
        stage["sla_target_hours"] = targets
        within = np.where(pd.notna(targets), stage["total_hours_mean"] <= targets, None)
        stage["within_stage_sla"] = pd.Series(within, index=stage.index, dtype=object).map(
            {True: "yes", False: "no"}
        )
    stage = stage.round(3).sort_values("wait_hours_total", ascending=False)
    return stage.reset_index().rename(columns={ACT: "activity"})


def sla_summary(cases: pd.DataFrame, settings: Settings) -> dict:
    """Actual performance against the SLA, for closed and open cases."""
    done = cases[cases["completed"]]
    open_cases = cases[~cases["completed"]]
    met = int((~done["breached"]).sum()) if not done.empty else 0
    breached = int(done["breached"].sum()) if not done.empty else 0
    compliance = (met / len(done) * 100) if len(done) else None
    return {
        "sla_hours": settings.sla_hours,
        "completed_cases": int(len(done)),
        "met_sla": met,
        "breached_sla": breached,
        "compliance_pct": None if compliance is None else round(compliance, 1),
        "open_cases": int(len(open_cases)),
        "open_overdue": int(open_cases["overdue"].sum()) if not open_cases.empty else 0,
        "open_overdue_pct": (
            round(float(open_cases["overdue"].mean()) * 100, 1) if not open_cases.empty else None
        ),
        "median_hours_to_sla": (
            round(float((settings.sla_hours - done["cycle_hours"]).median()), 2) if not done.empty else None
        ),
    }


def performance_summary(cases: pd.DataFrame, settings: Settings) -> dict:
    """A transparent composite: SLA compliance, first-pass yield, touch-time ratio."""
    done = cases[cases["completed"]]
    sla = sla_summary(cases, settings)
    if done.empty:
        return {"sla": sla, "process_performance_index": None}

    first_pass = float((done["rework_events"] == 0).mean()) * 100
    touch = float(done["service_hours"].sum() / done["cycle_hours"].sum() * 100) if done["cycle_hours"].sum() else 0.0
    touch_target = 25.0
    compliance = sla["compliance_pct"] or 0.0
    index = 0.4 * compliance + 0.3 * first_pass + 0.3 * min(100.0, touch / touch_target * 100)
    return {
        "sla": sla,
        "first_pass_yield_pct": round(first_pass, 1),
        "touch_time_ratio_pct": round(touch, 1),
        "touch_time_target_pct": touch_target,
        "process_performance_index": round(index, 1),
        "index_formula": "0.4*SLA compliance + 0.3*first-pass yield + 0.3*min(100, touch ratio/25%)",
    }


def load_and_measure(events: pd.DataFrame, settings: Settings) -> dict:
    """Convenience bundle used by the report, the API and the dashboard."""
    cases = case_frame(events, settings)
    return {
        "cases": cases,
        "cycle_time": cycle_time_stats(cases, settings),
        "throughput": throughput_stats(cases),
        "throughput_series": throughput_series(cases),
        "sla": sla_summary(cases, settings),
        "performance": performance_summary(cases, settings),
        "stages": stage_summary(events, settings),
    }
