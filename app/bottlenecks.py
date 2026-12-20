"""Bottleneck detection and rework analysis.

A bottleneck is where work waits. The platform measures three signals per
stage and per resource: queueing delay (waiting hours), capacity pressure
(utilisation) and rework volume (how many extra passes a stage forces). The
composite score weights those three and the formula is printed next to every
table it produces, so nobody has to guess what it means.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analytics import ACT, CASE, END, RES, TS, enrich_events

SCORE_WEIGHTS = {"wait_share": 0.5, "utilisation": 0.3, "rework": 0.2}


def _window_hours(events: pd.DataFrame) -> float:
    start = events[TS].min()
    end = events[END].max() if events[END].notna().any() else events[TS].max()
    hours = (end - start).total_seconds() / 3600.0
    return max(hours, 1.0)


def _rework_by_activity(events: pd.DataFrame) -> pd.Series:
    counts = events.groupby([CASE, ACT], sort=True).size().reset_index(name="n")
    counts["extra"] = (counts["n"] - 1).clip(lower=0)
    return counts.groupby(ACT)["extra"].sum()


def activity_bottlenecks(events: pd.DataFrame) -> pd.DataFrame:
    """Rank stages by waiting time, capacity pressure and rework."""
    if events.empty:
        return pd.DataFrame()
    ev = enrich_events(events)
    window = _window_hours(ev)
    grouped = ev.groupby(ACT, sort=False)

    table = pd.DataFrame(
        {
            "cases": grouped[CASE].nunique(),
            "occurrences": grouped.size(),
            "wait_hours_total": grouped["wait_hours"].sum(),
            "wait_hours_mean": grouped["wait_hours"].mean(),
            "wait_hours_p90": grouped["wait_hours"].quantile(0.90),
            "wait_hours_max": grouped["wait_hours"].max(),
            "service_hours_total": grouped["service_hours"].sum(),
            "service_hours_mean": grouped["service_hours"].mean(),
            "resources": grouped[RES].nunique(),
        }
    )
    rework = _rework_by_activity(ev).reindex(table.index).fillna(0)
    table["rework_events"] = rework.astype(int)
    table["rework_rate"] = (table["rework_events"] / table["cases"]).round(3)
    table["utilisation"] = (
        table["service_hours_total"] / (table["resources"].clip(lower=1) * window)
    ).round(3)

    total_wait = table["wait_hours_total"].sum()
    wait_share = table["wait_hours_total"] / total_wait if total_wait else table["wait_hours_total"] * 0
    max_util = table["utilisation"].max() or 1.0
    max_rework = table["rework_events"].max() or 1.0
    table["bottleneck_score"] = (
        SCORE_WEIGHTS["wait_share"] * wait_share
        + SCORE_WEIGHTS["utilisation"] * (table["utilisation"] / max_util)
        + SCORE_WEIGHTS["rework"] * (table["rework_events"] / max_rework)
    ).round(4)
    table["wait_share"] = wait_share.round(3)
    table = table.sort_values(["bottleneck_score", "wait_hours_total"], ascending=False)
    return table.reset_index().rename(columns={ACT: "activity"}).round(3)


def resource_bottlenecks(events: pd.DataFrame) -> pd.DataFrame:
    """Rank people by workload and capacity pressure."""
    if events.empty:
        return pd.DataFrame()
    ev = enrich_events(events)
    window = _window_hours(ev)
    known = ev.dropna(subset=[RES])
    if known.empty:
        return pd.DataFrame()
    grouped = known.groupby(RES, sort=False)
    table = pd.DataFrame(
        {
            "activity": grouped[ACT].agg(lambda values: values.mode().iat[0]),
            "cases": grouped[CASE].nunique(),
            "occurrences": grouped.size(),
            "service_hours_total": grouped["service_hours"].sum(),
            "service_hours_mean": grouped["service_hours"].mean(),
            "wait_hours_before": grouped["wait_hours"].sum(),
        }
    )
    table["utilisation"] = (table["service_hours_total"] / window).round(3)
    table = table.sort_values(["utilisation", "service_hours_total"], ascending=False)
    return table.reset_index().rename(columns={RES: "resource"}).round(3)


def rework_summary(events: pd.DataFrame) -> pd.DataFrame:
    """Stages that get repeated inside a case, and what the repetition costs."""
    if events.empty:
        return pd.DataFrame()
    ev = enrich_events(events)
    counts = ev.groupby([CASE, ACT], sort=True).size().reset_index(name="n")
    repeated = counts[counts["n"] > 1]
    if repeated.empty:
        return pd.DataFrame()
    extra = repeated.assign(extra=repeated["n"] - 1)
    table = (
        extra.groupby(ACT)
        .agg(cases_affected=(CASE, "nunique"), extra_occurrences=("extra", "sum"))
        .reset_index()
    )
    service = ev.groupby(ACT)["service_hours"].mean()
    wait = ev.groupby(ACT)["wait_hours"].mean()
    table["avg_service_hours"] = table["activity"].map(service).round(3)
    table["avg_wait_hours"] = table["activity"].map(wait).round(3)
    table["estimated_extra_hours"] = (
        table["extra_occurrences"] * (table["avg_service_hours"].fillna(0) + table["avg_wait_hours"].fillna(0))
    ).round(1)
    total_cases = ev[CASE].nunique()
    table["share_of_cases"] = (table["cases_affected"] / total_cases).round(3)
    return table.sort_values("extra_occurrences", ascending=False).round(3)


def rework_paths(events: pd.DataFrame) -> pd.DataFrame:
    """Which transition sends a case backwards, and how often."""
    if events.empty:
        return pd.DataFrame()
    ev = enrich_events(events)
    ev["next_activity"] = ev.groupby(CASE)[ACT].shift(-1)
    # A transition is rework when the next activity has already happened in this case.
    ev["occ"] = ev.groupby([CASE, ACT]).cumcount()
    ev["next_occ"] = ev.groupby(CASE)["occ"].shift(-1)
    backwards = ev[ev["next_occ"].fillna(0) >= 1]
    if backwards.empty:
        return pd.DataFrame()
    table = (
        backwards.groupby([ACT, "next_activity"])
        .agg(occurrences=(CASE, "size"), cases=(CASE, "nunique"))
        .reset_index()
        .rename(columns={ACT: "from_activity", "next_activity": "to_activity"})
        .sort_values("occurrences", ascending=False)
    )
    return table.round(3)


def top_bottleneck(activity_table: pd.DataFrame) -> str | None:
    if activity_table is None or activity_table.empty:
        return None
    return str(activity_table.iloc[0]["activity"])


def _normalised(series: pd.Series) -> pd.Series:
    span = series.max() - series.min()
    if not span:
        return series * 0
    return (series - series.min()) / span


def detect(events: pd.DataFrame) -> dict:
    """Everything bottleneck-related in one bundle."""
    activities = activity_bottlenecks(events)
    resources = resource_bottlenecks(events)
    rework = rework_summary(events)
    paths = rework_paths(events)
    return {
        "activities": activities,
        "resources": resources,
        "rework": rework,
        "rework_paths": paths,
        "top_bottleneck": top_bottleneck(activities),
    }
