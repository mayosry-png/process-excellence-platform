"""SLA-breach risk for open cases.

The model is deliberately small and explainable: a logistic regression over
features that are known at the moment of scoring (how long the case has been
open, where it is, how much it has waited, whether it has already looped back).
It is trained on completed cases only, using each case's state part-way through
its life, and evaluated on cases that started after the training period - a
time-based split, not a random one, because that is how the model is used.

What this is not: a prediction of the future from thin air. On the bundled
synthetic data it separates breaching from non-breaching cases reasonably; on
another organisation's data it must be retrained and re-evaluated before anyone
trusts a number from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .analytics import ACT, CASE, END, PRIO, TS, case_frame, enrich_events
from .config import Settings

CATEGORICAL_FEATURES = ["current_activity", "priority", "start_weekday"]
NUMERIC_FEATURES = [
    "elapsed_hours",
    "events_so_far",
    "distinct_activities",
    "rework_events",
    "wait_hours_so_far",
    "service_hours_so_far",
    "mean_wait_hours",
    "work_in_progress",
    "stage_backlog",
    "start_hour",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class RiskModel:
    pipeline: Pipeline
    threshold: float
    metrics: dict = field(default_factory=dict)
    coefficients: pd.DataFrame = field(default_factory=pd.DataFrame)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(frame[FEATURES])[:, 1]


def _wip_counts(starts: np.ndarray, ends: np.ndarray, times: np.ndarray) -> np.ndarray:
    """How many cases were open at each moment (start <= t < end)."""
    if len(starts) == 0:
        return np.zeros(len(times), dtype=int)
    starts_sorted = np.sort(starts)
    ends_sorted = np.sort(ends)
    return np.searchsorted(starts_sorted, times, side="right") - np.searchsorted(
        ends_sorted, times, side="left"
    )


def _backlog_index(ev: pd.DataFrame) -> dict:
    """Per activity: sorted queue-arrival and queue-departure times."""
    index: dict = {}
    queued = ev.dropna(subset=["wait_start"])
    for activity, group in queued.groupby(ACT):
        arrivals = group["wait_start"].astype("int64").to_numpy() / 1e9
        departures = group[TS].astype("int64").to_numpy() / 1e9
        index[activity] = (np.sort(arrivals), np.sort(departures))
    return index


def _backlog_at(index: dict, activity: str, moment: pd.Timestamp) -> int:
    """How many cases were queued at this stage at this moment."""
    if activity not in index:
        return 0
    arrivals, departures = index[activity]
    stamp = moment.value / 1e9
    return int(np.searchsorted(arrivals, stamp, side="right") - np.searchsorted(departures, stamp, side="left"))


def _prefix_features(prefix: pd.DataFrame, start_ts: pd.Timestamp, priority: str) -> dict:
    activity_counts = prefix[ACT].value_counts()
    rework = int((activity_counts - 1).clip(lower=0).sum())
    wait = float(prefix["wait_hours"].sum())
    service = float(prefix["service_hours"].sum()) if prefix["service_hours"].notna().any() else 0.0
    last = prefix.iloc[-1]
    snapshot_ts = last[END] if pd.notna(last[END]) else last[TS]
    return {
        "snapshot_ts": snapshot_ts,
        "current_activity": str(last[ACT]),
        "priority": priority,
        "start_weekday": start_ts.day_name()[:3],
        "start_hour": int(start_ts.hour),
        "elapsed_hours": round(float((snapshot_ts - start_ts).total_seconds() / 3600.0), 3),
        "events_so_far": int(len(prefix)),
        "distinct_activities": int(prefix[ACT].nunique()),
        "rework_events": rework,
        "wait_hours_so_far": round(wait, 3),
        "service_hours_so_far": round(service, 3),
        "mean_wait_hours": round(wait / max(len(prefix), 1), 3),
    }


def _default_checkpoints(cases: pd.DataFrame, settings: Settings) -> tuple[float, ...]:
    """Snapshot times as a fraction of the SLA, capped by how long cases really take."""
    done = cases[cases["completed"]]
    if done.empty:
        return (settings.sla_hours * 0.25, settings.sla_hours * 0.5)
    median_life = float(done["cycle_hours"].median())
    usable = [settings.sla_hours * fraction for fraction in (0.25, 0.5, 0.75) if settings.sla_hours * fraction < 0.9 * median_life]
    if not usable:
        usable = [median_life * fraction for fraction in (0.25, 0.5, 0.75)]
    return tuple(round(hours, 3) for hours in usable)


def build_snapshot_frame(
    events: pd.DataFrame,
    cases: pd.DataFrame,
    settings: Settings,
    checkpoints: tuple[float, ...] | None = None,
    include_open: bool = False,
) -> pd.DataFrame:
    """One row per case per checkpoint: the case's state at a fixed time.

    Training snapshots are taken at fixed hours after the case started (a
    quarter and a half of the SLA window), never at a fixed fraction of the
    case's own life: a fraction would leak the outcome, because "half way
    through a slow case" already encodes slowness.
    """
    ev = enrich_events(events)
    if checkpoints is None:
        checkpoints = _default_checkpoints(cases, settings)
    starts = cases["start_ts"].astype("int64").to_numpy() / 1e9
    ends = cases["end_ts"].astype("int64").to_numpy() / 1e9
    backlog_index = _backlog_index(ev)

    rows = []
    for case_id, group in ev.groupby(CASE, sort=True):
        if case_id not in cases.index:
            continue
        completed = bool(cases.at[case_id, "completed"])
        start_ts = cases.at[case_id, "start_ts"]
        priority = str(cases.at[case_id, "priority"])
        finish_ts = cases.at[case_id, "end_ts"]

        if not completed:
            if not include_open:
                continue
            row = _prefix_features(group, start_ts, priority)
            row["stage_backlog"] = _backlog_at(backlog_index, row["current_activity"], row["snapshot_ts"])
            row.update({"case_id": case_id, "completed": False, "label": np.nan, "checkpoint_hours": np.nan})
            rows.append(row)
            continue

        life_hours = float((finish_ts - start_ts).total_seconds() / 3600.0)
        for hours in checkpoints:
            if life_hours <= hours:
                continue  # the case was already closed at this checkpoint
            cutoff = start_ts + pd.Timedelta(hours=hours)
            prefix = group[(group[END].fillna(group[TS])) <= cutoff]
            if prefix.empty:
                continue
            row = _prefix_features(prefix, start_ts, priority)
            row["snapshot_ts"] = cutoff
            row["stage_backlog"] = _backlog_at(backlog_index, row["current_activity"], cutoff)
            row.update(
                {
                    "case_id": case_id,
                    "completed": True,
                    "label": int(bool(cases.at[case_id, "breached"])),
                    "checkpoint_hours": hours,
                }
            )
            rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["case_id", "completed", "label", "checkpoint_hours", "snapshot_ts"] + FEATURES)
    frame = pd.DataFrame(rows)
    snapshots = frame["snapshot_ts"].astype("int64").to_numpy() / 1e9
    frame["work_in_progress"] = _wip_counts(starts, ends, snapshots)
    return frame


def _build_pipeline(seed: int) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    return Pipeline([("prep", prep), ("model", model)])


def _coefficient_table(pipeline: Pipeline) -> pd.DataFrame:
    names = list(pipeline.named_steps["prep"].get_feature_names_out())
    coefs = pipeline.named_steps["model"].coef_.ravel()
    table = pd.DataFrame({"feature": names, "coefficient": coefs})
    table["feature"] = table["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    return table.sort_values("coefficient", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def train_risk_model(
    events: pd.DataFrame,
    cases: pd.DataFrame,
    settings: Settings,
    checkpoints: tuple[float, ...] | None = None,
    train_share: float = 0.8,
    seed: int = 7,
) -> RiskModel:
    """Fit the breach model on the earlier part of the period, test on the rest."""
    frame = build_snapshot_frame(events, cases, settings, checkpoints=checkpoints)
    frame = frame[frame["completed"]].copy()
    if frame.empty:
        raise ValueError("No completed cases long enough to snapshot: cannot train a risk model")
    if frame["label"].nunique() < 2:
        raise ValueError("All completed cases share one SLA outcome: cannot train a risk model")

    frame = frame.join(cases[["start_ts"]], on="case_id")
    frame = frame.sort_values("start_ts").reset_index(drop=True)
    cut = int(len(frame) * train_share)
    cut = min(max(cut, 1), len(frame) - 1)
    train, test = frame.iloc[:cut], frame.iloc[cut:]

    pipeline = _build_pipeline(seed)
    pipeline.fit(train[FEATURES], train["label"])

    train_proba = pipeline.predict_proba(train[FEATURES])[:, 1]
    threshold = _best_threshold(train["label"].to_numpy(), train_proba)

    metrics = {"train_rows": int(len(train)), "test_rows": int(len(test)), "threshold": round(float(threshold), 3)}
    metrics["positive_rate_train"] = round(float(train["label"].mean()), 3)
    metrics["positive_rate_test"] = round(float(test["label"].mean()), 3)

    if test["label"].nunique() >= 2:
        test_proba = pipeline.predict_proba(test[FEATURES])[:, 1]
        precision, recall, f1, _ = precision_recall_fscore_support(
            test["label"], (test_proba >= threshold).astype(int), average="binary", zero_division=0
        )
        precision50, recall50, f150, _ = precision_recall_fscore_support(
            test["label"], (test_proba >= 0.5).astype(int), average="binary", zero_division=0
        )
        metrics.update(
            {
                "roc_auc": round(float(roc_auc_score(test["label"], test_proba)), 3),
                "brier_score": round(float(brier_score_loss(test["label"], test_proba)), 3),
                "precision_at_threshold": round(float(precision), 3),
                "recall_at_threshold": round(float(recall), 3),
                "f1_at_threshold": round(float(f1), 3),
                "precision_at_0_5": round(float(precision50), 3),
                "recall_at_0_5": round(float(recall50), 3),
                "f1_at_0_5": round(float(f150), 3),
                "test_period_start": str(test["start_ts"].min()),
            }
        )
    else:
        metrics["note"] = "Hold-out period has a single outcome class; AUC and precision are not defined."

    metrics["baseline_rate"] = metrics["positive_rate_train"]
    metrics.update(_time_series_cv(frame, seed))
    return RiskModel(pipeline=pipeline, threshold=float(threshold), metrics=metrics, coefficients=_coefficient_table(pipeline))


def _time_series_cv(frame: pd.DataFrame, seed: int, folds: int = 4) -> dict:
    """Walk-forward validation across the whole period, as a second estimate."""
    from sklearn.model_selection import TimeSeriesSplit

    scores = []
    for train_idx, test_idx in TimeSeriesSplit(n_splits=folds).split(frame):
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        if train["label"].nunique() < 2 or test["label"].nunique() < 2:
            continue
        pipeline = _build_pipeline(seed)
        pipeline.fit(train[FEATURES], train["label"])
        scores.append(float(roc_auc_score(test["label"], pipeline.predict_proba(test[FEATURES])[:, 1])))
    if not scores:
        return {}
    return {
        "time_series_cv_auc_mean": round(float(np.mean(scores)), 3),
        "time_series_cv_folds": len(scores),
    }


def _best_threshold(labels: np.ndarray, proba: np.ndarray) -> float:
    best, best_f1 = 0.5, -1.0
    for candidate in np.round(np.arange(0.1, 0.91, 0.05), 2):
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, (proba >= candidate).astype(int), average="binary", zero_division=0
        )
        if f1 > best_f1:
            best, best_f1 = float(candidate), float(f1)
    return best


def _drivers(model: RiskModel, row: pd.Series, top: int = 3) -> str:
    prep = model.pipeline.named_steps["prep"]
    names = list(prep.get_feature_names_out())
    values = prep.transform(pd.DataFrame([row[FEATURES]]))
    values = np.asarray(values).ravel()
    coefs = model.pipeline.named_steps["model"].coef_.ravel()
    contributions = values * coefs
    order = np.argsort(-contributions)[:top]
    parts = []
    for index in order:
        if contributions[index] <= 0:
            continue
        name = names[index].replace("num__", "").replace("cat__", "")
        parts.append(f"{name} ({contributions[index]:+.2f})")
    return "; ".join(parts) if parts else "no strong driver"


def score_open_cases(
    events: pd.DataFrame, cases: pd.DataFrame, settings: Settings, model: RiskModel, top: int = 3
) -> pd.DataFrame:
    """Risk score for every case that is still open."""
    frame = build_snapshot_frame(events, cases, settings, include_open=True)
    open_rows = frame[~frame["completed"]].copy()
    if open_rows.empty:
        return pd.DataFrame(
            columns=["case_id", "risk", "band", "current_activity", "elapsed_hours", "priority", "drivers", "scored_at"]
        )
    probabilities = model.predict_proba(open_rows)
    open_rows["risk"] = np.round(probabilities, 3)
    high = model.threshold
    open_rows["band"] = np.where(open_rows["risk"] >= high, "high", np.where(open_rows["risk"] >= high * 0.6, "medium", "low"))
    open_rows["drivers"] = [
        _drivers(model, row, top=top) for _, row in open_rows.iterrows()
    ]
    open_rows["scored_at"] = open_rows["snapshot_ts"].astype(str)
    columns = ["case_id", "risk", "band", "current_activity", "elapsed_hours", "priority", "drivers", "scored_at"]
    return open_rows[columns].sort_values("risk", ascending=False).reset_index(drop=True)


def model_summary(model: RiskModel) -> dict:
    top = model.coefficients.head(5)
    return {
        "metrics": model.metrics,
        "threshold": round(model.threshold, 3),
        "top_drivers": [
            {"feature": row.feature, "coefficient": round(float(row.coefficient), 3)} for row in top.itertuples()
        ],
        "features": FEATURES,
    }
