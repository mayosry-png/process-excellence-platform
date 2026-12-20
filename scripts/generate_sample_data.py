"""Generate a synthetic but realistic process event log.

The simulated process is a document / contract review and approval lifecycle:

    Request Received -> Registration -> Legal Review -> Compliance Check
        -> Business Approval -> Signature -> Archival -> Case Closed

with two rework loops: a clarification request that sends the case back to
Legal Review, and a compliance remediation that sends it back to Compliance
Check. Cases arrive with a daily rhythm, queue in front of every stage and are
served by a limited pool of people, so the congestion in the log is a
consequence of the staffing and service times below, not something drawn by
hand.

This is synthetic data: no real company, contract or person is in it. Every
number the platform reports about this file is a number about this simulation.

Usage:
    python scripts/generate_sample_data.py --out data/sample_event_log.csv
"""

from __future__ import annotations

import argparse
import csv
import heapq
import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

END_ACTIVITY = "Case Closed"


@dataclass(frozen=True)
class Activity:
    name: str
    code: str
    mean_hours: float
    sigma: float
    staff: int


CHAIN: list[Activity] = [
    Activity("Request Received", "REQ", 0.30, 0.30, 2),
    Activity("Registration", "REG", 0.50, 0.35, 2),
    Activity("Legal Review", "LEG", 5.00, 0.40, 3),
    Activity("Compliance Check", "CMP", 2.00, 0.40, 2),
    Activity("Business Approval", "APR", 1.50, 0.50, 2),
    Activity("Signature", "SIG", 1.00, 0.40, 2),
    Activity("Archival", "ARC", 0.30, 0.30, 1),
    Activity(END_ACTIVITY, "CLS", 0.10, 0.20, 1),
]


@dataclass(frozen=True)
class Loop:
    """A rework loop: with `probability`, `origin` bounces through `step`."""

    origin: str
    step: Activity
    probability: float


LOOPS: list[Loop] = [
    Loop("Legal Review", Activity("Clarification Requested", "CLR", 0.50, 0.40, 1), 0.15),
    Loop("Compliance Check", Activity("Compliance Remediation", "REM", 2.50, 0.40, 1), 0.12),
]
LOOP_BY_ORIGIN = {loop.origin: loop for loop in LOOPS}
LOOP_STEP_NAMES = {loop.step.name for loop in LOOPS}
ALL_ACTIVITIES = CHAIN + [loop.step for loop in LOOPS]
CHAIN_INDEX = {activity.name: index for index, activity in enumerate(CHAIN)}

HOUR_WEIGHTS = [1.7 if 8 <= hour < 18 else 0.35 for hour in range(24)]


def _poisson(rng: random.Random, lam: float) -> int:
    """Knuth's method: good enough for the small rates used here."""
    if lam <= 0:
        return 0
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


class Simulator:
    """A small event-driven queueing simulation of the process."""

    def __init__(self, rng: random.Random, max_loops: int = 2) -> None:
        self.rng = rng
        self.max_loops = max_loops
        self.activities = {activity.name: activity for activity in ALL_ACTIVITIES}
        self.servers = {
            name: [(0.0, index) for index in range(activity.staff)]
            for name, activity in self.activities.items()
        }
        for heap in self.servers.values():
            heapq.heapify(heap)
        self.queues: dict[str, list] = {name: [] for name in self.activities}
        self.records: list[tuple] = []
        self.events: list[tuple] = []
        self.clock = 0.0
        self._seq = 0

    def _push(self, when: float, kind: str, payload: tuple) -> None:
        self._seq += 1
        heapq.heappush(self.events, (when, self._seq, kind, payload))

    def add_case(self, case_id: str, arrival: float, priority: str) -> None:
        state = {"id": case_id, "priority": priority, "loops": {}, "return_to": None}
        self._push(arrival, "arrive", (state,))

    def run(self, horizon: float | None = None) -> None:
        while self.events:
            when, _, kind, payload = heapq.heappop(self.events)
            if horizon is not None and when > horizon:
                break
            self.clock = when
            if kind == "arrive":
                (state,) = payload
                self._enqueue(state, CHAIN[0].name)
            elif kind == "next":
                state, activity = payload
                nxt = self._next_activity(state, activity)
                if nxt is not None:
                    self._enqueue(state, nxt)
            self._dispatch()

    def _enqueue(self, state: dict, activity: str) -> None:
        rank = 0 if state["priority"] == "high" else 1
        self._seq += 1
        heapq.heappush(self.queues[activity], (rank, self.clock, self._seq, state))

    def _service_hours(self, activity: str) -> float:
        spec = self.activities[activity]
        mu = math.log(spec.mean_hours) - (spec.sigma ** 2) / 2
        return max(0.02, self.rng.lognormvariate(mu, spec.sigma))

    def _dispatch(self) -> None:
        for name, queue in self.queues.items():
            servers = self.servers[name]
            while queue and servers[0][0] <= self.clock:
                free_at, index = heapq.heappop(servers)
                start = max(self.clock, free_at)
                end = start + self._service_hours(name)
                heapq.heappush(servers, (end, index))
                _, _, _, state = heapq.heappop(queue)
                self.records.append(
                    (
                        state["id"],
                        name,
                        start,
                        end,
                        f"{self.activities[name].code}-{index + 1:02d}",
                        state["priority"],
                    )
                )
                self._push(end, "next", (state, name))

    def _next_activity(self, state: dict, activity: str) -> str | None:
        if activity == END_ACTIVITY:
            return None
        if activity in LOOP_STEP_NAMES:
            target = state.pop("return_to", None)
            return target
        loop = LOOP_BY_ORIGIN.get(activity)
        if loop is not None and state["loops"].get(activity, 0) < self.max_loops:
            if self.rng.random() < loop.probability:
                state["loops"][activity] = state["loops"].get(activity, 0) + 1
                state["return_to"] = loop.origin
                return loop.step.name
        return CHAIN[CHAIN_INDEX[activity] + 1].name


def generate(cases_per_day: int, days: int, seed: int, start: datetime) -> list[tuple]:
    rng = random.Random(seed)
    sim = Simulator(rng)
    weight_total = sum(HOUR_WEIGHTS)
    case_number = 0
    for day in range(days):
        for hour in range(24):
            expected = cases_per_day * HOUR_WEIGHTS[hour] / weight_total
            for _ in range(_poisson(rng, expected)):
                case_number += 1
                arrival = day * 24 + hour + rng.random()
                priority = "high" if rng.random() < 0.15 else "normal"
                sim.add_case(f"C-{case_number:05d}", arrival, priority)
    sim.run(horizon=float(days * 24))

    rows = []
    for case_id, activity, start_h, end_h, resource, priority in sim.records:
        rows.append(
            (
                case_id,
                activity,
                (start + timedelta(hours=start_h)).replace(microsecond=0).isoformat(),
                (start + timedelta(hours=end_h)).replace(microsecond=0).isoformat(),
                resource,
                priority,
            )
        )
    rows.sort(key=lambda row: (row[0], row[2]))
    return rows


def write_csv(rows: list[tuple], out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "activity", "timestamp", "end_timestamp", "resource", "priority"])
        writer.writerows(rows)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic process event log")
    parser.add_argument("--out", default="data/sample_event_log.csv")
    parser.add_argument("--cases", type=int, default=10, help="cases per day (average)")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", default="2026-09-01T00:00:00")
    args = parser.parse_args()

    rows = generate(args.cases, args.days, args.seed, datetime.fromisoformat(args.start))
    path = write_csv(rows, Path(args.out))
    cases = len({row[0] for row in rows})
    print(f"wrote {len(rows):,} events for {cases:,} cases over {args.days} days -> {path}")


if __name__ == "__main__":
    main()
