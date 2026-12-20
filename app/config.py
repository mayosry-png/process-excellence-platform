"""Runtime configuration.

Everything is resolved from environment variables so the same code runs in
tests, locally and in Docker without edits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "process.db"


def _parse_stage_sla(raw: str) -> dict[str, float]:
    """Parse 'Legal Review=8, Compliance Check=4' into {stage: hours}."""
    targets: dict[str, float] = {}
    for part in raw.split(","):
        if "=" not in part:
            continue
        name, value = part.split("=", 1)
        try:
            targets[name.strip()] = float(value)
        except ValueError:
            continue
    return targets


@dataclass(frozen=True)
class Settings:
    """Settings the pipeline needs, resolved once per run."""

    db_path: Path
    sla_hours: float
    end_activities: tuple[str, ...]
    priority_rank: dict[str, int] = field(default_factory=lambda: {"high": 0, "normal": 1, "low": 2})
    stage_sla_hours: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        db_path = Path(os.environ.get("PEP_DB_PATH", str(DEFAULT_DB_PATH))).expanduser()
        sla_hours = float(os.environ.get("PEP_SLA_HOURS", "24"))
        ends = os.environ.get("PEP_END_ACTIVITIES", "Case Closed")
        end_activities = tuple(part.strip() for part in ends.split(",") if part.strip())
        stage_sla = _parse_stage_sla(os.environ.get("PEP_STAGE_SLA", ""))
        return cls(
            db_path=db_path,
            sla_hours=sla_hours,
            end_activities=end_activities,
            stage_sla_hours=stage_sla,
        )

    def with_db(self, db_path: str | Path) -> "Settings":
        """Return a copy that points at another database (used by tests)."""
        return Settings(
            db_path=Path(db_path),
            sla_hours=self.sla_hours,
            end_activities=self.end_activities,
            priority_rank=self.priority_rank,
            stage_sla_hours=self.stage_sla_hours,
        )

    def with_stage_sla(self, targets: dict[str, float]) -> "Settings":
        return Settings(
            db_path=self.db_path,
            sla_hours=self.sla_hours,
            end_activities=self.end_activities,
            priority_rank=self.priority_rank,
            stage_sla_hours=dict(targets),
        )
