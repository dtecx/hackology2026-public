from __future__ import annotations

import os
import time
from dataclasses import dataclass, field


@dataclass
class TimeGuard:
    total_budget_seconds: float
    started_at: float = field(default_factory=time.monotonic)

    @classmethod
    def from_env(cls, total_budget_seconds: float) -> "TimeGuard":
        budget = float(os.environ.get("SHELFSIGHT_TIME_BUDGET_SECONDS", str(total_budget_seconds)))
        return cls(total_budget_seconds=budget)

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_at

    @property
    def remaining_seconds(self) -> float:
        return max(self.total_budget_seconds - self.elapsed_seconds, 0.0)

    def should_stop(self, reserve_seconds: float = 15.0) -> bool:
        return self.remaining_seconds <= reserve_seconds
