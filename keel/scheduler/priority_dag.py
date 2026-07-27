"""Priority-ordered wave scheduling on top of the existing DAG.

Extends DAG with per-task integer priority so that within each wave
tasks are returned sorted highest-priority first (stable, so ties
preserve insertion order).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from keel.scheduler.dag import DAG
from keel.workers.base import TaskSpec


@dataclass
class PriorityTask(TaskSpec):
    """A TaskSpec with an additional integer priority field.

    Higher value = higher priority.  Ties are broken by insertion order
    (Python's sort is stable).
    """

    priority: int = 0


class PriorityDAG(DAG):
    """DAG subclass that sorts each wave by priority (descending)."""

    def __init__(self, tasks: list[PriorityTask]) -> None:
        super().__init__(tasks)

    def waves(self) -> list[list[PriorityTask]]:  # type: ignore[override]
        """Return dependency waves; within each wave tasks are sorted by priority desc."""
        raw_waves = super().waves()
        return [
            sorted(wave, key=lambda t: getattr(t, "priority", 0), reverse=True)
            for wave in raw_waves
        ]
