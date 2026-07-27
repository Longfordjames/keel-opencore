"""Commander — decomposes a goal into a task DAG.

The commander is the "brain" role. It can be backed by any planner (Claude Opus,
DeepSeek, Qwen, or a deterministic fallback) — mirroring the original repo's C/D/E/F
modes — but the scheduler below it is backend-agnostic. keel-core ships the
deterministic planner; keel-pro ships LLM planners.
"""

from __future__ import annotations

from typing import Protocol

from keel.scheduler.dag import DAG
from keel.workers.base import TaskSpec


class Planner(Protocol):
    def plan(self, goal: str, episode_id: str) -> DAG: ...


class SingleTaskPlanner:
    """Deterministic fallback: the whole goal is one task. Always available, no API."""

    def __init__(self, scope: str = "**", max_quota: int = 10) -> None:
        self.scope = scope
        self.max_quota = max_quota

    def plan(self, goal: str, episode_id: str) -> DAG:
        return DAG([
            TaskSpec(
                task_id="t1",
                episode_id=episode_id,
                instruction=goal,
                scope=self.scope,
                max_quota=self.max_quota,
            )
        ])


class FixedDAGPlanner:
    """Wrap a pre-built list of TaskSpecs (e.g. produced offline or by a pro planner)."""

    def __init__(self, tasks: list[TaskSpec]) -> None:
        self._tasks = tasks

    def plan(self, goal: str, episode_id: str) -> DAG:
        # rebind episode_id so audit records group under this run
        for t in self._tasks:
            t.episode_id = episode_id
        return DAG(self._tasks)


class Commander:
    def __init__(self, planner: Planner | None = None) -> None:
        self.planner: Planner = planner or SingleTaskPlanner()

    def decompose(self, goal: str, episode_id: str) -> DAG:
        dag = self.planner.plan(goal, episode_id)
        dag.validate()
        return dag
