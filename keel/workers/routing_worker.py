"""RoutingWorker: dispatches tasks to different WorkerAdapters based on scope-prefix patterns.

Selects the first route whose scope_prefix is a non-empty string prefix of task.scope.
Falls back to a designated fallback worker when no route matches. Records a routing_decision
audit entry before delegating, and tags result.worker with the routing path.
Pure stdlib — no third-party imports.
"""

from __future__ import annotations

from keel.workers.base import Capability, TaskSpec, WorkerAdapter, WorkerResult


class RoutingWorker(WorkerAdapter):
    """Dispatches tasks to different WorkerAdapters based on scope-prefix patterns."""

    def __init__(
        self,
        routes: list[tuple[str, WorkerAdapter]],  # (scope_prefix, worker) in priority order
        fallback: WorkerAdapter,
    ) -> None:
        self.routes = routes
        self.fallback = fallback

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"router:{self.fallback.name}"

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        """Select the first matching route by scope prefix, or use fallback.

        Records a routing_decision audit entry before delegating.
        Returns the inner worker's WorkerResult with result.worker set to
        'router:<inner.name>' to show the routing path.
        """
        chosen_worker: WorkerAdapter = self.fallback
        matched_prefix: str = ""

        for prefix, worker in self.routes:
            if prefix and task.scope.startswith(prefix):
                chosen_worker = worker
                matched_prefix = prefix
                break

        cap.record("routing_decision", {
            "scope": task.scope,
            "routed_to": chosen_worker.name,
            "matched_prefix": matched_prefix,
        })

        result = chosen_worker.run(task, cap)
        result.worker = f"router:{chosen_worker.name}"
        return result
