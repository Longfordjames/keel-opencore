"""Budget-aware scheduler — denies task dispatch when the ledger cannot afford the per-task cost."""

from __future__ import annotations

from keel.governance.budget import BudgetLedger
from keel.kernel.kernel import Kernel
from keel.scheduler.scheduler import ACTOR_SCHEDULER, Scheduler
from keel.workers.base import TaskSpec, WorkerAdapter, WorkerResult


class BudgetScheduler(Scheduler):
    def __init__(
        self,
        kernel: Kernel,
        worker: WorkerAdapter,
        ledger: BudgetLedger,
        cost_per_task: float,
        max_workers: int = 3,
    ) -> None:
        super().__init__(kernel, worker, max_workers)
        self.ledger = ledger
        self.cost_per_task = cost_per_task

    def _run_one(self, task: TaskSpec, episode_id: str) -> WorkerResult:
        if not self.ledger.can_afford(self.cost_per_task):
            self.kernel.record(
                episode_id,
                ACTOR_SCHEDULER,
                "task_budget_denied",
                {"task_id": task.task_id, "cost": self.cost_per_task},
            )
            return WorkerResult(
                task_id=task.task_id,
                ok=False,
                denied=True,
                error="budget exhausted",
                worker=self.worker.name,
            )
        if not self.ledger.charge(
            self.cost_per_task, channel="scheduler", episode_id=episode_id
        ):
            self.kernel.record(
                episode_id,
                ACTOR_SCHEDULER,
                "task_budget_denied",
                {"task_id": task.task_id, "cost": self.cost_per_task},
            )
            return WorkerResult(
                task_id=task.task_id,
                ok=False,
                denied=True,
                error="budget exhausted",
                worker=self.worker.name,
            )
        result = super()._run_one(task, episode_id)
        if result.denied:
            # The kernel refused to authorize this task (WorkerResult.denied docstring: zero
            # privileged actions occurred), so the charge() above must be reversed -- otherwise a
            # denied-by-policy task (e.g. a denylisted scope) still drains the ledger, letting an
            # attacker who never gets past kernel.authorize() exhaust the budget and deny
            # legitimate subsequent tasks.
            self.kernel.record(
                episode_id,
                ACTOR_SCHEDULER,
                "task_budget_refunded",
                {"task_id": task.task_id, "cost": self.cost_per_task},
            )
            self.ledger.refund(
                self.cost_per_task, channel="scheduler", episode_id=episode_id
            )
        return result
