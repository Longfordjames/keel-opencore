"""Orchestrator — the end-to-end run loop and the single public entrypoint.

    report = Orchestrator(kernel, commander, scheduler).run("build X")

It decomposes the goal, runs the DAG through the scheduler (every step kernel-gated and
audited), then verifies the audit chain. The returned RunReport is the auditable record
of the whole run.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from keel.kernel.kernel import Kernel
from keel.scheduler.commander import Commander
from keel.scheduler.scheduler import Scheduler
from keel.workers.base import WorkerResult

ACTOR_RUNTIME = "R"


@dataclass
class RunReport:
    episode_id: str
    goal: str
    ok: bool
    results: dict[str, WorkerResult]
    audit_tail: str
    audit_verified: bool
    audit_records: int
    tasks_total: int = 0
    tasks_ok: int = 0
    tasks_denied: int = 0
    extra: dict = field(default_factory=dict)

    def summary(self) -> str:
        status = "OK" if self.ok else "FAIL"
        return (f"[{status}] run {self.episode_id} goal={self.goal!r} "
                f"tasks {self.tasks_ok}/{self.tasks_total} ok, {self.tasks_denied} denied; "
                f"audit {self.audit_records} records verified={self.audit_verified} "
                f"tail={self.audit_tail[:12]}")


class Orchestrator:
    def __init__(self, kernel: Kernel, commander: Commander, scheduler: Scheduler) -> None:
        self.kernel = kernel
        self.commander = commander
        self.scheduler = scheduler

    def close(self) -> None:
        """Release the kernel's advisory audit write lock (idempotent). Call this — or use the
        Orchestrator as a context manager — when a run FINISHES so a later in-process run can reuse
        the same --audit path; a separate process always releases on exit regardless."""
        self.kernel.close()

    def __enter__(self) -> "Orchestrator":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def run(self, goal: str, episode_id: str | None = None) -> RunReport:
        episode_id = episode_id or f"ep-{uuid.uuid4().hex[:12]}"
        self.kernel.record(episode_id, ACTOR_RUNTIME, "run_started", {"goal": goal})
        dag = self.commander.decompose(goal, episode_id)
        self.kernel.record(episode_id, ACTOR_RUNTIME, "plan_ready",
                           {"tasks": [t.task_id for t in dag.tasks]})
        results = self.scheduler.run_dag(dag, episode_id)
        tasks_total = len(dag.tasks)
        tasks_ok = sum(1 for r in results.values() if r.ok)
        tasks_denied = sum(1 for r in results.values() if r.denied)
        ok = tasks_ok == tasks_total and tasks_total > 0
        verified = self.kernel.verify()
        self.kernel.record(episode_id, ACTOR_RUNTIME, "run_finished",
                           {"ok": ok, "tasks_ok": tasks_ok, "tasks_total": tasks_total})
        return RunReport(
            episode_id=episode_id,
            goal=goal,
            ok=ok,
            results=results,
            audit_tail=self.kernel.audit_tail,
            audit_verified=verified,
            audit_records=len(self.kernel.audit),
            tasks_total=tasks_total,
            tasks_ok=tasks_ok,
            tasks_denied=tasks_denied,
        )


def build_default(audit_path=None, worker=None, max_workers: int = 3,
                  planner=None,
                  on_existing_audit: str = "error") -> Orchestrator:
    """Convenience wiring: kernel + stub worker (unless given) + single-task planner.

    `on_existing_audit` is forwarded to the Kernel: 'error' (default, fail-closed) refuses a reused
    non-empty audit path rather than silently forking the chain; 'continue' loads+verifies the
    existing chain and extends it (see Kernel / AuditChainExistsError)."""
    from keel.workers.local_stub import StubWorker

    kernel = Kernel(audit_path=audit_path, on_existing_audit=on_existing_audit)
    # The Kernel has already acquired the advisory audit write lock. If ANY later wiring raises, the
    # kernel would be orphaned holding that lock fd (the kill-enforcer reference cycle defers GC), so
    # release it before propagating — keeps build_default exception-safe for every caller.
    try:
        commander = Commander(planner=planner)
        w = worker or StubWorker()
        scheduler = Scheduler(kernel, w, max_workers=max_workers)
        return Orchestrator(kernel, commander, scheduler)
    except BaseException:
        kernel.close()
        raise
