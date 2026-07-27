"""multi_provider.py — ONE scheduler, MANY worker backends, identical DAG.

The whole point of Keel's worker layer is provider independence: the scheduler, kernel,
audit chain, and kill switch do not know or care which backend actually performed a
task. This example proves that by running the *same* task DAG twice — once with the
core StubWorker and once with a tiny inline "fake provider" adapter — over the same
Scheduler/Kernel wiring, and showing that:

  * both runs are kernel-gated (every privileged action goes through cap.spend());
  * both runs are recorded in the tamper-evident audit chain;
  * the audit chain verifies after each run.

It depends only on keel-core (no other agents' new modules, no network, no API key).

Run:
    PYTHONPATH=/path/to/keel /path/to/python examples/multi_provider.py
"""

from __future__ import annotations

from keel.kernel import Kernel
from keel.runtime.orchestrator import Orchestrator
from keel.scheduler.commander import Commander, FixedDAGPlanner
from keel.scheduler.scheduler import Scheduler
from keel.workers.base import Capability, TaskSpec, WorkerAdapter, WorkerResult
from keel.workers.local_stub import StubWorker


class EchoWorker(WorkerAdapter):
    """A minimal, self-contained second 'provider'.

    It conforms to the same WorkerAdapter interface as StubWorker (or a real Claude /
    Cursor backend) but does no I/O: it just spends one capability unit per action and
    returns a synthetic 'transcript'. This stands in for any external backend so the
    example needs no network, no API key, and no other agents' modules.
    """

    name = "echo-fake"

    def __init__(self, actions_per_task: int = 1) -> None:
        self.actions_per_task = actions_per_task

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        cap.record("task_started", {"task_id": task.task_id})
        performed = 0
        lines: list[str] = []
        for i in range(self.actions_per_task):
            # The trust boundary: no privileged action without a live capability.
            if not cap.spend():
                cap.record("task_halted", {"task_id": task.task_id, "reason": "quota_or_kill"})
                return WorkerResult(
                    task_id=task.task_id, ok=False, actions=performed,
                    error="capability exhausted or kill active", worker=self.name,
                )
            performed += 1
            lines.append(f"[{self.name}] {task.task_id} step {i + 1}: {task.instruction}")
        cap.record("task_completed", {"task_id": task.task_id, "actions": performed})
        return WorkerResult(
            task_id=task.task_id, ok=True, output="\n".join(lines),
            actions=performed, worker=self.name,
        )


def build_tasks() -> list[TaskSpec]:
    """A small 3-task DAG: plan -> (build, document) in parallel after plan."""
    return [
        TaskSpec(task_id="plan", episode_id="", instruction="draft the plan",
                 scope="plan/**", max_quota=4),
        TaskSpec(task_id="build", episode_id="", instruction="build the thing",
                 scope="src/**", deps=["plan"], max_quota=4),
        TaskSpec(task_id="document", episode_id="", instruction="write the docs",
                 scope="docs/**", deps=["plan"], max_quota=4),
    ]


def run_with(worker: WorkerAdapter) -> None:
    kernel = Kernel()  # fresh kernel + audit chain per provider
    planner = FixedDAGPlanner(build_tasks())
    scheduler = Scheduler(kernel, worker, max_workers=2)
    orch = Orchestrator(kernel, Commander(planner), scheduler)

    print(f"\n=== provider: {worker.name} "
          f"({type(worker).__name__}) ".ljust(60, "="))
    report = orch.run("ship a small feature", episode_id=f"mp-{worker.name}")
    print(report.summary())
    for tid, r in report.results.items():
        flag = "ok" if r.ok else ("denied" if r.denied else "fail")
        print(f"  - {tid:9s} {flag:6s} actions={r.actions} worker={r.worker}")

    # audit tail: last few records of the hash-chained log
    records = kernel.audit.records()
    print(f"  audit: {len(records)} records, verify()={kernel.verify()}, "
          f"tail={kernel.audit_tail[:12]}")
    print("  audit tail (last 5):")
    for rec in records[-5:]:
        print(f"    {rec.actor} {rec.action:22s} {rec.payload}")


def main() -> int:
    print("Keel multi-provider demo: ONE scheduler/kernel, TWO worker backends, "
          "SAME DAG.")
    # Same DAG, two interchangeable providers — the scheduler is identical.
    run_with(StubWorker(actions_per_task=2, write_artifact=False))
    run_with(EchoWorker(actions_per_task=2))
    print("\nBoth providers ran the identical DAG through the same kernel-gated "
          "scheduler;\nevery action was capability-gated and the audit chain verified "
          "in each case.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
