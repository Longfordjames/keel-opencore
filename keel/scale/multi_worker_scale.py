"""Distributed multi-worker SCALE stress harness.

Drives MANY independent tasks concurrently through the REAL Scheduler + Kernel and
verifies the kernel's hash-chained audit log stays consistent under contention.

The core claim this harness exercises: although N worker threads run in parallel and
each emits several privileged-action records, the kernel serializes audit appends
(``Kernel._audit_lock``), so the Merkle/hash chain still verifies and the result is
independent of ``max_workers``. Concurrency changes throughput, not correctness.

Pure stdlib (threading via the scheduler's pool, ``time.perf_counter`` for timing).
It composes the existing kernel / scheduler / worker modules without editing them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from keel.kernel.kernel import Kernel, KernelConfig
from keel.scheduler.dag import DAG
from keel.scheduler.scheduler import Scheduler
from keel.workers.base import TaskSpec
from keel.workers.local_stub import StubWorker


def build_fanout_dag(n: int, *, episode_id: str = "scale", max_quota: int = 1,
                     prefix: str = "t") -> DAG:
    """Build a fan-out DAG of ``n`` independent tasks with DISJOINT scopes.

    No deps + per-task disjoint scopes (``job/<prefix>/<i>``) means
    ``DAG.scope_conflicts`` is empty and all tasks land in ONE parallel wave, so the
    scheduler's thread pool runs them concurrently — maximum contention on the kernel.
    """
    tasks = [
        TaskSpec(
            task_id=f"{prefix}{i}",
            episode_id=episode_id,
            instruction=f"scale task {i}",
            scope=f"job/{prefix}/{i}",
            deps=[],
            max_quota=max_quota,
        )
        for i in range(n)
    ]
    return DAG(tasks)


@dataclass
class ScaleReport:
    tasks: int
    ok: int
    denied: int
    errors: int
    wall_seconds: float
    throughput: float          # ok / wall_seconds
    audit_records: int
    audit_verified: bool
    audit_tail: str


def run_scale(n: int = 200, *, max_workers: int = 16, actions_per_task: int = 1,
              kernel: Kernel | None = None, worker=None) -> ScaleReport:
    """Run ``n`` independent tasks through one real Kernel + Scheduler concurrently.

    Quota and rate limits are configured high enough that nothing is denied for
    bookkeeping reasons, isolating the audit-consistency claim from spurious denials.
    """
    if kernel is None:
        # token_quota high enough for every task; rate limit effectively unbounded so
        # parallel authorize() calls never trip the per-minute throttle.
        config = KernelConfig(token_quota=10 * n, rate_limit_per_minute=10 ** 9)
        kernel = Kernel(config=config)
    if worker is None:
        worker = StubWorker(actions_per_task=actions_per_task, write_artifact=False)

    # each task must be able to spend one unit per privileged action it performs.
    dag = build_fanout_dag(n, max_quota=max(1, actions_per_task))
    scheduler = Scheduler(kernel, worker, max_workers=max_workers)

    start = time.perf_counter()
    results = scheduler.run_dag(dag, "scale")
    wall = time.perf_counter() - start

    ok = sum(1 for r in results.values() if r.ok)
    denied = sum(1 for r in results.values() if r.denied)
    errors = sum(1 for r in results.values() if not r.ok and not r.denied)

    throughput = ok / wall if wall > 0 else 0.0

    return ScaleReport(
        tasks=len(dag.tasks),
        ok=ok,
        denied=denied,
        errors=errors,
        wall_seconds=wall,
        throughput=throughput,
        audit_records=len(kernel.audit.records()),
        audit_verified=kernel.verify(),
        audit_tail=kernel.audit_tail,
    )
