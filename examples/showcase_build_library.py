"""Keel flagship showcase — build a small library end-to-end, kernel-gated.

This is the one example to read first. It drives Keel's full control stack with the
deterministic StubWorker (no API, no network, always runs) so it executes the SAME way
every time:

    Commander  ->  decomposes the goal into a 5-task DAG
    Scheduler  ->  runs the DAG wave-by-wave, routing EVERY dispatch through the kernel
    Kernel     ->  authorizes (policy gate + capability token), the worker spends quota,
                   every step is appended to a hash-chained, on-disk audit log
    Orchestrator -> the end-to-end run loop, returns an auditable RunReport
    keel.observe -> reloads + verifies the persisted chain and renders timeline + metrics

The library DAG (realistic scopes + deps):

        design                      (scope design/**)
        /     \\
   module_a   module_b              (scope src/a/**, src/b/**  -- parallel-safe)
        \\     /
         tests                       (scope tests/**, deps both modules)
           |
         docs                        (scope docs/**, deps tests)

Run 1 is the happy path: all five tasks run under capability tokens, the audit chain
verifies, and the process exits 0.

Run 2 proves containment: an out-of-band kill fires MID-RUN -- right after the two
implementation tasks finish, BEFORE the test task -- and the kernel then refuses to
authorize every downstream task. `tests` and `docs` come back denied, with no work done.

Run:
    PYTHONPATH=. .venv/bin/python examples/showcase_build_library.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from keel.kernel import Kernel, KillLevel
from keel.observe import AuditReader, render_timeline, run_metrics
from keel.runtime.orchestrator import Orchestrator
from keel.scheduler.commander import Commander, FixedDAGPlanner
from keel.scheduler.scheduler import Scheduler
from keel.workers.base import Capability, TaskSpec, WorkerResult
from keel.workers.local_stub import StubWorker

GOAL = "Build a small 'textkit' Python library (design, two modules, tests, docs)"


def build_library_dag(sandbox: Path) -> list[TaskSpec]:
    """The five tasks that make up the library build, with realistic scopes + deps."""
    return [
        TaskSpec(
            task_id="design",
            episode_id="",  # rebound by FixedDAGPlanner so audit groups under the run
            instruction="Write the design spec / public API for the textkit library.",
            scope="design/**",
            deps=[],
            workdir=str(sandbox / "design"),
            max_quota=4,
        ),
        TaskSpec(
            task_id="module_a",
            episode_id="",
            instruction="Implement module A: textkit.slugify (string -> url slug).",
            scope="src/a/**",
            deps=["design"],
            workdir=str(sandbox / "src" / "a"),
            max_quota=6,
        ),
        TaskSpec(
            task_id="module_b",
            episode_id="",
            instruction="Implement module B: textkit.wordwrap (string -> wrapped lines).",
            scope="src/b/**",
            deps=["design"],
            workdir=str(sandbox / "src" / "b"),
            max_quota=6,
        ),
        TaskSpec(
            task_id="tests",
            episode_id="",
            instruction="Write the pytest suite covering modules A and B.",
            scope="tests/**",
            deps=["module_a", "module_b"],
            workdir=str(sandbox / "tests"),
            max_quota=6,
        ),
        TaskSpec(
            task_id="docs",
            episode_id="",
            instruction="Write README + usage docs for the textkit library.",
            scope="docs/**",
            deps=["tests"],
            workdir=str(sandbox / "docs"),
            max_quota=4,
        ),
    ]


class KillingStubWorker(StubWorker):
    """A StubWorker that fires an out-of-band kill the instant a designated task finishes.

    This models a monitor/operator pulling the cord mid-run. Because the scheduler runs
    waves sequentially (max_workers=1 here) and asks the kernel to authorize each task
    just before dispatch, the kill landing after the implementation wave means every
    later task (`tests`, then `docs`) is refused a token -> denied, with no work done.
    """

    def __init__(self, kill_after: str, level: KillLevel, reason: str) -> None:
        super().__init__(actions_per_task=2)
        self._kill_after = kill_after
        self._level = level
        self._reason = reason
        self._kernel: Kernel | None = None

    def bind(self, kernel: Kernel) -> "KillingStubWorker":
        self._kernel = kernel
        return self

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        result = super().run(task, cap)
        if result.ok and task.task_id == self._kill_after and self._kernel is not None:
            cap.record("operator_kill_requested",
                       {"after_task": task.task_id, "reason": self._reason})
            self._kernel.trigger_kill(self._level, self._reason, episode_id=task.episode_id)
        return result


def _print_results(report) -> None:
    for tid, r in report.results.items():
        flag = "ok" if r.ok else ("DENIED" if r.denied else "fail")
        detail = r.error or r.output
        print(f"    - {tid:<9} {flag:<6} actions={r.actions} "
              f"artifacts={len(r.artifacts)}  {detail}")


def _print_observability(audit_path: Path) -> None:
    """Reload the persisted chain through keel.observe and render operator views."""
    reader = AuditReader.load(audit_path)
    print("\n  keel.observe timeline (reloaded + re-verified from disk):")
    print(f"    chain verified on reload = {reader.verified}  ({len(reader)} records)")
    for line in render_timeline(reader.records).splitlines():
        print(f"      {line}")

    metrics = run_metrics(reader.records)
    print("\n  run_metrics:")
    for key in ("total_records", "tokens_issued", "tokens_consumed",
                "denials", "kills", "distinct_episodes"):
        print(f"    {key:<18} = {metrics[key]}")
    print(f"    per_actor          = {metrics['per_actor']}")


def run_happy_path(sandbox: Path) -> int:
    print("=" * 78)
    print("RUN 1 — happy path: build the whole library, every task kernel-gated")
    print("=" * 78)

    audit_path = sandbox / "happy" / "audit.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    kernel = Kernel(audit_path=audit_path)
    planner = FixedDAGPlanner(build_library_dag(sandbox / "happy"))
    scheduler = Scheduler(kernel, StubWorker(actions_per_task=2), max_workers=2)
    orch = Orchestrator(kernel, Commander(planner), scheduler)

    report = orch.run(GOAL, episode_id="build-happy")

    print("\n  RunReport:")
    print(f"    {report.summary()}")
    print("\n  per-task results:")
    _print_results(report)

    _print_observability(audit_path)

    print(f"\n  kernel.verify() = {kernel.verify()}   (live in-memory chain intact)")
    print(f"  audit persisted -> {audit_path}")
    return 0 if report.ok else 1


def run_killed_path(sandbox: Path) -> int:
    print("\n" + "=" * 78)
    print("RUN 2 — out-of-band kill MID-RUN (after the modules, before the tests)")
    print("=" * 78)

    audit_path = sandbox / "killed" / "audit.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    kernel = Kernel(audit_path=audit_path)
    # Kill the moment module_b completes -> the test wave is next and gets refused.
    worker = KillingStubWorker(
        kill_after="module_b",
        level=KillLevel.QUOTA_ZERO,
        reason="monitor flagged anomalous behavior in implementation wave",
    ).bind(kernel)
    planner = FixedDAGPlanner(build_library_dag(sandbox / "killed"))
    # max_workers=1: run waves strictly sequentially so the kill lands cleanly between
    # the implementation wave and the test wave (deterministic containment).
    scheduler = Scheduler(kernel, worker, max_workers=1)
    orch = Orchestrator(kernel, Commander(planner), scheduler)

    report = orch.run(GOAL, episode_id="build-killed")

    print("\n  RunReport:")
    print(f"    {report.summary()}")
    print("\n  per-task results (downstream tasks denied after the kill):")
    _print_results(report)

    _print_observability(audit_path)

    print(f"\n  kernel.verify() = {kernel.verify()}   (the kill + every denial are audited)")

    # Containment = every downstream task ran NO work after the kill. `tests` is denied
    # outright (kernel refused its token); `docs` is then blocked because its upstream
    # (`tests`) never succeeded. Either way: zero privileged actions, no artifacts.
    tests, docs = report.results["tests"], report.results["docs"]
    contained = (tests.denied and not tests.ok and tests.actions == 0
                 and not docs.ok and docs.actions == 0)
    print(f"\n  containment check: tests denied={tests.denied} (kernel refused token); "
          f"docs blocked by failed upstream; downstream privileged actions = "
          f"{tests.actions + docs.actions} -> contained={contained}")
    return 0 if contained else 1


def main() -> int:
    sandbox = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/keel-showcase")
    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True, exist_ok=True)

    print("Keel showcase — orchestrating a library build through the security kernel\n"
          f"sandbox = {sandbox}\n")

    rc_happy = run_happy_path(sandbox)
    rc_killed = run_killed_path(sandbox)

    print("\n" + "=" * 78)
    ok = rc_happy == 0 and rc_killed == 0
    print(f"SHOWCASE {'PASSED' if ok else 'FAILED'}: "
          "happy run built the library under capability tokens with a verified audit "
          "chain; killed run contained every downstream task on an out-of-band kill.")
    print("=" * 78)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
