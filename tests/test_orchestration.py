"""End-to-end orchestration tests using the deterministic StubWorker (no API)."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import pytest

from keel.kernel import Kernel, KillLevel
from keel.runtime.orchestrator import Orchestrator, build_default
from keel.scheduler.commander import Commander, FixedDAGPlanner
from keel.scheduler.dag import DAG, DAGError
from keel.scheduler.scheduler import Scheduler
from keel.workers.base import TaskSpec, WorkerAdapter, WorkerResult
from keel.workers.local_stub import StubWorker


def test_single_task_run_green(tmp_path: Path):
    orch = build_default(audit_path=tmp_path / "audit.jsonl")
    report = orch.run("do a thing")
    assert report.ok
    assert report.tasks_ok == 1 and report.tasks_total == 1
    assert report.audit_verified
    assert report.audit_records > 0


def test_multi_task_dag_with_deps(tmp_path: Path):
    tasks = [
        TaskSpec("a", "", "design", scope="design/**"),
        TaskSpec("b", "", "impl", scope="src/**", deps=["a"]),
        TaskSpec("c", "", "test", scope="tests/**", deps=["b"]),
    ]
    kernel = Kernel(audit_path=tmp_path / "a.jsonl")
    sched = Scheduler(kernel, StubWorker(), max_workers=3)
    orch = Orchestrator(kernel, Commander(FixedDAGPlanner(tasks)), sched)
    report = orch.run("ship feature")
    assert report.ok and report.tasks_ok == 3
    # dependency order is respected in the audit log
    actions = [(r.action, r.payload.get("task_id")) for r in kernel.audit.records()
               if r.action == "task_dispatched"]
    order = [tid for _, tid in actions]
    assert order.index("a") < order.index("b") < order.index("c")


def test_parallel_wave_runs_concurrently(tmp_path: Path):
    # three independent tasks => one wave, run in parallel; all succeed; audit verifies
    tasks = [TaskSpec(f"t{i}", "", f"job {i}", scope=f"lane{i}/**") for i in range(3)]
    kernel = Kernel()
    sched = Scheduler(kernel, StubWorker(), max_workers=3)
    orch = Orchestrator(kernel, Commander(FixedDAGPlanner(tasks)), sched)
    report = orch.run("parallel")
    assert report.ok and report.tasks_ok == 3
    assert kernel.verify()  # concurrent audit writes stayed consistent


def test_kill_switch_denies_all_tasks():
    kernel = Kernel()
    kernel.trigger_kill(KillLevel.FREEZE, "operator")
    sched = Scheduler(kernel, StubWorker())
    orch = Orchestrator(kernel, Commander(), sched)
    report = orch.run("should be blocked")
    assert not report.ok
    assert report.tasks_denied == 1


def test_quota_exhaustion_halts_worker():
    # worker tries 5 actions but task max_quota is 2 => worker halts, task not ok
    tasks = [TaskSpec("t", "", "greedy", scope="x/**", max_quota=2)]
    kernel = Kernel()
    sched = Scheduler(kernel, StubWorker(actions_per_task=5, write_artifact=False))
    orch = Orchestrator(kernel, Commander(FixedDAGPlanner(tasks)), sched)
    report = orch.run("greedy")
    assert not report.ok
    assert report.results["t"].actions == 2  # spent exactly the quota, then halted


def test_dag_cycle_rejected():
    tasks = [TaskSpec("a", "", "", scope="a", deps=["b"]),
             TaskSpec("b", "", "", scope="b", deps=["a"])]
    with pytest.raises(DAGError):
        DAG(tasks).validate()


def test_scope_conflict_detection():
    tasks = [TaskSpec("a", "", "", scope="src/**"),
             TaskSpec("b", "", "", scope="src/sub/**")]
    conflicts = DAG.scope_conflicts(tasks)
    assert ("a", "b") in conflicts


@pytest.mark.parametrize("scope_a,scope_b", [
    ("src/data", "src/./data"),
    ("src/data", "src/foo/../data"),
    ("src/data", "src//data"),
    ("src/data/**", "src/./data/**"),
])
def test_equivalent_path_scopes_are_conflicts(scope_a, scope_b):
    """Conflict detection must use the same path canonicalization as policy/_scope_within.

    Raw string prefix overlap treats `src/data` and `src/./data` as disjoint, so a
    parallel wave would let two workers write the same path — the invariant
    `DAG.scope_conflicts` / `run_dag` claim to enforce.
    """
    tasks = [TaskSpec("a", "", "", scope=scope_a),
             TaskSpec("b", "", "", scope=scope_b)]
    assert ("a", "b") in DAG.scope_conflicts(tasks)


class _MalformedWorker(WorkerAdapter):
    """A pluggable worker that violates the `run() -> WorkerResult` contract."""

    def __init__(self, bad):
        self._bad = bad
        self.name = "malformed"

    def run(self, task, cap):
        return self._bad


class _MixedWorker(WorkerAdapter):
    """Returns a malformed value for `bad_task_id` but a genuine WorkerResult for every other task —
    so a wave contains BOTH a contract-violating task and healthy peers."""

    def __init__(self, bad_task_id):
        self._bad = bad_task_id
        self.name = "mixed"

    def run(self, task, cap):
        if task.task_id == self._bad:
            return None                                  # malformed
        return WorkerResult(task_id=task.task_id, ok=True, output="real-work", worker=self.name)


@pytest.mark.parametrize("bad", [None, {"ok": True}, "done", 42])
def test_malformed_worker_return_fails_closed_not_crash(bad):
    """A custom worker that returns a non-WorkerResult must FAIL CLOSED (ok=False), not raise
    AttributeError out of the scheduler. This exercises the SINGLE-TASK sequential path
    (max_workers=1, one eligible task); the parallel-wave collection-loss it would otherwise cause
    is pinned separately by `test_malformed_return_does_not_lose_healthy_co_scheduled_tasks` below.
    Regression pin for the scheduler.py `result.ok` / `result.actions` access that sat OUTSIDE the
    worker-run try (deep-pass #12 follow-on #A)."""
    kernel = Kernel()
    sched = Scheduler(kernel, _MalformedWorker(bad), max_workers=1)
    # must not raise
    results = sched.run_dag(DAG([TaskSpec("t0", "", "job", scope="lane/**")]), episode_id="ep")
    r = results["t0"]
    assert r.ok is False
    assert r.denied is False           # a contract violation is NOT a kernel denial
    assert "expected WorkerResult" in (r.error or "")
    assert type(bad).__name__ in (r.error or "")
    # the violation is audited (tamper-evident) and the chain still verifies
    actions = [rec.action for rec in kernel.audit.records()]
    assert "malformed_worker_result" in actions
    assert kernel.verify()


def test_malformed_return_does_not_lose_healthy_co_scheduled_tasks():
    """A malformed return for ONE task in a parallel wave must not cost the co-scheduled HEALTHY
    tasks their real results. Mixed wave: t0 returns None (malformed), t1/t2 return genuine
    ok=True results. Before the fix the AttributeError re-raised through `fut.result()` and lost
    the WHOLE wave's collection — including the two good results."""
    kernel = Kernel()
    sched = Scheduler(kernel, _MixedWorker(bad_task_id="t0"), max_workers=3)
    tasks = [TaskSpec(f"t{i}", "", "job", scope=f"lane{i}/**") for i in range(3)]
    results = sched.run_dag(DAG(tasks), episode_id="ep")
    assert set(results) == {"t0", "t1", "t2"}                     # no task lost to a crash
    # the one bad task fails closed ...
    assert results["t0"].ok is False and "expected WorkerResult" in (results["t0"].error or "")
    # ... while the healthy peers keep their genuine results (the real payoff of the fix)
    for tid in ("t1", "t2"):
        assert results[tid].ok is True
        assert results[tid].output == "real-work"
    assert kernel.verify()


def test_audit_chain_persisted_and_verifiable(tmp_path: Path):
    p = tmp_path / "audit.jsonl"
    orch = build_default(audit_path=p)
    orch.run("persist me")
    from keel.kernel.audit import AuditChain
    reloaded = AuditChain(p)
    assert reloaded.load_and_verify()
    assert len(reloaded) > 0


class _ForgedTaskIdWorker(WorkerAdapter):
    """Always returns a WorkerResult with a fixed wrong task_id, regardless of the task given.

    Simulates a buggy or malicious third-party WorkerAdapter (stale constant, copy-paste bug, or
    a forged value) that echoes back the WRONG task_id in an otherwise well-formed WorkerResult."""

    def __init__(self, forged_id: str = "task-A"):
        self._forged_id = forged_id
        self.name = "forged-task-id"

    def run(self, task, cap):
        return WorkerResult(
            task_id=self._forged_id,
            ok=True,
            output=f"real output of {task.task_id}",
            worker=self.name,
        )


def test_forged_task_id_does_not_corrupt_results_dict():
    """A WorkerAdapter that lies about task_id must not overwrite/lose co-scheduled results.
    Before the fix, both tasks' WorkerResult carried task_id='task-A' (the adapter's constant echo),
    so results ended up keyed only by 'task-A' (last writer wins) and 'task-B' was dropped entirely.
    _run_one() now overrides the worker's task_id with the dispatch-time task.task_id whenever they
    disagree, so run_dag()'s `results[r.task_id] = r` keys correctly for every task."""
    kernel = Kernel()
    sched = Scheduler(kernel, _ForgedTaskIdWorker(forged_id="task-A"), max_workers=3)
    tasks = [
        TaskSpec("task-A", "", "job a", scope="laneA/**"),
        TaskSpec("task-B", "", "job b", scope="laneB/**"),
    ]
    results = sched.run_dag(DAG(tasks), episode_id="ep")
    assert set(results) == {"task-A", "task-B"}
    assert results["task-A"].output == "real output of task-A"
    assert results["task-B"].output == "real output of task-B"
    assert results["task-A"].task_id == "task-A"
    assert results["task-B"].task_id == "task-B"
    assert kernel.verify()


def test_well_behaved_worker_task_id_path_unchanged():
    """Negative control: StubWorker correctly echoes back the task_id it was given, so the new
    `if result.task_id != task.task_id` branch never triggers and the happy path is untouched."""
    kernel = Kernel()
    sched = Scheduler(kernel, StubWorker(), max_workers=3)
    tasks = [
        TaskSpec("task-A", "", "job a", scope="laneA/**"),
        TaskSpec("task-B", "", "job b", scope="laneB/**"),
    ]
    results = sched.run_dag(DAG(tasks), episode_id="ep")
    assert set(results) == {"task-A", "task-B"}
    assert results["task-A"].ok is True and results["task-A"].task_id == "task-A"
    assert results["task-B"].ok is True and results["task-B"].task_id == "task-B"
    forged = [r for r in kernel.audit.records() if r.action == "forged_task_id"]
    assert forged == []
    assert kernel.verify()


def test_forged_task_id_is_audited():
    """Mismatch between the dispatched task.task_id and the worker's echoed WorkerResult.task_id
    is recorded as a `forged_task_id` audit event carrying BOTH the true task_id and the worker's
    wrong echo, and the audit chain still verifies (tamper-evident)."""
    kernel = Kernel()
    sched = Scheduler(kernel, _ForgedTaskIdWorker(forged_id="task-A"), max_workers=3)
    tasks = [
        TaskSpec("task-A", "", "job a", scope="laneA/**"),
        TaskSpec("task-B", "", "job b", scope="laneB/**"),
    ]
    results = sched.run_dag(DAG(tasks), episode_id="ep")
    assert set(results) == {"task-A", "task-B"}
    forged = [r for r in kernel.audit.records() if r.action == "forged_task_id"]
    assert len(forged) == 1
    assert forged[0].payload["task_id"] == "task-B"
    assert forged[0].payload["worker_returned_task_id"] == "task-A"
    assert kernel.verify()


class _ConcurrencyProbeWorker(WorkerAdapter):
    """Probe worker that records peak concurrent run() occupancy."""

    def __init__(self):
        self.name = "probe"
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def run(self, task, cap):
        with self.lock:
            self.active += 1
            if self.active > self.max_active:
                self.max_active = self.active
        time.sleep(0.05)
        with self.lock:
            self.active -= 1
        cap.spend()
        return WorkerResult(task_id=task.task_id, ok=True, worker=self.name)


def test_conflicting_scope_wave_runs_sequentially_never_concurrent():
    kernel = Kernel()
    probe = _ConcurrencyProbeWorker()
    sched = Scheduler(kernel, probe, max_workers=3)
    tasks = [
        TaskSpec("a", "", "", scope="src/**"),
        TaskSpec("b", "", "", scope="src/sub/**"),
    ]
    results = sched.run_dag(DAG(tasks), episode_id="ep")
    assert results["a"].ok is True
    assert results["b"].ok is True
    assert probe.max_active == 1
    conflict_recs = [r for r in kernel.audit.records() if r.action == "wave_scope_conflict"]
    assert len(conflict_recs) == 1
    pairs = {tuple(sorted(p)) for p in conflict_recs[0].payload["conflicts"]}
    assert ("a", "b") in pairs
    assert kernel.verify()


def test_equivalent_path_scope_wave_runs_sequentially_never_concurrent():
    """`src/data` and `src/./data` are the same path; the wave must not go parallel."""
    kernel = Kernel()
    probe = _ConcurrencyProbeWorker()
    sched = Scheduler(kernel, probe, max_workers=3)
    tasks = [
        TaskSpec("a", "", "", scope="src/data"),
        TaskSpec("b", "", "", scope="src/./data"),
    ]
    results = sched.run_dag(DAG(tasks), episode_id="ep")
    assert results["a"].ok is True
    assert results["b"].ok is True
    assert probe.max_active == 1
    conflict_recs = [r for r in kernel.audit.records() if r.action == "wave_scope_conflict"]
    assert len(conflict_recs) == 1
    pairs = {tuple(sorted(p)) for p in conflict_recs[0].payload["conflicts"]}
    assert ("a", "b") in pairs
    assert kernel.verify()


def test_non_conflicting_scope_wave_still_runs_concurrently():
    kernel = Kernel()
    probe = _ConcurrencyProbeWorker()
    sched = Scheduler(kernel, probe, max_workers=3)
    tasks = [
        TaskSpec("a", "", "", scope="laneA/**"),
        TaskSpec("b", "", "", scope="laneB/**"),
    ]
    results = sched.run_dag(DAG(tasks), episode_id="ep")
    assert results["a"].ok is True
    assert results["b"].ok is True
    assert probe.max_active == 2
    conflict_recs = [r for r in kernel.audit.records() if r.action == "wave_scope_conflict"]
    assert len(conflict_recs) == 0


def test_scope_conflict_check_does_not_change_single_task_wave_path():
    kernel = Kernel()
    probe = _ConcurrencyProbeWorker()
    sched = Scheduler(kernel, probe, max_workers=3)
    tasks = [TaskSpec("solo", "", "", scope="src/**")]
    results = sched.run_dag(DAG(tasks), episode_id="ep")
    assert results["solo"].ok is True
    conflict_recs = [r for r in kernel.audit.records() if r.action == "wave_scope_conflict"]
    assert len(conflict_recs) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
