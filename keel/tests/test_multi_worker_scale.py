"""SCALE stress test: many parallel tasks, audit stays consistent under contention.

Core claim verified here: the kernel serializes audit appends, so the hash chain
verifies and the ok-count is invariant regardless of ``max_workers``. Concurrency
changes throughput, not correctness.
"""

import os

# The harness lives in an implicit namespace package (keel/scale/ with no __init__.py);
# make sure the directory exists so the import path is valid even on a fresh checkout.
os.makedirs(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scale"),
    exist_ok=True,
)

from keel.scale.multi_worker_scale import build_fanout_dag, run_scale
from keel.scheduler.dag import DAG


def test_fanout_dag_is_one_parallel_wave():
    dag = build_fanout_dag(50)
    dag.validate()
    waves = dag.waves()
    # all independent -> exactly one wave containing every task
    assert len(waves) == 1
    assert len(waves[0]) == 50
    # disjoint scopes -> no write hazard, so the whole wave runs in parallel
    assert DAG.scope_conflicts(waves[0]) == []


def test_scale_audit_consistent_under_contention():
    report = run_scale(n=200, max_workers=16)
    assert report.tasks == 200
    assert report.ok == 200
    assert report.denied == 0
    assert report.errors == 0
    # THE core claim: the hash chain stays consistent despite concurrent writers.
    assert report.audit_verified is True
    # each task emits multiple records (dispatch + token + worker actions + result).
    assert report.audit_records >= 200
    assert report.throughput > 0
    assert report.audit_tail  # non-empty tail hash


def test_concurrency_does_not_change_correctness():
    # ok count is invariant and the audit chain verifies for every worker count.
    ok_counts = []
    for mw in (1, 4, 16):
        report = run_scale(n=120, max_workers=mw)
        assert report.audit_verified is True, f"audit failed at max_workers={mw}"
        assert report.tasks == 120
        assert report.denied == 0
        assert report.errors == 0
        ok_counts.append(report.ok)
    # concurrency must not change the number of successful tasks
    assert ok_counts == [120, 120, 120]
    assert len(set(ok_counts)) == 1


def test_runs_are_consistent():
    # determinism of the *outcome* (not of timing/audit hashes): two runs agree on ok.
    a = run_scale(n=150, max_workers=8)
    b = run_scale(n=150, max_workers=8)
    assert a.ok == b.ok == 150
    assert a.tasks == b.tasks == 150
    assert a.audit_verified and b.audit_verified


def test_multiple_actions_per_task():
    # more privileged actions per task -> more audit records, still consistent.
    report = run_scale(n=100, max_workers=8, actions_per_task=3)
    assert report.ok == 100
    assert report.audit_verified is True
    # at least one record per action across all tasks, plus framing records.
    assert report.audit_records >= 100 * 3
