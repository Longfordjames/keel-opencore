"""Tests for PriorityDAG — priority-ordered wave scheduling."""

import pytest

from keel.scheduler.priority_dag import PriorityDAG, PriorityTask
from keel.scheduler.dag import DAGError


def make_task(task_id: str, priority: int = 0, deps: list[str] | None = None) -> PriorityTask:
    return PriorityTask(
        task_id=task_id,
        episode_id="ep-test",
        instruction=f"do {task_id}",
        scope=f"/tmp/{task_id}",
        deps=deps or [],
        priority=priority,
    )


# 1. Flat (no-dep) set appears in a single wave sorted highest priority first.
def test_flat_single_wave_sorted_by_priority():
    tasks = [
        make_task("low", priority=1),
        make_task("high", priority=10),
        make_task("mid", priority=5),
    ]
    dag = PriorityDAG(tasks)
    result = dag.waves()
    assert len(result) == 1
    wave = result[0]
    assert [t.task_id for t in wave] == ["high", "mid", "low"]


# 2. Two-wave DAG (t2 depends on t1) preserves wave ordering while sorting within wave.
def test_two_wave_dag_preserves_wave_order():
    t1a = make_task("t1a", priority=2)
    t1b = make_task("t1b", priority=9)
    t2a = make_task("t2a", priority=1, deps=["t1a", "t1b"])
    t2b = make_task("t2b", priority=7, deps=["t1a", "t1b"])

    dag = PriorityDAG([t1a, t1b, t2a, t2b])
    waves = dag.waves()

    assert len(waves) == 2
    # Wave 0: t1b (9) before t1a (2)
    assert [t.task_id for t in waves[0]] == ["t1b", "t1a"]
    # Wave 1: t2b (7) before t2a (1)
    assert [t.task_id for t in waves[1]] == ["t2b", "t2a"]


# 3. Ties in priority preserve relative insertion order (stable sort).
def test_priority_ties_stable_sort():
    tasks = [
        make_task("first", priority=5),
        make_task("second", priority=5),
        make_task("third", priority=5),
    ]
    dag = PriorityDAG(tasks)
    waves = dag.waves()
    assert len(waves) == 1
    # All same priority — insertion order must be preserved
    assert [t.task_id for t in waves[0]] == ["first", "second", "third"]


# 4. A cycle still raises DAGError.
def test_cycle_raises_dag_error():
    ta = make_task("a", deps=["b"])
    tb = make_task("b", deps=["a"])
    dag = PriorityDAG([ta, tb])
    with pytest.raises(DAGError):
        dag.waves()


# 5. A DAG with a single task validates and produces one wave.
def test_single_task_single_wave():
    t = make_task("solo", priority=42)
    dag = PriorityDAG([t])
    waves = dag.waves()
    assert len(waves) == 1
    assert len(waves[0]) == 1
    assert waves[0][0].task_id == "solo"
    assert waves[0][0].priority == 42
