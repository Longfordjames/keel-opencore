"""Tests for OS-level scope enforcement: ScopedSandbox + IsolatedWorker."""

from __future__ import annotations

from pathlib import Path

import pytest

from keel.kernel import Kernel
from keel.kernel.types import ExecutionContext
from keel.governance import ProcessRegistryEnforcer
from keel.sandbox import IsolatedWorker, PathTraversalError, ScopedSandbox
from keel.workers.base import Capability, TaskSpec
from keel.workers.local_stub import StubWorker


def _capability(kernel: Kernel, scope: str, episode_id: str = "ep", quota: int = 10) -> Capability:
    """Mint a real kernel-issued capability, exactly as the scheduler does."""
    ctx = ExecutionContext(episode_id=episode_id, agent_id="t", scope=scope)
    token = kernel.authorize(ctx, quota=quota)
    assert token is not None
    return Capability(kernel, token, scope)


# --- ScopedSandbox: confinement ---------------------------------------------

def test_confinement_write_lands_inside(tmp_path: Path):
    with ScopedSandbox(tmp_path, scope="src/**") as sbx:
        assert sbx.path.exists() and sbx.path.is_dir()
        # the confined dir is under the base
        assert tmp_path.resolve() in sbx.path.parents
        out = sbx.path / "nested" / "out.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("hello", encoding="utf-8")
        assert out.read_text(encoding="utf-8") == "hello"
        assert sbx.contains(out)
        # assert_inside returns the resolved path for a confined target
        assert sbx.assert_inside(out) == out.resolve()


def test_relative_path_resolved_against_sandbox(tmp_path: Path):
    with ScopedSandbox(tmp_path, scope="a/**") as sbx:
        # a bare relative name is confined
        resolved = sbx.assert_inside("file.txt")
        assert resolved == (sbx.path.resolve() / "file.txt")


# --- ScopedSandbox: traversal rejection -------------------------------------

def test_path_traversal_rejected(tmp_path: Path):
    with ScopedSandbox(tmp_path, scope="src/**") as sbx:
        escape = sbx.path / ".." / "escape.txt"
        assert not sbx.contains(escape)
        with pytest.raises(PathTraversalError):
            sbx.assert_inside(escape)


def test_absolute_outside_path_rejected(tmp_path: Path):
    with ScopedSandbox(tmp_path, scope="src/**") as sbx:
        outside = tmp_path / "outside.txt"   # sibling of the sandbox, not inside it
        assert not sbx.contains(outside)
        with pytest.raises(PathTraversalError):
            sbx.assert_inside(outside)
        # the system root is definitely outside
        assert not sbx.contains("/etc/passwd")


def test_deep_traversal_rejected(tmp_path: Path):
    with ScopedSandbox(tmp_path, scope="src/**") as sbx:
        nasty = str(sbx.path) + "/a/b/../../../../../../etc/passwd"
        assert not sbx.contains(nasty)
        with pytest.raises(PathTraversalError):
            sbx.assert_inside(nasty)


# --- ScopedSandbox: cleanup --------------------------------------------------

def test_cleanup_removes_temp_dir(tmp_path: Path):
    sbx = ScopedSandbox(tmp_path, scope="src/**")
    path = sbx.open()
    (path / "f.txt").write_text("x", encoding="utf-8")
    assert path.exists()
    sbx.close()
    assert not path.exists()


def test_context_manager_cleans_up_on_exit(tmp_path: Path):
    with ScopedSandbox(tmp_path, scope="x/**") as sbx:
        path = sbx.path
        assert path.exists()
    assert not path.exists()


def test_path_before_open_raises(tmp_path: Path):
    sbx = ScopedSandbox(tmp_path, scope="x/**")
    with pytest.raises(RuntimeError):
        _ = sbx.path


# --- IsolatedWorker ----------------------------------------------------------

def test_isolated_worker_completes_and_artifact_is_inside(tmp_path: Path):
    kernel = Kernel()
    inner = StubWorker(actions_per_task=1, write_artifact=True)
    iw = IsolatedWorker(inner, base_dir=tmp_path)
    assert iw.name == "isolated:stub"

    # workdir intentionally unset on the task: the wrapper must force a confined one
    task = TaskSpec("t1", "ep", "write something", scope="src/**", workdir=None)
    cap = _capability(kernel, scope="src/**")
    result = iw.run(task, cap)

    assert result.ok
    assert result.worker == "isolated:stub"
    assert result.artifacts, "stub should have produced an artifact"
    # every artifact path is under the (now-removed) sandbox base
    for art in result.artifacts:
        assert tmp_path.resolve() in Path(art).resolve().parents
    assert kernel.verify()


def test_isolated_worker_writes_physically_confined(tmp_path: Path):
    kernel = Kernel()
    iw = IsolatedWorker(StubWorker(write_artifact=True), base_dir=tmp_path, keep=True)
    task = TaskSpec("t2", "ep", "confine me", scope="lane/**")
    cap = _capability(kernel, scope="lane/**")
    result = iw.run(task, cap)
    assert result.ok
    # with keep=True the sandbox survives; the artifact really exists inside it
    sbx = iw.last_sandbox
    assert sbx is not None
    for art in result.artifacts:
        assert sbx.contains(art)
        assert Path(art).exists()
    sbx.close()
    # cleanup after manual close
    for art in result.artifacts:
        assert not Path(art).exists()


def test_isolated_worker_cleans_up_sandbox(tmp_path: Path):
    kernel = Kernel()
    iw = IsolatedWorker(StubWorker(write_artifact=True), base_dir=tmp_path)
    task = TaskSpec("t3", "ep", "x", scope="s/**")
    cap = _capability(kernel, scope="s/**")
    result = iw.run(task, cap)
    assert result.ok
    # default keep=False -> the sandbox dir is gone after run()
    for art in result.artifacts:
        assert not Path(art).exists()


def test_isolated_worker_records_sandbox_audit(tmp_path: Path):
    kernel = Kernel()
    iw = IsolatedWorker(StubWorker(), base_dir=tmp_path)
    task = TaskSpec("t4", "ep", "x", scope="s/**")
    cap = _capability(kernel, scope="s/**")
    iw.run(task, cap)
    actions = {r.action for r in kernel.audit.records()}
    assert "sandbox_opened" in actions
    assert "sandbox_closed" in actions


def test_isolated_worker_accepts_proc_registry(tmp_path: Path):
    kernel = Kernel()
    reg = ProcessRegistryEnforcer()
    iw = IsolatedWorker(StubWorker(), base_dir=tmp_path, proc_registry=reg)
    task = TaskSpec("t5", "ep", "x", scope="s/**")
    cap = _capability(kernel, scope="s/**")
    result = iw.run(task, cap)
    assert result.ok
    actions = {r.action for r in kernel.audit.records()}
    assert "sandbox_proc_registry_attached" in actions


def test_isolated_worker_rejects_escaping_artifact(tmp_path: Path):
    """An inner worker that reports an out-of-sandbox artifact is a breach -> not ok."""
    from keel.workers.base import WorkerResult

    kernel = Kernel()

    class Escaper(StubWorker):
        name = "escaper"

        def run(self, task, cap):
            cap.record("task_started", {"task_id": task.task_id})
            cap.spend()
            return WorkerResult(
                task_id=task.task_id, ok=True,
                artifacts=[str(tmp_path / "outside.txt")], worker=self.name,
            )

    iw = IsolatedWorker(Escaper(), base_dir=tmp_path)
    task = TaskSpec("t6", "ep", "escape", scope="s/**")
    cap = _capability(kernel, scope="s/**")
    result = iw.run(task, cap)
    assert not result.ok
    assert result.error and "escaped sandbox" in result.error


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
