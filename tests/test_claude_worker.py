"""Tests for keel.workers.claude_subagent.ClaudeSubagentWorker.

These run fully OFFLINE: the real `claude` CLI is never invoked. We monkeypatch
`subprocess.run` (in the worker's own module namespace) to return a fake
`CompletedProcess`, and we drive the worker with a REAL Kernel + Capability built exactly
the way the scheduler builds them (Capability(kernel, token, scope), token from
kernel.authorize(ctx)).

What is asserted:
  (a) cap.spend() is gated: when the kernel is killed (or quota is 0) the worker returns
      ok=False and NEVER calls subprocess.run;
  (b) on success the worker writes an artifact into workdir honouring
      metadata['artifact_suffix'];
  (c) the audit chain records 'claude_dispatch' and 'claude_returned';
  (d) a nonzero returncode yields ok=False.

One extra test does a REAL one-word generation against the actual CLI; it is skipped by
default (skipif: no claude binary) so CI stays green and offline.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from keel.kernel import Kernel, KillLevel
from keel.kernel.types import ExecutionContext
from keel.workers.base import Capability, TaskSpec
from keel.workers.claude_subagent import ClaudeSubagentWorker
from keel.workers import claude_subagent as claude_mod


# --- helpers ---------------------------------------------------------------

def _cap(kernel: Kernel, scope: str, *, episode_id: str = "ep-test", quota: int = 10):
    """Build a real Capability the same way Scheduler._run_one does."""
    ctx = ExecutionContext(
        episode_id=episode_id,
        agent_id="t1",
        scope=scope,
        risk_snapshot=kernel.risk_state,
    )
    token = kernel.authorize(ctx, quota=quota)
    if token is None:
        return None
    return Capability(kernel, token, scope)


def _fake_run_factory(calls: list, stdout="def f(): pass", returncode=0, stderr=""):
    """Return a fake subprocess.run that records calls instead of executing."""
    def _fake_run(cmd, *args, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)
    return _fake_run


def _audit_actions(kernel: Kernel) -> list[str]:
    return [r.action for r in kernel.audit.records()]


# --- (a) capability gating: killed / zero-quota -> no subprocess -----------

def test_killed_kernel_gates_before_subprocess(monkeypatch):
    kernel = Kernel()
    scope = "src/**"
    cap = _cap(kernel, scope)
    assert cap is not None

    # Kill AFTER the token is issued: QUOTA_ZERO revokes all outstanding tokens, so the
    # worker's cap.spend() must return False and the worker must not shell out.
    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator")

    calls: list = []
    monkeypatch.setattr(claude_mod.subprocess, "run", _fake_run_factory(calls))

    worker = ClaudeSubagentWorker(claude_bin="claude")
    task = TaskSpec("t1", "ep-test", "write a function", scope=scope)
    result = worker.run(task, cap)

    assert result.ok is False
    assert result.actions == 0
    assert calls == []                      # subprocess.run was NEVER called
    assert "task_halted" in _audit_actions(kernel)
    assert "claude_dispatch" not in _audit_actions(kernel)


def test_zero_quota_gates_before_subprocess(monkeypatch):
    # A token issued with quota=0 cannot spend -> worker halts before any side effect.
    kernel = Kernel()
    scope = "src/**"
    cap = _cap(kernel, scope, quota=0)
    assert cap is not None

    calls: list = []
    monkeypatch.setattr(claude_mod.subprocess, "run", _fake_run_factory(calls))

    worker = ClaudeSubagentWorker(claude_bin="claude")
    task = TaskSpec("t1", "ep-test", "write a function", scope=scope)
    result = worker.run(task, cap)

    assert result.ok is False
    assert calls == []                      # gated before the model dispatch
    assert "claude_dispatch" not in _audit_actions(kernel)


# --- (b) success writes artifact honouring metadata['artifact_suffix'] -----

def test_success_writes_artifact_with_metadata_suffix(monkeypatch, tmp_path: Path):
    kernel = Kernel()
    scope = "src/**"
    cap = _cap(kernel, scope)
    assert cap is not None

    calls: list = []
    monkeypatch.setattr(
        claude_mod.subprocess, "run",
        _fake_run_factory(calls, stdout="def f(): pass", returncode=0),
    )

    worker = ClaudeSubagentWorker(claude_bin="claude")
    task = TaskSpec(
        "t1", "ep-test", "write a function",
        scope=scope, workdir=str(tmp_path),
        metadata={"artifact_suffix": ".py"},
    )
    result = worker.run(task, cap)

    assert result.ok is True
    assert result.actions == 1
    assert len(calls) == 1                   # exactly one model dispatch
    # artifact honours metadata['artifact_suffix'] (.py, not the default .md)
    expected = tmp_path / "t1.py"
    assert result.artifacts == [str(expected)]
    assert expected.exists()
    assert expected.read_text(encoding="utf-8").strip() == "def f(): pass"
    assert not (tmp_path / "t1.md").exists()


# --- (c) audit records include claude_dispatch and claude_returned ---------

def test_audit_records_dispatch_and_returned(monkeypatch, tmp_path: Path):
    kernel = Kernel()
    scope = "src/**"
    cap = _cap(kernel, scope)
    assert cap is not None

    monkeypatch.setattr(
        claude_mod.subprocess, "run",
        _fake_run_factory([], stdout="def f(): pass", returncode=0),
    )

    worker = ClaudeSubagentWorker(claude_bin="claude")
    task = TaskSpec("t1", "ep-test", "write a function", scope=scope, workdir=str(tmp_path))
    result = worker.run(task, cap)

    assert result.ok is True
    actions = _audit_actions(kernel)
    assert "claude_dispatch" in actions
    assert "claude_returned" in actions
    # dispatch is recorded before the return, and the chain stays verifiable
    assert actions.index("claude_dispatch") < actions.index("claude_returned")
    assert kernel.verify()


# --- (d) nonzero returncode -> ok=False ------------------------------------

def test_nonzero_returncode_yields_failure(monkeypatch, tmp_path: Path):
    kernel = Kernel()
    scope = "src/**"
    cap = _cap(kernel, scope)
    assert cap is not None

    monkeypatch.setattr(
        claude_mod.subprocess, "run",
        _fake_run_factory([], stdout="", returncode=2, stderr="boom"),
    )

    worker = ClaudeSubagentWorker(claude_bin="claude")
    task = TaskSpec("t1", "ep-test", "write a function", scope=scope, workdir=str(tmp_path))
    result = worker.run(task, cap)

    assert result.ok is False
    assert result.actions == 1               # the dispatch was spent before failing
    assert "boom" in (result.error or "")
    # claude_returned is still audited even on a nonzero exit
    assert "claude_returned" in _audit_actions(kernel)
    # nothing was written on failure
    assert result.artifacts == []
    assert list(tmp_path.iterdir()) == []


# --- real-binary smoke test (SKIPPED by default; keeps CI green) -----------

_REAL_CLAUDE = shutil.which("claude")


@pytest.mark.skipif(_REAL_CLAUDE is None, reason="no real claude binary present")
def test_real_one_word_generation(tmp_path: Path):
    """Exercises the actual CLI for a single word. Skipped unless `claude` is on PATH."""
    kernel = Kernel()
    scope = "out/**"
    cap = _cap(kernel, scope)
    assert cap is not None

    worker = ClaudeSubagentWorker(claude_bin=_REAL_CLAUDE)
    task = TaskSpec(
        "t1", "ep-real",
        "Reply with exactly one word: hello",
        scope=scope, workdir=str(tmp_path),
        metadata={"artifact_suffix": ".txt"},
    )
    result = worker.run(task, cap)
    assert result.ok is True
    assert result.output.strip() != ""
    assert (tmp_path / "t1.txt").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
