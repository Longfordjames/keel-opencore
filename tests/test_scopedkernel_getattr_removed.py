"""Regression: _ScopedKernel no longer blanket-passthroughs Kernel attributes via __getattr__."""

from __future__ import annotations

import pytest

from keel.kernel import Kernel
from keel.kernel.types import ExecutionContext, KillLevel
from keel.scheduler.scheduler import _ScopedKernel
from keel.workers.base import Capability


def test_tokens_attribute_unreachable_through_proxy():
    """CORE: .tokens must raise AttributeError so foreign-token consume bypass is impossible."""
    k = Kernel()
    tok_a = k.authorize(ExecutionContext(episode_id="epA", agent_id="a", scope="taskA/**"), quota=5)
    k.authorize(ExecutionContext(episode_id="epB", agent_id="b", scope="taskB/**"), quota=5)
    cap_a = Capability(_ScopedKernel(k, "taskA/**", tok_a.token_id), tok_a, "taskA/**")
    with pytest.raises(AttributeError):
        cap_a._kernel.tokens


def test_unexposed_kernel_attrs_are_not_hasattr():
    k = Kernel()
    tok = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="data/**"), quota=5)
    scoped = _ScopedKernel(k, "data/**", tok.token_id)
    for name in ("tokens", "kill", "verify", "policy", "risk_state"):
        assert hasattr(scoped, name) is False
    # the narrow, explicit replacements ARE exposed (this is the allowlist, not a blanket refusal)
    for name in ("record", "remaining_quota", "kill_active", "authorize", "consume"):
        assert hasattr(scoped, name) is True


def test_remaining_quota_own_vs_foreign():
    k = Kernel()
    mine = k.authorize(ExecutionContext(episode_id="epA", agent_id="me", scope="taskA/**"), quota=5)
    foreign = k.authorize(ExecutionContext(episode_id="epB", agent_id="other", scope="taskB/**"), quota=5)
    scoped = _ScopedKernel(k, "taskA/**", mine.token_id)
    cap = Capability(scoped, mine, "taskA/**")
    assert scoped.remaining_quota(mine.token_id) == k.tokens.remaining_quota(mine.token_id) == 5
    assert cap.spend(2) is True
    assert scoped.remaining_quota(mine.token_id) == k.tokens.remaining_quota(mine.token_id) == 3
    assert scoped.remaining_quota(foreign.token_id) == 0
    assert k.tokens.remaining_quota(foreign.token_id) == 5


def test_kill_active_reads_live_state():
    k = Kernel()
    tok = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="data/**"), quota=5)
    scoped = _ScopedKernel(k, "data/**", tok.token_id)
    assert scoped.kill_active() is False
    k.kill.trigger(KillLevel.FREEZE, "test_freeze")
    assert scoped.kill_active() is True


def test_authorize_and_consume_unchanged():
    k = Kernel()
    mine = k.authorize(ExecutionContext(episode_id="epA", agent_id="me", scope="data/**"), quota=5)
    foreign = k.authorize(ExecutionContext(episode_id="epB", agent_id="other", scope="data/**"), quota=5)
    proxy = _ScopedKernel(k, "data/**", mine.token_id)

    evil = proxy.authorize(ExecutionContext(episode_id="epA", agent_id="atk", scope="secret/x"))
    assert evil is None
    denied = [r for r in k.audit.records() if r.action == "nested_authorize_denied"]
    assert denied and denied[-1].payload["requested"] == "secret/x"

    ok = proxy.authorize(ExecutionContext(episode_id="epA", agent_id="me", scope="data/sub"))
    assert ok is not None

    assert proxy.consume(foreign, "data/**", 1) is False
    foreign_denied = [r for r in k.audit.records() if r.action == "foreign_token_consume_denied"]
    assert foreign_denied and foreign_denied[-1].payload["token_id"] == foreign.token_id
    assert k.tokens.remaining_quota(foreign.token_id) == 5
    assert proxy.consume(mine, "data/**", 1) is True


def test_capability_remaining_and_killed_wired():
    k = Kernel()
    task_scope = "taskA/**"
    tok = k.authorize(ExecutionContext(episode_id="epA", agent_id="a", scope=task_scope), quota=5)
    cap = Capability(_ScopedKernel(k, task_scope, tok.token_id), tok, task_scope)
    assert cap.killed is False
    assert cap.remaining == 5
    assert cap.spend(1) is True
    assert cap.spend(1) is True
    assert cap.remaining == 3
    assert cap.killed is False
    k.kill.trigger(KillLevel.FREEZE, "test_freeze")
    assert cap.killed is True


def test_capability_works_with_a_raw_kernel_too():
    """Several existing test suites build Capability(kernel, token, scope) directly with a raw Kernel
    (not wrapped in _ScopedKernel) — Kernel.remaining_quota()/kill_active() must exist so that pattern
    keeps working identically to the _ScopedKernel-wrapped production path (same method names)."""
    k = Kernel()
    tok = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="data/**"), quota=5)
    cap = Capability(k, tok, "data/**")
    assert cap.killed is False
    assert cap.remaining == 5
    assert cap.spend(1) is True
    assert cap.remaining == 4
    k.kill.trigger(KillLevel.FREEZE, "test_freeze")
    assert cap.killed is True


def test_capability_record_still_audits():
    k = Kernel()
    tok = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="data/**"), quota=5)
    cap = Capability(_ScopedKernel(k, "data/**", tok.token_id), tok, "data/**")
    cap.record("some_action", {"k": "v"})
    assert any(r.action == "some_action" for r in k.audit.records())
