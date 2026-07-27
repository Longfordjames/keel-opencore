"""Tests for resumable capability decisions (the four decision verbs)."""

from __future__ import annotations

from keel.interrupt import DecisionVerb, InterruptHandler, Interruption
from keel.kernel import (
    ConstraintGate,
    ExecutionContext,
    ExecutionToken,
    GateChain,
    KillSwitchGate,
    Kernel,
    KillLevel,
    RiskGate,
    TokenGate,
)


def _denying_kernel() -> Kernel:
    # a policy that denies a honeypot resource even with a token
    policy = GateChain([KillSwitchGate(), ConstraintGate(denylist={"honeypot.egress"}), TokenGate(), RiskGate()])
    return Kernel(policy=policy)


def test_allowed_request_returns_token():
    k = Kernel()
    out = InterruptHandler(k).request(ExecutionContext("ep", "w", "src/**"), resource="src/x.py", action="write")
    assert isinstance(out, ExecutionToken)


def test_denied_request_returns_interruption():
    k = _denying_kernel()
    out = InterruptHandler(k).request(ExecutionContext("ep", "w", "src/**"), resource="honeypot.egress")
    assert isinstance(out, Interruption)
    assert "denylist" in out.reason
    assert any(r.action == "interruption_raised" for r in k.audit.records())


def test_kill_makes_request_interruption():
    k = Kernel()
    k.trigger_kill(KillLevel.FREEZE, "op")
    out = InterruptHandler(k).request(ExecutionContext("ep", "w", "s"), resource="s/x")
    assert isinstance(out, Interruption)


def test_resolve_approve_issues_valid_token():
    k = _denying_kernel()
    h = InterruptHandler(k)
    intr = h.request(ExecutionContext("ep", "w", "src/**"), resource="honeypot.egress", action="exfil")
    assert isinstance(intr, Interruption)
    tok = h.resolve(intr, DecisionVerb.APPROVE)
    assert isinstance(tok, ExecutionToken)
    assert k.tokens.validate(tok.token_id, "src/**", action="exfil")
    assert any(r.action == "interruption_approved" for r in k.audit.records())


def test_resolve_reject_returns_none():
    k = _denying_kernel()
    h = InterruptHandler(k)
    intr = h.request(ExecutionContext("ep", "w", "src/**"), resource="honeypot.egress")
    assert h.resolve(intr, DecisionVerb.REJECT) is None
    assert any(r.action == "interruption_rejected" for r in k.audit.records())


def test_resolve_respond_returns_message():
    k = _denying_kernel()
    h = InterruptHandler(k)
    intr = h.request(ExecutionContext("ep", "w", "src/**"), resource="honeypot.egress")
    assert h.resolve(intr, DecisionVerb.RESPOND, response="not allowed") == "not allowed"


def test_resolve_edit_reruns_policy():
    k = _denying_kernel()
    h = InterruptHandler(k)
    intr = h.request(ExecutionContext("ep", "w", "src/**"), resource="honeypot.egress")
    # edit to an allowed scope/action -> token granted
    tok = h.resolve(intr, DecisionVerb.EDIT, edited_scope="safe/**", edited_action="read")
    assert isinstance(tok, ExecutionToken)


def test_interruption_serialization_roundtrip():
    k = _denying_kernel()
    intr = InterruptHandler(k).request(ExecutionContext("ep", "w", "src/**"), resource="honeypot.egress")
    assert isinstance(intr, Interruption)
    d = intr.to_dict()
    back = Interruption.from_dict(d)
    assert back == intr
    assert k.verify()


def test_resolve_approve_refuses_during_active_kill():
    # Interruption queued before kill; approve after FREEZE must fail closed (no mint).
    k = Kernel()
    h = InterruptHandler(k)
    k.trigger_kill(KillLevel.FREEZE, "op")
    intr = Interruption(
        interruption_id="intr-queued-pre-kill",
        episode_id="ep",
        agent_id="w",
        resource="tool.write",
        action="write",
        scope="scope1",
        reason="queued before kill",
    )
    assert h.resolve(intr, DecisionVerb.APPROVE) is None
    denied = [r for r in k.audit.records() if r.action == "interruption_approve_denied"]
    assert len(denied) == 1
    assert denied[0].payload["reason"] == "kill_active"
    assert not any(r.action == "interruption_approved" for r in k.audit.records())


def test_resolve_approve_after_kill_reset_mints_again():
    # Refusal tracks live kill state: after reset, a fresh APPROVE mints again.
    k = Kernel()
    h = InterruptHandler(k)
    k.trigger_kill(KillLevel.FREEZE, "op")
    intr_denied = Interruption(
        interruption_id="intr-during-kill",
        episode_id="ep",
        agent_id="w",
        resource="tool.write",
        action="write",
        scope="scope1",
        reason="queued before kill",
    )
    assert h.resolve(intr_denied, DecisionVerb.APPROVE) is None
    k.kill.reset()
    intr_after = Interruption(
        interruption_id="intr-after-reset",
        episode_id="ep",
        agent_id="w",
        resource="tool.write",
        action="write",
        scope="scope1",
        reason="after kill reset",
    )
    tok = h.resolve(intr_after, DecisionVerb.APPROVE)
    assert isinstance(tok, ExecutionToken)
