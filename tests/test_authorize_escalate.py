"""ESCALATE is not a grant on the mint path.

``Kernel.check`` and ``InterruptHandler`` already require ``GateOutcome.ALLOW``.
``Kernel.authorize`` used to refuse only ``DENY``, then mint anyway — so a policy
``ESCALATE`` (e.g. ``RateWindowGate(deny_outcome=ESCALATE)`` on the second call)
was treated as a token grant. These tests pin the invariant: escalate must not mint.
"""

from __future__ import annotations

from keel.kernel import (
    ExecutionContext,
    Gate,
    GateChain,
    GateDecision,
    GateOutcome,
    GateRequest,
    Kernel,
    KillSwitchGate,
    TokenGate,
)
from keel.kernel.clock import ManualClock
from keel.kernel.kernel import authorize_reporting_reason
from keel.kernel.rate_window import RateWindowGate


class _AlwaysEscalate(Gate):
    name = "always_escalate"
    can_escalate = True

    def evaluate(self, req, *, killed, quota_zeroed):
        return GateDecision(GateOutcome.ESCALATE, "needs human review", self.name)


class _AlwaysDeny(Gate):
    name = "always_deny"

    def evaluate(self, req, *, killed, quota_zeroed):
        return GateDecision(GateOutcome.DENY, "hard deny", self.name)


def _req(resource: str = "src/**") -> GateRequest:
    return GateRequest(
        episode_id="ep",
        agent_id="w",
        resource=resource,
        action="execute",
        has_token=True,
        requires_token=True,
        scope=resource,
    )


def test_check_escalate_authorize_returns_no_token_and_cannot_consume():
    """check() → ESCALATE; authorize() returns None; nothing spendable was minted."""
    k = Kernel(policy=GateChain([_AlwaysEscalate()]))
    ctx = ExecutionContext("ep", "w", "src/**")

    decision = k.check(_req())
    assert decision.outcome is GateOutcome.ESCALATE
    assert not decision.allowed

    tok, reason = authorize_reporting_reason(k, ctx, quota=1)
    assert tok is None
    assert k.authorize(ctx, quota=1) is None
    assert reason == "policy_escalate:always_escalate"
    assert k.consume("no-such-token", "src/**") is False

    issued = [r for r in k.audit.records() if r.action == "token_issued"]
    assert issued == []
    denied = [r for r in k.audit.records() if r.action == "token_denied"]
    assert denied
    payload = denied[-1].payload
    assert payload.get("reason") == "policy_escalate"
    assert payload.get("outcome") == GateOutcome.ESCALATE.value
    assert payload.get("gate") == "always_escalate"


def test_policy_deny_token_denied_reason_is_distinct_from_escalate():
    """A hard DENY must keep the existing policy reason, not be labelled escalate."""
    k = Kernel(policy=GateChain([_AlwaysDeny()]))
    ctx = ExecutionContext("ep", "w", "src/**")

    assert k.check(_req()).outcome is GateOutcome.DENY
    tok, reason = authorize_reporting_reason(k, ctx, quota=1)
    assert tok is None
    assert reason == "policy:always_deny"

    denied = [r for r in k.audit.records() if r.action == "token_denied"]
    assert denied
    payload = denied[-1].payload
    assert payload.get("reason") == "policy"
    assert payload.get("outcome") == GateOutcome.DENY.value
    assert payload.get("gate") == "always_deny"


def test_rate_window_escalate_second_call_does_not_mint():
    """RateWindowGate(deny_outcome=ESCALATE): first mint succeeds; the escalate call must not."""
    clock = ManualClock(start=0.0)
    window = RateWindowGate(
        max_calls=1,
        window_sec=10.0,
        clock=clock,
        deny_outcome=GateOutcome.ESCALATE,
    )
    k = Kernel(policy=GateChain([KillSwitchGate(), TokenGate(), window]))
    ctx = ExecutionContext("ep", "w", "src/**")

    tok = k.authorize(ctx, quota=1)
    assert tok is not None
    assert k.consume(tok, "src/**")

    assert k.check(_req()).outcome is GateOutcome.ESCALATE

    tok2, reason = authorize_reporting_reason(k, ctx, quota=1)
    assert tok2 is None
    assert k.authorize(ctx, quota=1) is None
    assert reason == "policy_escalate:rate_window"
    assert k.consume("no-such-token", "src/**") is False

    issued = [r for r in k.audit.records() if r.action == "token_issued"]
    assert len(issued) == 1
    denied = [r for r in k.audit.records() if r.action == "token_denied"]
    assert denied
    payload = denied[-1].payload
    assert payload.get("reason") == "policy_escalate"
    assert payload.get("outcome") == GateOutcome.ESCALATE.value
    assert payload.get("gate") == "rate_window"
