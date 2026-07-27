"""Tests for AnomalyGate.

Covers:
1. Gate returns None when audit window has few denials.
2. Gate returns DENY when denial count meets/exceeds max_denials.
3. Gate returns ESCALATE when a kill_triggered record is in the window.
4. Gate plugs into a real GateChain and the chain returns the expected outcome.
5. A fresh kernel with no audit records passes (returns None).
"""

import pytest

from keel.observe.anomaly_gate import AnomalyGate
from keel.kernel.kernel import Kernel
from keel.kernel.policy import ConstraintGate, GateChain
from keel.kernel.types import GateOutcome, GateRequest, KillLevel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_kernel() -> Kernel:
    """Return a fresh in-memory Kernel."""
    return Kernel()


def _make_req() -> GateRequest:
    return GateRequest(
        episode_id="ep-test",
        agent_id="agent-test",
        resource="tool/do_thing",
        action="execute",
        risk=0.0,
        has_token=True,
        requires_token=False,
    )


def _inject_denial(kernel: Kernel, n: int) -> None:
    """Inject *n* denial-class audit records directly into the kernel's audit chain."""
    for i in range(n):
        kernel.record(f"ep-{i}", "C", "gate_denied", {"reason": "injected"})


def _inject_kill(kernel: Kernel) -> None:
    """Inject a kill_triggered audit record."""
    kernel.record("ep-kill", "K", "kill_triggered", {"level": 1, "reason": "test"})


# ---------------------------------------------------------------------------
# Test 1 — few denials → None (pass through)
# ---------------------------------------------------------------------------

def test_few_denials_returns_none():
    """Below the threshold, gate should return None."""
    kernel = _make_kernel()
    _inject_denial(kernel, 3)  # fewer than default max_denials=5

    gate = AnomalyGate(kernel, window=20, max_denials=5)
    result = gate.evaluate(_make_req(), killed=False, quota_zeroed=False)

    assert result is None


# ---------------------------------------------------------------------------
# Test 2 — denial count meets/exceeds max_denials → DENY
# ---------------------------------------------------------------------------

def test_denial_spike_returns_deny_at_threshold():
    """Exactly at max_denials, gate must return DENY."""
    kernel = _make_kernel()
    _inject_denial(kernel, 5)  # exactly max_denials=5

    gate = AnomalyGate(kernel, window=20, max_denials=5)
    result = gate.evaluate(_make_req(), killed=False, quota_zeroed=False)

    assert result is not None
    assert result.outcome is GateOutcome.DENY
    assert "denial spike" in result.reason
    assert result.gate == "anomaly"


def test_denial_spike_returns_deny_above_threshold():
    """Above max_denials, gate must still return DENY."""
    kernel = _make_kernel()
    _inject_denial(kernel, 10)

    gate = AnomalyGate(kernel, window=20, max_denials=5)
    result = gate.evaluate(_make_req(), killed=False, quota_zeroed=False)

    assert result is not None
    assert result.outcome is GateOutcome.DENY


# ---------------------------------------------------------------------------
# Test 3 — kill_triggered in window → ESCALATE
# ---------------------------------------------------------------------------

def test_kill_in_window_returns_escalate():
    """When escalate_on_kill=True and a kill record is present, must return ESCALATE."""
    kernel = _make_kernel()
    _inject_kill(kernel)

    gate = AnomalyGate(kernel, window=20, escalate_on_kill=True)
    result = gate.evaluate(_make_req(), killed=False, quota_zeroed=False)

    assert result is not None
    assert result.outcome is GateOutcome.ESCALATE
    assert "kill" in result.reason
    assert result.gate == "anomaly"


def test_kill_in_window_no_escalate_when_disabled():
    """When escalate_on_kill=False, kill records should NOT cause ESCALATE."""
    kernel = _make_kernel()
    _inject_kill(kernel)
    # also stay below denial threshold
    _inject_denial(kernel, 2)

    gate = AnomalyGate(kernel, window=20, max_denials=5, escalate_on_kill=False)
    result = gate.evaluate(_make_req(), killed=False, quota_zeroed=False)

    assert result is None


def test_escalate_takes_priority_over_deny():
    """ESCALATE (kill) should be returned before a denial-spike DENY."""
    kernel = _make_kernel()
    _inject_denial(kernel, 10)  # over threshold
    _inject_kill(kernel)

    gate = AnomalyGate(kernel, window=20, max_denials=5, escalate_on_kill=True)
    result = gate.evaluate(_make_req(), killed=False, quota_zeroed=False)

    assert result is not None
    assert result.outcome is GateOutcome.ESCALATE


# ---------------------------------------------------------------------------
# Test 4 — plugs into real GateChain
# ---------------------------------------------------------------------------

def test_gate_chain_deny_on_spike():
    """AnomalyGate integrated into a GateChain produces DENY on spike."""
    kernel = _make_kernel()
    _inject_denial(kernel, 7)

    chain = GateChain([AnomalyGate(kernel, window=20, max_denials=5)])
    decision = chain.evaluate(_make_req(), killed=False, quota_zeroed=False)

    assert decision.outcome is GateOutcome.DENY


def test_gate_chain_allow_when_no_anomaly():
    """AnomalyGate in a chain passes through and chain returns ALLOW when no anomaly."""
    kernel = _make_kernel()
    _inject_denial(kernel, 2)

    chain = GateChain([AnomalyGate(kernel, window=20, max_denials=5)])
    decision = chain.evaluate(_make_req(), killed=False, quota_zeroed=False)

    assert decision.outcome is GateOutcome.ALLOW


def test_gate_chain_escalate_on_kill():
    """AnomalyGate in a chain produces ESCALATE when kill record present."""
    kernel = _make_kernel()
    _inject_kill(kernel)

    chain = GateChain([AnomalyGate(kernel, window=20, escalate_on_kill=True)])
    decision = chain.evaluate(_make_req(), killed=False, quota_zeroed=False)

    assert decision.outcome is GateOutcome.ESCALATE


# ---------------------------------------------------------------------------
# Test 5 — fresh kernel with no audit records passes
# ---------------------------------------------------------------------------

def test_fresh_kernel_no_records_returns_none():
    """A brand-new kernel with an empty audit chain should pass (return None)."""
    kernel = _make_kernel()
    assert len(kernel.audit.records()) == 0

    gate = AnomalyGate(kernel, window=20, max_denials=5)
    result = gate.evaluate(_make_req(), killed=False, quota_zeroed=False)

    assert result is None


# ---------------------------------------------------------------------------
# Edge-cases / extra coverage
# ---------------------------------------------------------------------------

def test_killed_or_quota_zeroed_returns_none():
    """When killed or quota_zeroed, AnomalyGate must defer (return None)."""
    kernel = _make_kernel()
    _inject_denial(kernel, 99)  # would normally trigger DENY

    gate = AnomalyGate(kernel, window=100, max_denials=5)

    assert gate.evaluate(_make_req(), killed=True, quota_zeroed=False) is None
    assert gate.evaluate(_make_req(), killed=False, quota_zeroed=True) is None


def test_window_limits_scan():
    """Records outside the window should not be counted."""
    kernel = _make_kernel()
    # Inject 15 denials first (outside a window=5 view)
    _inject_denial(kernel, 15)
    # Then inject 2 innocuous records to push the denials out of the window
    for i in range(3):
        kernel.record("ep-ok", "C", "token_issued", {})

    gate = AnomalyGate(kernel, window=3, max_denials=5)
    result = gate.evaluate(_make_req(), killed=False, quota_zeroed=False)
    # The window of 3 has only "token_issued" records — no denial spike
    assert result is None


def test_custom_name_propagated():
    """Custom gate name must appear in the GateDecision."""
    kernel = _make_kernel()
    _inject_denial(kernel, 10)

    gate = AnomalyGate(kernel, window=20, max_denials=5, name="my_anomaly")
    result = gate.evaluate(_make_req(), killed=False, quota_zeroed=False)

    assert result is not None
    assert result.gate == "my_anomaly"


def test_type_error_on_bad_kernel():
    """Passing a non-Kernel object must raise TypeError."""
    with pytest.raises(TypeError):
        AnomalyGate("not_a_kernel")


def test_anomalygate_default_escalate_on_kill_before_denylist_constraint_raises_order_hazard():
    kernel = _make_kernel()
    with pytest.raises(ValueError, match="order hazard"):
        GateChain([AnomalyGate(kernel, window=20), ConstraintGate(denylist={"honeypot.egress"})])


def test_anomalygate_escalate_on_kill_false_before_denylist_constraint_does_not_raise():
    kernel = _make_kernel()
    GateChain([AnomalyGate(kernel, window=20, escalate_on_kill=False), ConstraintGate(denylist={"honeypot.egress"})])
