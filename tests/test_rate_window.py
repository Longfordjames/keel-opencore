"""Tests for RateWindowGate — sliding-window deny gate."""

from __future__ import annotations

import pytest

from keel.kernel.rate_window import RateWindowGate, _MonotonicClock
from keel.kernel.clock import ManualClock
from keel.kernel.policy import ConstraintGate, GateChain
from keel.kernel.types import GateOutcome, GateRequest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _req() -> GateRequest:
    return GateRequest(
        episode_id="ep1",
        agent_id="agent1",
        resource="tool/x",
        requires_token=False,
    )


# ---------------------------------------------------------------------------
# (1) Calls below the cap pass (return None)
# ---------------------------------------------------------------------------

def test_calls_below_cap_pass():
    clock = ManualClock(start=100.0)
    gate = RateWindowGate(max_calls=3, window_sec=10.0, clock=clock)
    req = _req()

    # First two calls are below cap=3 and must return None.
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    clock.advance(1.0)
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None


# ---------------------------------------------------------------------------
# (2) Calls at/above the cap are denied
# ---------------------------------------------------------------------------

def test_calls_at_cap_are_denied():
    clock = ManualClock(start=100.0)
    gate = RateWindowGate(max_calls=2, window_sec=10.0, clock=clock)
    req = _req()

    # Fill the window.
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    clock.advance(0.5)
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None

    # Third call must be denied.
    clock.advance(0.5)
    decision = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.DENY
    assert decision.gate == "rate_window"
    assert "exceeded" in decision.reason


def test_calls_above_cap_still_denied():
    clock = ManualClock(start=0.0)
    gate = RateWindowGate(max_calls=1, window_sec=60.0, clock=clock)
    req = _req()

    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None  # admitted

    for _ in range(5):
        clock.advance(0.1)
        d = gate.evaluate(req, killed=False, quota_zeroed=False)
        assert d is not None
        assert d.outcome is GateOutcome.DENY


# ---------------------------------------------------------------------------
# (3) Old entries slide out after window_sec elapses
# ---------------------------------------------------------------------------

def test_old_entries_evicted_after_window():
    clock = ManualClock(start=0.0)
    gate = RateWindowGate(max_calls=2, window_sec=10.0, clock=clock)
    req = _req()

    # Fill the window at t=0.
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None

    # Advance past the window; old entries should be evicted.
    clock.advance(10.1)
    result = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert result is None, "After window elapses the slot should be free"


def test_partial_eviction():
    """Only entries older than the window are evicted; newer ones still count."""
    clock = ManualClock(start=0.0)
    gate = RateWindowGate(max_calls=2, window_sec=10.0, clock=clock)
    req = _req()

    # t=0: first call admitted.
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None

    # t=8: second call admitted.
    clock.advance(8.0)
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None

    # t=10.1: first entry (t=0) is evicted; second (t=8) still in window.
    # cap=2, window has 1 entry → should admit.
    clock.advance(2.1)
    result = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert result is None, "One slot freed by eviction; call should pass"

    # Now window is full again (t=8 and t=10.1 are both within [0.1, 10.2]).
    clock.advance(0.1)
    decision = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.DENY


# ---------------------------------------------------------------------------
# (4) Gate plugs into a real GateChain; chain returns DENY when window full
# ---------------------------------------------------------------------------

def test_gate_in_chain_deny():
    clock = ManualClock(start=0.0)
    gate = RateWindowGate(max_calls=2, window_sec=5.0, clock=clock)
    chain = GateChain([gate])
    req = _req()

    chain.evaluate(req, killed=False, quota_zeroed=False)  # call 1
    clock.advance(0.1)
    chain.evaluate(req, killed=False, quota_zeroed=False)  # call 2

    # Third call — chain should return DENY.
    clock.advance(0.1)
    decision = chain.evaluate(req, killed=False, quota_zeroed=False)
    assert decision.outcome is GateOutcome.DENY
    assert decision.gate == "rate_window"


# ---------------------------------------------------------------------------
# (5) ALLOW outcome returned when the window clears
# ---------------------------------------------------------------------------

def test_chain_allow_after_window_clears():
    clock = ManualClock(start=0.0)
    gate = RateWindowGate(max_calls=1, window_sec=5.0, clock=clock)
    chain = GateChain([gate])
    req = _req()

    # First call passes.
    d1 = chain.evaluate(req, killed=False, quota_zeroed=False)
    assert d1.outcome is GateOutcome.ALLOW

    # Second call is denied (window full).
    clock.advance(1.0)
    d2 = chain.evaluate(req, killed=False, quota_zeroed=False)
    assert d2.outcome is GateOutcome.DENY

    # Advance past the window; call should be ALLOW again.
    clock.advance(5.0)
    d3 = chain.evaluate(req, killed=False, quota_zeroed=False)
    assert d3.outcome is GateOutcome.ALLOW


# ---------------------------------------------------------------------------
# (6) Custom deny_outcome is respected
# ---------------------------------------------------------------------------

def test_custom_deny_outcome_escalate():
    clock = ManualClock(start=0.0)
    gate = RateWindowGate(
        max_calls=1,
        window_sec=10.0,
        clock=clock,
        deny_outcome=GateOutcome.ESCALATE,
    )
    req = _req()

    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None

    clock.advance(0.5)
    decision = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.ESCALATE


# ---------------------------------------------------------------------------
# (7) window_sec <= 0 is rejected at construction (misconfig guard)
# ---------------------------------------------------------------------------


def test_window_sec_must_be_positive():
    with pytest.raises(ValueError):
        RateWindowGate(max_calls=1, window_sec=0)
    with pytest.raises(ValueError):
        RateWindowGate(max_calls=1, window_sec=-1)
    # Legitimate positive window still constructs and admits under the cap.
    gate = RateWindowGate(max_calls=1, window_sec=10.0, clock=ManualClock(start=0.0))
    assert gate.evaluate(_req(), killed=False, quota_zeroed=False) is None


def test_rejects_non_finite_window_sec():
    """NaN/Inf defeat ``<= 0``; must fail closed at construction."""
    with pytest.raises(ValueError):
        RateWindowGate(max_calls=5, window_sec=float("nan"))
    with pytest.raises(ValueError):
        RateWindowGate(max_calls=5, window_sec=float("inf"))


def test_rejects_non_finite_max_calls():
    """NaN/+-Inf make ``len >= max_calls`` always False (fail-open flood); reject at construction."""
    with pytest.raises(ValueError):
        RateWindowGate(max_calls=float("nan"), window_sec=10.0)
    with pytest.raises(ValueError):
        RateWindowGate(max_calls=float("inf"), window_sec=10.0)
    with pytest.raises(ValueError):
        RateWindowGate(max_calls=float("-inf"), window_sec=10.0)


def test_finite_config_evaluate_unchanged():
    """Control: legitimate finite config still admits under cap then denies at cap."""
    clock = ManualClock(start=0.0)
    gate = RateWindowGate(max_calls=5, window_sec=10.0, clock=clock)
    req = _req()
    for _ in range(5):
        assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
        clock.advance(0.1)
    decision = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.DENY


# ---------------------------------------------------------------------------
# (8) Containment flags: pass-through without consuming sliding-window quota
# ---------------------------------------------------------------------------


def test_killed_pass_through_does_not_consume_quota():
    """killed=True must not append timestamps; first post-containment call admits."""
    clock = ManualClock(start=100.0)
    gate = RateWindowGate(max_calls=2, window_sec=60.0, clock=clock)
    req = _req()

    assert gate.evaluate(req, killed=True, quota_zeroed=False) is None
    assert gate.evaluate(req, killed=True, quota_zeroed=False) is None
    assert len(gate._timestamps) == 0

    # Containment lifted: quota untouched, first real request must pass.
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    assert len(gate._timestamps) == 1


def test_quota_zeroed_pass_through_does_not_consume_quota():
    """quota_zeroed=True is symmetric to killed: pass-through, no quota burn."""
    clock = ManualClock(start=100.0)
    gate = RateWindowGate(max_calls=2, window_sec=60.0, clock=clock)
    req = _req()

    assert gate.evaluate(req, killed=False, quota_zeroed=True) is None
    assert gate.evaluate(req, killed=False, quota_zeroed=True) is None
    assert len(gate._timestamps) == 0

    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    assert len(gate._timestamps) == 1


def test_containment_pass_through_leaves_nonempty_window_untouched():
    """Grok review nit: containment flags must not touch a window that already has entries
    (an evict-then-early-return implementation would pass the empty-window tests above but
    still silently mutate a non-empty window)."""
    clock = ManualClock(start=100.0)
    gate = RateWindowGate(max_calls=3, window_sec=60.0, clock=clock)
    req = _req()

    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    clock.advance(1.0)
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    assert len(gate._timestamps) == 2

    clock.advance(1.0)
    for _ in range(5):
        assert gate.evaluate(req, killed=True, quota_zeroed=False) is None
    assert len(gate._timestamps) == 2

    clock.advance(1.0)
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    assert len(gate._timestamps) == 3


def test_normal_path_still_consumes_quota_and_denies_at_cap():
    """Control: killed=False, quota_zeroed=False still fills the window and denies."""
    clock = ManualClock(start=100.0)
    gate = RateWindowGate(max_calls=2, window_sec=60.0, clock=clock)
    req = _req()

    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    clock.advance(0.5)
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    assert len(gate._timestamps) == 2

    clock.advance(0.5)
    decision = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.DENY
    assert decision.gate == "rate_window"


# ---------------------------------------------------------------------------
# (9) Default clock is monotonic: wall-clock jumps cannot over-admit
# ---------------------------------------------------------------------------


def test_default_clock_immune_to_wall_clock_jump(monkeypatch):
    """Production default must not read time.time(); adversarial wall jumps must not over-admit."""
    times = iter([100.0, 101.0, 112.0, 101.05])
    monkeypatch.setattr("time.time", lambda: next(times))

    gate = RateWindowGate(max_calls=2, window_sec=10.0)
    # Grok review nit: admissions<=2 alone can't distinguish "uses time.monotonic" from "uses
    # any clock that happens to ignore the patched time.time() sequence" (e.g. a frozen clock).
    # Assert the concrete default clock type too, so this test can't silently pass for the
    # wrong reason if a future refactor swaps in some other non-time.time() clock.
    assert isinstance(gate._clock, _MonotonicClock)
    req = _req()
    admissions = 0
    for _ in range(4):
        if gate.evaluate(req, killed=False, quota_zeroed=False) is None:
            admissions += 1
    assert admissions <= 2


def test_injected_non_monotonic_clock_is_callers_responsibility():
    """Negative control: injecting a non-monotonic clock retains original over-admission by design."""

    class FakeClock:
        def __init__(self, values: list[float]) -> None:
            self._values = iter(values)

        def now(self) -> float:
            return next(self._values)

    gate = RateWindowGate(
        max_calls=2,
        window_sec=10.0,
        clock=FakeClock([100.0, 101.0, 112.0, 101.05]),
    )
    req = _req()
    admissions = 0
    for _ in range(4):
        if gate.evaluate(req, killed=False, quota_zeroed=False) is None:
            admissions += 1
    assert admissions > 2


def test_default_clock_admit_then_deny_sanity():
    """Real default clock constructs and enforces max_calls=1 back-to-back."""
    gate = RateWindowGate(max_calls=1, window_sec=10.0)
    req = _req()
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    decision = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.DENY


def test_rate_window_escalate_outcome_before_denylist_constraint_raises_order_hazard():
    with pytest.raises(ValueError, match="order hazard"):
        GateChain([
            RateWindowGate(max_calls=1, window_sec=60.0, deny_outcome=GateOutcome.ESCALATE),
            ConstraintGate(denylist={"honeypot.egress"}),
        ])


def test_rate_window_default_deny_outcome_before_denylist_constraint_does_not_raise():
    GateChain([
        RateWindowGate(max_calls=5, window_sec=60.0),
        ConstraintGate(denylist={"honeypot.egress"}),
    ])


def test_rate_window_string_escalate_outcome_before_denylist_constraint_raises_order_hazard():
    """GateOutcome is a (str, Enum): a caller passing the plain string "escalate" (not the enum
    member) must still be recognized as escalate-capable, since `deny_outcome == GateOutcome.ESCALATE`
    is True for both -- an `is`-based check would silently miss this (round13 round-4 finding)."""
    with pytest.raises(ValueError, match="order hazard"):
        GateChain([
            RateWindowGate(max_calls=1, window_sec=60.0, deny_outcome="escalate"),
            ConstraintGate(denylist={"honeypot.egress"}),
        ])


def test_rate_window_string_deny_outcome_is_coerced_to_real_enum_member():
    """round13 round-5 finding: deny_outcome was stored unconverted, so a caller passing the plain
    string "deny" (not the enum member) produced a GateDecision whose .outcome failed every downstream
    `is GateOutcome.DENY` identity check (Kernel.authorize's token-issuance refusal, MonitorChain's
    is_denied/is_escalated) even though it compared equal -- a fail-open authorization bypass, not just
    an order-hazard gap. self.deny_outcome must be the real enum member regardless of caller spelling."""
    gate = RateWindowGate(max_calls=0, window_sec=60.0, deny_outcome="deny")
    assert gate.deny_outcome is GateOutcome.DENY
    req = GateRequest("ep", "w", resource="x", has_token=True, requires_token=False)
    decision = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.DENY  # the actual downstream check kernel.py/monitoring.py use


def test_rate_window_invalid_deny_outcome_string_raises_value_error():
    with pytest.raises(ValueError):
        RateWindowGate(max_calls=5, window_sec=60.0, deny_outcome="not_a_real_outcome")


# ---------------------------------------------------------------------------
# round13: max_calls/window_sec must stay validated after construction too
# (round13-rate-window-quota-gate-public-attrs-no-revalidation-on-mutation)
# ---------------------------------------------------------------------------

def test_max_calls_post_construct_mutation_to_nan_is_rejected_not_silently_stored():
    """Pre-fix: max_calls was a plain public attribute, so `gate.max_calls = float('nan')`
    silently succeeded and permanently disabled the cap (`len(...) >= nan` is always False).
    Post-fix: the same assignment must raise, and the cap must remain enforced."""
    clock = ManualClock(start=0.0)
    gate = RateWindowGate(max_calls=2, window_sec=60.0, clock=clock)
    req = _req()
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None

    with pytest.raises(ValueError, match="max_calls must be finite"):
        gate.max_calls = float("nan")

    # The rejected assignment must not have taken effect: cap 2 is still enforced.
    assert gate.max_calls == 2
    decision = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.DENY


def test_window_sec_post_construct_mutation_to_non_positive_is_rejected():
    gate = RateWindowGate(max_calls=5, window_sec=60.0)
    with pytest.raises(ValueError, match="window_sec must be > 0"):
        gate.window_sec = 0.0
    with pytest.raises(ValueError, match="window_sec must be > 0"):
        gate.window_sec = float("nan")
    assert gate.window_sec == 60.0


def test_max_calls_valid_post_construct_mutation_still_works_and_is_enforced():
    """Negative-of-negative: legitimate operational retuning of the cap must still work --
    the fix only closes the invalid-value bypass, it does not freeze the attribute."""
    clock = ManualClock(start=0.0)
    gate = RateWindowGate(max_calls=1, window_sec=60.0, clock=clock)
    req = _req()
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is not None  # cap=1 already hit

    gate.max_calls = 3
    assert gate.max_calls == 3
    # window has 1 admitted timestamp; cap is now 3, so two more calls admit before denying.
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is not None
