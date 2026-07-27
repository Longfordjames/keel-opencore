"""Exact-boundary tests for the kernel's comparison-heavy paths (mutation hardening).

Targets the off-by-one / comparison-operator mutants (`>` vs `>=`, `<` vs `<=`) on the
trust-critical thresholds: risk gate cutoffs, token TTL expiry, quota exhaustion, and the
authorize risk ceiling. These are exactly the boundaries an attacker would probe.
"""

from __future__ import annotations

import pytest

from keel.kernel import (
    ExecutionContext,
    GateOutcome,
    GateRequest,
    Kernel,
    KernelConfig,
    ManualClock,
    RateLimiter,
    RiskGate,
    RiskSignal,
    TokenAuthority,
)


# --- RiskGate thresholds (deny_at=0.95, escalate_at=0.8) ---------------------

def test_risk_gate_exact_boundaries():
    g = RiskGate(deny_at=0.95, escalate_at=0.8)

    def out(risk):
        return g.evaluate(GateRequest("e", "w", resource="x", risk=risk, requires_token=False),
                          killed=False, quota_zeroed=False)

    assert out(0.95).outcome is GateOutcome.DENY        # >= deny_at
    assert out(0.9499).outcome is GateOutcome.ESCALATE  # below deny, >= escalate
    assert out(0.80).outcome is GateOutcome.ESCALATE    # exactly escalate_at
    assert out(0.7999) is None or out(0.7999).outcome is GateOutcome.ALLOW  # below escalate -> allow


# --- TokenAuthority TTL boundary --------------------------------------------

def test_token_ttl_exact_boundary():
    # Updated in REVIEW_TCB_CRYPTO: expiry check changed from > to >= so that tokens
    # expire AT ttl_sec elapsed (not one epsilon after).  Exact boundary is now expired.
    clock = ManualClock()
    auth = TokenAuthority(clock=clock, ttl_sec=100)
    tok = auth.issue(ExecutionContext("e", "w", "s"))
    clock.advance(100)                            # now - issued == ttl_sec exactly
    assert not auth.validate(tok.token_id, "s")  # expired AT boundary (>= check)
    clock.advance(1)                              # now strictly past the TTL
    assert not auth.validate(tok.token_id, "s")


# --- quota exhaustion boundary ----------------------------------------------

def test_quota_exact_boundary():
    auth = TokenAuthority(quota=1)
    tok = auth.issue(ExecutionContext("e", "w", "s"))
    assert auth.consume(tok.token_id, "s")       # quota 1 -> 0
    assert not auth.consume(tok.token_id, "s")   # quota 0 -> refused


def test_consume_amount_cannot_exceed_quota():
    auth = TokenAuthority(quota=3)
    tok = auth.issue(ExecutionContext("e", "w", "s"))
    assert not auth.consume(tok.token_id, "s", amount=4)   # 4 > 3 -> refused, no deduction
    assert auth.consume(tok.token_id, "s", amount=3)       # exactly 3 -> ok
    assert not auth.consume(tok.token_id, "s", amount=1)   # now empty


# --- authorize risk ceiling (max_risk_for_token=0.95) -----------------------

def test_authorize_risk_ceiling_boundary():
    k = Kernel(config=KernelConfig(max_risk_for_token=0.95))
    assert k.authorize(ExecutionContext("e", "w", "s", risk_snapshot=0.95)) is not None  # == is allowed
    assert k.authorize(ExecutionContext("e", "w", "s", risk_snapshot=0.95001)) is None   # > is denied


# --- aggregate_risk weighting & bounds --------------------------------------

def test_aggregate_risk_empty_is_zero():
    assert Kernel().aggregate_risk([]) == 0.0


def test_aggregate_risk_trusted_weighted_higher():
    k = Kernel(config=KernelConfig(trusted_signal_weight=1.5, untrusted_signal_weight=0.7))
    only_untrusted = k.aggregate_risk([RiskSignal("u", 1.0, "x", trusted=False)])
    assert only_untrusted == 1.0  # single signal normalizes to its own score
    # SECURITY (TCB red-team): a maxed TRUSTED alarm must NOT be diluted by untrusted noise — the
    # trusted signal is a FLOOR, so adding a low untrusted signal cannot pull the risk down. (Previously
    # the weighted mean diluted 1.0 to ~0.68, which an attacker exploited by flooding low/negative
    # untrusted signals to push a real alarm below the deny threshold.)
    mixed = k.aggregate_risk([
        RiskSignal("t", 1.0, "x", trusted=True),
        RiskSignal("u", 0.0, "y", trusted=False),
    ])
    assert mixed == 1.0
    # untrusted CAN still RAISE risk above the trusted level — it only ever adds, never subtracts.
    raised = k.aggregate_risk([
        RiskSignal("t", 0.3, "x", trusted=True),
        RiskSignal("u", 0.9, "y", trusted=False),
    ])
    assert raised > 0.3


def test_aggregate_risk_clamped_to_unit_interval():
    k = Kernel()
    r = k.aggregate_risk([RiskSignal("a", 5.0, "x", trusted=True)])  # absurd score
    assert 0.0 <= r <= 1.0


# --- KernelConfig / RateLimiter construction guards (round6: NaN/Inf fail-open) ---
# authorize()'s _is_non_finite guard (kernel.py ~464-497) only screens the CALLER-supplied
# risk_snapshot/quota/ttl_sec args; it explicitly disclaims the CONFIG object itself ("a
# non-finite max_risk_for_token CONFIG are SEPARATE classes, not swept here"). A NaN/+Inf
# KernelConfig field defeats the `>`/`>=`/`<` comparison it should trip (fail-open): risk
# ceiling, quota deduction, TTL expiry, and rate limiting all silently stop enforcing.

def test_kernel_config_rejects_nan_max_risk_for_token():
    with pytest.raises(ValueError):
        KernelConfig(max_risk_for_token=float("nan"))


def test_kernel_config_rejects_nan_token_quota():
    with pytest.raises(ValueError):
        KernelConfig(token_quota=float("nan"))


def test_kernel_config_rejects_nan_token_ttl_sec():
    with pytest.raises(ValueError):
        KernelConfig(token_ttl_sec=float("nan"))


def test_kernel_config_rejects_nan_rate_limit_per_minute():
    with pytest.raises(ValueError):
        KernelConfig(rate_limit_per_minute=float("nan"))


def test_kernel_config_rejects_inf_fields():
    with pytest.raises(ValueError):
        KernelConfig(max_risk_for_token=float("inf"))
    with pytest.raises(ValueError):
        KernelConfig(max_risk_for_token=float("-inf"))
    with pytest.raises(ValueError):
        KernelConfig(token_quota=float("inf"))
    with pytest.raises(ValueError):
        KernelConfig(token_ttl_sec=float("inf"))
    with pytest.raises(ValueError):
        KernelConfig(rate_limit_per_minute=float("inf"))


def test_kernel_config_rejects_non_positive_token_ttl_sec():
    with pytest.raises(ValueError):
        KernelConfig(token_ttl_sec=0)
    with pytest.raises(ValueError):
        KernelConfig(token_ttl_sec=-1)


def test_kernel_config_defaults_construct():
    cfg = KernelConfig()
    assert cfg.token_quota == 100
    assert cfg.token_ttl_sec == 300
    assert cfg.rate_limit_per_minute == 120
    assert cfg.max_risk_for_token == 0.95


def test_kernel_config_zero_quota_and_rate_allowed():
    # 0 is a legal "deny everything" ceiling — must NOT be rejected as if it were negative/NaN.
    q = KernelConfig(token_quota=0)
    assert q.token_quota == 0
    r = KernelConfig(rate_limit_per_minute=0)
    assert r.rate_limit_per_minute == 0


# --- TokenAuthority construction / issue guards (round14: NaN/Inf fail-open) ---
# Sibling of the KernelConfig block above (same bug CLASS, different chokepoint):
# KernelConfig guards the Kernel-wired default; these guard the lower TokenAuthority
# issue()/__init__ primitive against a caller that bypasses Kernel.authorize() entirely.

def test_token_authority_construct_rejects_nan_quota():
    with pytest.raises(ValueError):
        TokenAuthority(secret=b"x" * 32, quota=float("nan"))


def test_token_authority_construct_rejects_inf_quota():
    with pytest.raises(ValueError):
        TokenAuthority(secret=b"x" * 32, quota=float("inf"))


def test_token_authority_construct_rejects_nonfinite_ttl_sec():
    with pytest.raises(ValueError):
        TokenAuthority(secret=b"x" * 32, ttl_sec=float("nan"))
    with pytest.raises(ValueError):
        TokenAuthority(secret=b"x" * 32, ttl_sec=float("inf"))


def test_token_authority_issue_rejects_nonfinite_quota_override():
    ta = TokenAuthority(secret=b"x" * 32)
    ctx = ExecutionContext(
        episode_id="e1", agent_id="a1", scope="s1",
        action="", args_digest="", risk_snapshot=0.0,
    )
    with pytest.raises(ValueError):
        ta.issue(ctx, quota=float("nan"))
    with pytest.raises(ValueError):
        ta.issue(ctx, quota=float("inf"))


def test_token_authority_issue_rejects_nonfinite_ttl_override():
    ta = TokenAuthority(secret=b"x" * 32)
    ctx = ExecutionContext(
        episode_id="e1", agent_id="a1", scope="s1",
        action="", args_digest="", risk_snapshot=0.0,
    )
    with pytest.raises(ValueError):
        ta.issue(ctx, ttl_sec=float("nan"))
    with pytest.raises(ValueError):
        ta.issue(ctx, ttl_sec=float("inf"))


def test_token_authority_issue_finite_override_still_mints():
    ta = TokenAuthority(secret=b"x" * 32)
    ctx = ExecutionContext(
        episode_id="e1", agent_id="a1", scope="s1",
        action="", args_digest="", risk_snapshot=0.0,
    )
    token = ta.issue(ctx, quota=50, ttl_sec=10)
    assert token is not None
    assert token.quota == 50


def test_rate_limiter_rejects_nan_max_per_minute():
    with pytest.raises(ValueError):
        RateLimiter(float("nan"))


def test_rate_limiter_rejects_inf_max_per_minute():
    with pytest.raises(ValueError):
        RateLimiter(float("inf"))


def test_rate_limiter_zero_rate_denies_immediately():
    rl = RateLimiter(0)
    assert rl.allow() is False
