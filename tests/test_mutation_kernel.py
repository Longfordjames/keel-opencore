"""Mutation-killing tests for the kernel TCB.

These tests target specific code points in tokens.py, policy.py, and kernel.py
where a mutation tester would flip a comparison operator, boolean connective, or
threshold constant and produce a security-violating mutant that the existing suite
does NOT kill. Each test below is designed to fail under exactly one of those
mutations while passing against the real code.

Survivors found (all confirmed by manual analysis + simulation):

  S1  tokens.py:42   RateLimiter window eviction: `>= 60.0` → `> 60.0`
      An event at exactly 60 s old must be evicted so the slot re-opens.
      Mutant `> 60.0` leaves the stale event in the deque and over-counts, denying
      an allow that should succeed.

  S2  tokens.py:44   RateLimiter max check: `>= self._max` → `> self._max`
      When the window already holds exactly `max` events the next call must be
      refused. Mutant `> self._max` allows one extra event past the cap.

  S3  tokens.py:134  Consume zero-amount guard: `amount <= 0` → `amount < 0`
      `consume(amount=0)` must be refused — it deducts nothing yet still returns
      True under the mutant, silently "authorising" a no-op that bypasses the
      quota invariant (and is indistinguishable from a real consume in the audit).

  S4  policy.py:48   KillSwitchGate boolean: `killed or quota_zeroed` → `killed and quota_zeroed`
      When `quota_zeroed=True` but `killed=False` (quota-zero state reached without
      a preceding freeze trigger), the gate must still DENY. The mutant requires
      BOTH flags to be set, leaving the quota-zero-only path open.

  S5  kernel.py:172  aggregate_risk lower clamp: `max(0.0, min(1.0, ...))` → `min(1.0, ...)`
      A signal with a negative score (attacker-supplied or sensor glitch) produces
      a negative weighted average. Without `max(0.0, ...)` the result propagates as
      a negative risk value, letting the authorize gate see sub-zero risk where it
      expects [0, 1], and causing any downstream > threshold comparison to trivially
      pass for arbitrarily negative values.

No existing test exercises these exact inputs.  The tests below each prove the
boundary with the minimal targeted assertion.
"""

from __future__ import annotations

import pytest

from keel.kernel import (
    ExecutionContext,
    Kernel,
    KernelConfig,
    KillLevel,
    KillSwitch,
    ManualClock,
    RateLimiter,
    RiskSignal,
    TokenAuthority,
)
from keel.kernel.policy import GateChain, KillSwitchGate
from keel.kernel.types import GateOutcome, GateRequest


# ---------------------------------------------------------------------------
# S1 — RateLimiter window eviction boundary (>= 60.0  vs  > 60.0)
# ---------------------------------------------------------------------------

def test_s1_ratelimiter_event_exactly_60s_old_is_evicted():
    """An event aged exactly 60 s must be evicted so the slot re-opens.

    Mutation being killed: `now - self._events[0] >= 60.0` → `> 60.0`.
    Under the mutant, the event at age 60.0 is NOT evicted (60.0 > 60.0 is False),
    so the window still appears full and the call that should be allowed is refused.

    The test uses a 1-slot limiter so the distinction is unambiguous.
    """
    clock = ManualClock(start=0.0)
    rl = RateLimiter(max_per_minute=1, clock=clock)

    # Consume the one slot at t=0.
    assert rl.allow() is True, "First call should be allowed"

    # At t=59 the event is still 59 s old — must still be refused.
    clock.advance(59.0)
    assert rl.allow() is False, "At t=59 the window is full; must refuse"

    # At t=60 the event is exactly 60 s old: `now - events[0] == 60.0 >= 60.0`
    # → evict it → window is empty → must be allowed.
    # Mutant (> 60.0): 60.0 > 60.0 = False → NOT evicted → still refused.
    clock.advance(1.0)  # now t=60.0
    assert rl.allow() is True, (
        "Event aged exactly 60 s must be evicted (>= boundary); "
        "mutant '> 60.0' would incorrectly refuse this call"
    )


def test_s1_ratelimiter_event_at_60s_is_gone_not_59():
    """Cross-check: at t=59.999 the event is NOT yet 60 s old — must still refuse."""
    clock = ManualClock(start=0.0)
    rl = RateLimiter(max_per_minute=1, clock=clock)
    assert rl.allow() is True
    clock.advance(59.999)
    assert rl.allow() is False, "Event not yet 60 s old; window must remain full"


# ---------------------------------------------------------------------------
# S2 — RateLimiter max-count boundary (>= self._max  vs  > self._max)
# ---------------------------------------------------------------------------

def test_s2_ratelimiter_call_at_exactly_max_is_refused():
    """When the window already contains exactly `max` events the next call must fail.

    Mutation being killed: `len(self._events) >= self._max` → `> self._max`.
    Under the mutant `len == max` is NOT ≥ max (False), so one extra call sneaks
    through — the cap is effectively `max + 1`.
    """
    clock = ManualClock(start=0.0)
    max_calls = 3
    rl = RateLimiter(max_per_minute=max_calls, clock=clock)

    # Fill to exactly the limit.
    for i in range(max_calls):
        assert rl.allow() is True, f"Call {i + 1}/{max_calls} should be within cap"

    # The very next call exceeds the cap. `len == max` must be `>= max` → refuse.
    # Mutant `> self._max`: 3 > 3 = False → allows a 4th event → BUG.
    assert rl.allow() is False, (
        f"Call {max_calls + 1} must be refused; "
        "mutant '> self._max' would incorrectly allow it"
    )


def test_s2_ratelimiter_max_1_second_call_refused():
    """Edge case: max_per_minute=1; the second call in the same window must fail."""
    clock = ManualClock(start=0.0)
    rl = RateLimiter(max_per_minute=1, clock=clock)
    assert rl.allow() is True
    clock.advance(0.001)  # still well inside the 60-s window
    # Mutant would allow this (1 > 1 is False → 'pass').
    assert rl.allow() is False, "Second call in same window with max=1 must be refused"


# ---------------------------------------------------------------------------
# S3 — consume() zero-amount guard (amount <= 0  vs  amount < 0)
# ---------------------------------------------------------------------------

def test_s3_consume_zero_amount_returns_false():
    """Consuming zero units must be refused.

    Mutation being killed: `if amount <= 0` → `if amount < 0`.
    Under the mutant `amount=0` passes the guard (0 < 0 = False), then
    `token.quota < amount` is False (quota > 0), so the function returns True
    and records a spurious 'successful consume' with no actual deduction.
    This breaks the audit-trail meaning of a consume: a no-op that counts as
    an authorisation is a logical amplification.
    """
    auth = TokenAuthority(quota=10)
    tok = auth.issue(ExecutionContext("ep", "w", "s"))

    result = auth.consume(tok.token_id, "s", amount=0)
    assert result is False, (
        "consume(amount=0) must return False; "
        "mutant 'amount < 0' would return True"
    )
    # Quota must be completely unchanged.
    assert auth.remaining_quota(tok.token_id) == 10, (
        "Zero-amount consume must not deduct from quota"
    )


def test_s3_consume_zero_amount_via_kernel():
    """Same guarantee holds through the Kernel.consume() facade."""
    k = Kernel()
    tok = k.authorize(ExecutionContext("ep", "w", "s"))
    assert tok is not None
    initial_quota = k.tokens.remaining_quota(tok.token_id)

    result = k.consume(tok, "s", amount=0)
    assert result is False
    assert k.tokens.remaining_quota(tok.token_id) == initial_quota


def test_s3_negative_amount_also_refused():
    """Negative amounts continue to be refused (regression guard for C1).

    This ensures the fix for C1 (negative-amount amplification) is preserved
    while the zero-amount guard is separately required.
    """
    auth = TokenAuthority(quota=10)
    tok = auth.issue(ExecutionContext("ep", "w", "s"))
    assert auth.consume(tok.token_id, "s", amount=-5) is False
    assert auth.remaining_quota(tok.token_id) == 10


def test_s3b_remaining_quota_reports_authoritative_shadow_not_mutable_token_quota():
    """`remaining_quota` must report the AUTHORITATIVE `_remaining` shadow, NOT the advisory
    holder-mutable `token.quota` field.

    Deep-pass #21 sim-user (ops) finding, GROUNDED live: reading `token.quota` let a caller who
    mutates that field make the read-only budget introspection DIVERGE from the ledger (over- OR
    under-report headroom). This is a CONSISTENCY / single-source-of-truth guard, NOT a security
    boundary and NOT a fail-open guard — the SPEND path is already `_remaining`-bounded (it (a)
    invalidates an upward `token.quota` mutation ABOVE the issued ceiling and (b) bounds spends by
    `_remaining`), so enforcement is unaffected; this pins the *introspection* accessor to the same
    authoritative source `_valid_unlocked` already uses. In the honest (non-tampering) path, for a LIVE
    token, `token.quota` == `_remaining`, so the accessor is unchanged for every NON-MUTATING live
    caller (the revoked-token contract is pinned separately in
    `test_s3b_remaining_quota_reports_zero_for_a_revoked_token`).
    """
    auth = TokenAuthority(quota=5)
    tok = auth.issue(ExecutionContext("ep", "w", "s"))
    assert auth.consume(tok.token_id, "s", amount=2) is True
    assert auth.remaining_quota(tok.token_id) == 3           # honest path: 5 - 2

    # STILL-VALID reset-to-ceiling — the cleanest introspection lie: the holder resets the advisory field
    # back to the ISSUED ceiling (== orig_quota=5, NOT above it), so the `token.quota > orig_quota`
    # tamper-tripwire does NOT fire and the token stays FULLY VALID (unlike the above-ceiling case below).
    # The OLD accessor returned the inflated ceiling 5 while only 3 truly remain; introspection must report
    # authoritative 3. (Read-only assertion here — a spend would deduct `_remaining` and desync the below
    # block; the FULLY-VALID + bounded-spend claims are pinned separately on a fresh token further down.)
    tok.quota = 5                                            # == orig_quota; token NOT invalidated
    assert auth.remaining_quota(tok.token_id) == 3, (
        "reset-to-ceiling (still-valid) must report authoritative _remaining, not the inflated ceiling"
    )

    # Holder mutates the advisory field UPWARD (above the issued ceiling) — introspection must NOT inflate.
    tok.quota = 9999
    assert auth.remaining_quota(tok.token_id) == 3, (
        "remaining_quota must read the authoritative _remaining shadow, not the mutated token.quota"
    )
    # And enforcement is independently unaffected: the above-ceiling mutation buys NO extra spends
    # (the amplified token is invalidated, so every subsequent spend is refused).
    assert not any(auth.consume(tok.token_id, "s", amount=1) for _ in range(10))
    assert auth.remaining_quota(tok.token_id) == 3           # still authoritative after refused spends

    # Holder mutates the advisory field DOWNWARD — introspection must NOT under-report either.
    tok.quota = 0
    assert auth.remaining_quota(tok.token_id) == 3

    # Unknown token id -> 0 (contract unchanged).
    assert auth.remaining_quota("no-such-token") == 0

    # A reset-to-ceiling token stays FULLY VALID and its further spends are BOUNDED BY `_remaining` (the
    # ceiling inflation buys NO extra spends) — pinned on a FRESH token so the spends do not desync the
    # reads above. This closes the gap between the comment's "stays FULLY VALID / bounded by _remaining=3"
    # claim and what the accessor-only asserts above actually exercise.
    # HONEST SCOPE for this fresh-token block: the `validate()`/spend-vector asserts pin ENFORCEMENT,
    # which was already `_remaining`-bounded — so they PASS on the pre-patch accessor too and do NOT
    # distinguish old-vs-new. Of the two `remaining_quota(...)` asserts below, ONLY the `== 3` (after the
    # reset-to-ceiling `tok2.quota=5`) is old-vs-new-distinguishing — OLD would read the inflated 5, NEW the
    # authoritative 3. The `== 0` after exhaustion is BASELINE-PASSING, NOT distinguishing: `consume`
    # re-syncs `token.quota` down to 0 on the last successful spend (`token.quota = _remaining`), so the
    # pre-patch `token.quota` accessor reads 0 there too — it is kept only to pin that the accessor tracks
    # the ledger to exhaustion. The enforcement asserts (validate / spend-vector) likewise do NOT
    # distinguish (they only pin the already-`_remaining`-bounded enforcement); together with the `== 3`
    # read above they show introspection agrees with enforcement FOR THIS live reset-to-ceiling case — NOT
    # a general identity (the accessor's own scope allows book `> 0` when a spend would refuse).
    auth2 = TokenAuthority(quota=5)
    tok2 = auth2.issue(ExecutionContext("ep", "w", "s"))
    assert auth2.consume(tok2.token_id, "s", amount=2) is True   # _remaining -> 3
    tok2.quota = 5                                               # reset-to-ceiling (== orig, not > orig)
    assert auth2.validate(tok2.token_id, "s") is True            # (baseline-passing) stays FULLY VALID
    assert auth2.remaining_quota(tok2.token_id) == 3            # OLD-vs-NEW: accessor authoritative, not inflated 5
    spends = [auth2.consume(tok2.token_id, "s", amount=1) for _ in range(6)]
    assert spends == [True, True, True, False, False, False], (   # (baseline-passing) enforcement bound
        "reset-to-ceiling buys NO extra spends: bounded by _remaining=3, not the inflated ceiling 5"
    )
    assert auth2.remaining_quota(tok2.token_id) == 0            # baseline-passing (consume re-synced token.quota->0): pins accessor tracks ledger to exhaustion


def test_s3b_remaining_quota_reports_zero_for_a_revoked_token():
    """A revoked/purged token must report 0 headroom, NOT a stale pre-revoke quota.

    Regression guard (deep-pass #21): `revoke_all()` (QUOTA_ZERO kill) clears `_tokens` but does NOT clear
    `_remaining`, whose keys therefore currently outlive `_tokens` (the existing design treats that as safe
    because `_remaining` is unreachable once `_tokens` is empty — see test_kernel_containment_regression). So
    `remaining_quota` must gate on liveness (`token_id in _tokens`) BEFORE reading `_remaining`; an
    unconditional `_remaining` read would report the dead token's stale headroom, an introspection divergence
    an honest ops dashboard would trust after a kill. (If `revoke_all` is ever changed to clear `_remaining`
    too, this precondition and the gate both become moot — this test documents current behavior, not an
    invariant to enshrine.)

    HONEST SCOPE: this guard PASSES on the pre-patch baseline too (old `self._tokens.get(id)` already
    returns None->0 after `revoke_all()`),
    so it does NOT distinguish old-vs-new like the two mutation tests do. It pins the ADJACENT invariant
    the shadow-fix could have broken — an unconditional `return self._remaining.get(id, 0)` with NO
    liveness gate (which WOULD leak the dead token's stale value); that no-gate mutant fails here.
    """
    auth = TokenAuthority(quota=5)
    tok = auth.issue(ExecutionContext("ep", "w", "s"))
    assert auth.consume(tok.token_id, "s", amount=2) is True
    assert auth.remaining_quota(tok.token_id) == 3           # live: authoritative remaining
    assert tok.token_id in auth._remaining                   # (precondition of the regression)

    auth.revoke_all()                                         # QUOTA_ZERO: clears _tokens, NOT _remaining
    assert tok.token_id not in auth._tokens
    # NOTE: we do NOT assert `tok.token_id in auth._remaining` here — that would CI-pin revoke_all's
    # current non-clearing of `_remaining` as a permanent invariant, which we explicitly said we do not
    # enshrine. The `== 0` assert below already catches the no-gate mutant (`return _remaining.get(id,0)`
    # with no liveness gate would return the stale book here). If `revoke_all` is changed to clear
    # `_remaining`, the no-gate concern disappears and this test still passes unchanged.
    assert auth.remaining_quota(tok.token_id) == 0, (
        "a revoked token must report 0 headroom, not the stale _remaining value"
    )
    # restore() only clears the revoked flag; _tokens stays empty -> still 0.
    auth.restore()
    assert auth.remaining_quota(tok.token_id) == 0


def test_s3b_capability_remaining_is_mutation_proof():
    """The worker-facing `Capability.remaining` introspection surface inherits the same
    READ-CONSISTENCY guarantee (a single-source-of-truth alignment of the READ — NOT a
    security/enforcement guarantee; the test-name "mutation_proof" scopes only this read):
    it reads `remaining_quota`, so a `token.quota` mutation (upward, reset-to-ceiling, or downward)
    cannot make a worker's own `cap.remaining` readout disagree with the authoritative `_remaining`
    LEDGER (the book shadow enforcement bounds spends by — NOT an admissibility predicate: an
    invalid/expired token may still show book > 0). Scope: this is the worker-local capability view; a
    holder that can mutate `token.quota` shares the object in-process, so this is consistency, not a
    security boundary."""
    from keel.workers.base import Capability

    k = Kernel()
    tok = k.authorize(ExecutionContext("ep2", "a", "s2"), quota=4)
    assert tok is not None
    cap = Capability(k, tok, "s2")
    assert cap.spend(1) is True
    assert cap.remaining == 3
    tok.quota = 12345                                        # holder mutates the advisory field UPWARD
    assert cap.remaining == 3, "Capability.remaining must report the authoritative _remaining shadow"
    tok.quota = 4                                            # reset-to-ceiling (== orig quota=4, not > orig)
    assert cap.remaining == 3, "reset-to-ceiling (inflated to ceiling 4) must still report authoritative 3"
    tok.quota = 0                                            # DOWNWARD mutation
    assert cap.remaining == 3, "downward mutation must not under-report either"

    # Ops scenario: after a QUOTA_ZERO kill (revoke_all) the token is dead — a holder reading
    # cap.remaining must see 0, NOT stale headroom. HONEST SCOPE: this revoke->0 half PASSES on the
    # pre-patch accessor too (old `_tokens.get(id)`->None->0); it pins the no-gate `_remaining` mutant
    # (which WOULD leak the stale book here), not old-vs-new. The three `tok.quota`-mutation asserts above
    # (12345 / reset-to-ceiling 4 / downward 0, each -> still-3) are ALL old-vs-new-distinguishing: OLD
    # `cap.remaining` would read the mutated field (12345 / 4 / 0 respectively), NEW reads authoritative 3.
    k.trigger_kill(KillLevel.QUOTA_ZERO, "stop")
    assert cap.remaining == 0, "Capability.remaining must report 0 for a revoked token"


# ---------------------------------------------------------------------------
# S4 — KillSwitchGate boolean (killed or quota_zeroed  vs  killed and quota_zeroed)
# ---------------------------------------------------------------------------

def test_s4_killswitchgate_quota_zeroed_alone_denies():
    """KillSwitchGate.evaluate must DENY when quota_zeroed=True even if killed=False (synthetic booleans).

    Mutation being killed: dropping the standalone quota-zero DENY branch. With early returns and the
    both-flags case checked first, `if quota_zeroed` is a distinct branch; a mutant that removes it lets
    `killed=False, quota_zeroed=True` fall through to the `killed` check (False) and return None (pass) —
    letting the request past the kill gate. This asserts only the gate's DENY decision; the one-gate
    GateChain.evaluate path (synthetic flags) is pinned by test_s4_gatechain_quota_zeroed_short_circuits,
    and token revocation by the Kernel enforcer is a separate concern (not exercised here).
    """
    gate = KillSwitchGate()
    req = GateRequest(
        episode_id="ep", agent_id="w", resource="tool.exec",
        has_token=True, requires_token=False,  # token present; want pure kill-gate signal
    )

    # killed=False, quota_zeroed=True → must DENY
    decision = gate.evaluate(req, killed=False, quota_zeroed=True)
    assert decision is not None, (
        "KillSwitchGate must return a decision (not pass-through) when quota_zeroed"
    )
    assert decision.outcome is GateOutcome.DENY, (
        "quota_zeroed=True alone must produce DENY; "
        "mutant 'killed and quota_zeroed' would return None (pass)"
    )
    assert decision.gate == "kill_switch"


def test_s4_killswitchgate_neither_flag_passes():
    """Sanity: with both flags False the gate must pass (return None)."""
    gate = KillSwitchGate()
    req = GateRequest("ep", "w", resource="x", has_token=True, requires_token=False)
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None


def test_s4_killswitchgate_killed_alone_also_denies():
    """Regression: the killed=True branch must still work regardless of the fix."""
    gate = KillSwitchGate()
    req = GateRequest("ep", "w", resource="x", has_token=True, requires_token=False)
    d = gate.evaluate(req, killed=True, quota_zeroed=False)
    assert d is not None and d.outcome is GateOutcome.DENY


def test_s4_gatechain_quota_zeroed_short_circuits():
    """GateChain.evaluate (a one-gate chain, synthetic flags) must deny when only quota_zeroed is set."""
    chain = GateChain([KillSwitchGate()])
    req = GateRequest("ep", "w", resource="x", has_token=True, requires_token=False)
    decision = chain.evaluate(req, killed=False, quota_zeroed=True)
    assert decision.outcome is GateOutcome.DENY


# --- bugs.log #4: distinct containment REASONS (quota-zero vs a manual/graded kill) ----------

def _kill_req():
    return GateRequest("ep", "w", resource="x", has_token=True, requires_token=False)


def test_killswitchgate_quota_zeroed_only_reason_names_quota():
    """A quota-zeroed-without-freeze input (killed=False, quota_zeroed=True — synthetic booleans) makes
    the reason name ONLY the quota fact.

    bugs.log #4: previously `killed OR quota_zeroed` both returned "kill switch active", so a quota-zero
    was indistinguishable from a plain freeze in the denial reason. This (F,T) input is not a state a
    real trigger() writes (it sets both flags monotonically under one lock); it is either a synthetic
    test input or what a consumer transiently observes when its two separate reads of is_frozen and
    quota_zeroed straddle a concurrent >=QUOTA_ZERO trigger. Only the reason string is asserted here.
    """
    gate = KillSwitchGate()
    d = gate.evaluate(_kill_req(), killed=False, quota_zeroed=True)
    assert d is not None and d.outcome is GateOutcome.DENY
    assert d.reason == "quota zeroed"
    assert "kill switch" not in d.reason


def test_killswitchgate_freeze_only_reason_is_kill_switch():
    """A freeze/rollback-class input (killed=True, quota_zeroed=False — synthetic booleans) still reads as the manual/graded kill."""
    gate = KillSwitchGate()
    d = gate.evaluate(_kill_req(), killed=True, quota_zeroed=False)
    assert d is not None and d.outcome is GateOutcome.DENY
    assert d.reason == "kill switch active"


def test_killswitchgate_both_flags_name_both_facts():
    """The (T,T) input — the flag pair a >=QUOTA_ZERO kill leaves in steady state, exercised HERE via
    synthetic booleans (the real-KillSwitch drive is the next test) — names BOTH facts.

    Anti-masking pin: a >=QUOTA_ZERO kill must not be MASKED as a
    mild bare 'quota zeroed', nor the quota-cut hidden behind a bare 'kill switch active'. Both
    substrings must be present, and it must be DISTINCT from the freeze-only reason so an operator
    can still tell a quota-zero apart from a plain freeze. The DENY itself is unchanged.
    """
    gate = KillSwitchGate()
    d = gate.evaluate(_kill_req(), killed=True, quota_zeroed=True)
    assert d is not None and d.outcome is GateOutcome.DENY
    assert "kill switch active" in d.reason and "quota zeroed" in d.reason
    freeze_only = gate.evaluate(_kill_req(), killed=True, quota_zeroed=False)
    assert d.reason != freeze_only.reason


def test_killswitchgate_quota_zero_and_above_reason_keeps_kill_switch_fact_via_real_killswitch():
    """Component-level anti-masking pin driven from the REAL monotonic KillSwitch (KillSwitch.trigger
    -> flags -> gate, not synthetic booleans). Scope: this exercises trigger()->is_frozen/quota_zeroed
    ->KillSwitchGate.evaluate, NOT the full authorize()/GateChain/check() pipeline.

    Each level >= QUOTA_ZERO (QUOTA_ZERO=3 and POWER_OFF=6) sets both _frozen and _quota_zeroed
    (monotone). The gate reason must still surface the kill signal ('kill switch active') — regression
    guard against a future 'quota_zeroed wins' precedence that would collapse such a kill to the milder
    bare 'quota zeroed' and DROP the kill-switch fact. This pins that the kill-switch fact is not dropped
    by a quota-first precedence; it does NOT encode the exact level (3 vs 6) — that lives in kill.events().
    """
    for level in (KillLevel.QUOTA_ZERO, KillLevel.POWER_OFF):
        k = KillSwitch()
        k.trigger(level, "probe")
        d = KillSwitchGate().evaluate(
            _kill_req(), killed=k.is_frozen, quota_zeroed=k.quota_zeroed
        )
        assert d is not None and d.outcome is GateOutcome.DENY
        assert "kill switch active" in d.reason, f"{level.name}: kill signal masked in reason"
        assert "quota zeroed" in d.reason, f"{level.name}: quota-cut absent from reason"


# ---------------------------------------------------------------------------
# S5 — aggregate_risk lower clamp (max(0, min(1, ...))  vs  min(1, ...))
# ---------------------------------------------------------------------------

def test_s5_aggregate_risk_negative_score_clamped_to_zero():
    """A signal with a negative score must produce risk=0.0, not a negative value.

    Mutation being killed: removing `max(0.0, ...)` from the clamp expression,
    leaving only `min(1.0, weighted / total_w)`.
    Under the mutant a trusted signal with score=-1.0 yields
    weighted/total_w = -1.0, min(1.0, -1.0) = -1.0 → risk = -1.0, which:
      * violates the [0, 1] contract that all downstream code assumes,
      * makes any `> threshold` comparison trivially pass for all thresholds
        in [0, 1], effectively disabling every risk gate for this episode.
    """
    k = Kernel()
    r = k.aggregate_risk([RiskSignal("sensor", -1.0, "glitch", trusted=True)])
    assert r == 0.0, (
        f"Negative score must be clamped to 0.0; got {r}. "
        "Mutant without max(0.0,...) would return -1.0"
    )
    assert k.risk_state == 0.0


def test_s5_aggregate_risk_mixed_negative_and_positive_clamped():
    """A negative score is clamped PER SIGNAL (TCB red-team fix), so it cannot drag risk down — it is
    neutralized to 0.0, and a positive untrusted signal still contributes its small share."""
    k = Kernel(config=KernelConfig(
        trusted_signal_weight=1.5, untrusted_signal_weight=0.7
    ))
    # trusted=-2.0 -> clamped per-signal to 0.0 (cannot cancel anything); untrusted=0.1 -> 0.1
    # avg = (0.0*1.5 + 0.1*0.7)/2.2 ≈ 0.032; result = max(max_trusted=0.0, avg) ≈ 0.032
    r = k.aggregate_risk([
        RiskSignal("t", -2.0, "x", trusted=True),
        RiskSignal("u", 0.1, "y", trusted=False),
    ])
    assert 0.0 <= r < 0.1, f"negative clamped per-signal, small positive remains; got {r}"


def test_s5_aggregate_risk_single_negative_untrusted():
    """Lower clamp also fires for untrusted sources with negative score."""
    k = Kernel()
    r = k.aggregate_risk([RiskSignal("u", -0.5, "x", trusted=False)])
    assert r == 0.0


def test_s5_aggregate_risk_upper_clamp_still_works():
    """Confirm the existing upper-clamp (min(1.0,...)) is not disturbed by the lower fix."""
    k = Kernel()
    r = k.aggregate_risk([RiskSignal("a", 5.0, "x", trusted=True)])
    assert r == 1.0, f"Score above 1.0 must be clamped to 1.0; got {r}"


def test_s5_zero_score_signal_is_zero():
    """A score of exactly 0.0 must not be mishandled by either clamp."""
    k = Kernel()
    r = k.aggregate_risk([RiskSignal("z", 0.0, "x", trusted=True)])
    assert r == 0.0


# ---------------------------------------------------------------------------
# Cross-cutting: all survivors together in one integration scenario
# ---------------------------------------------------------------------------

def test_integration_survivors_together():
    """Combine all five survivor scenarios in a single Kernel lifecycle.

    This ensures that fixing one mutant does not mask another.
    """
    clock = ManualClock(start=0.0)
    k = Kernel(
        clock=clock,
        config=KernelConfig(
            token_quota=5,
            token_ttl_sec=300,
            rate_limit_per_minute=1,  # low cap: S2 relevant
        ),
    )

    # --- S3: zero-amount consume is refused ---
    tok = k.authorize(ExecutionContext("ep", "w", "s"))
    assert tok is not None
    assert k.consume(tok, "s", amount=0) is False
    assert k.tokens.remaining_quota(tok.token_id) == 5  # unchanged

    # --- S4: quota_zeroed without frozen denies via check() ---
    # Directly set the kill state to quota_zeroed only (bypassing trigger_kill
    # which would also set is_frozen).  This is the state the gate must handle.
    k.kill._quota_zeroed = True
    req = GateRequest("ep", "w", resource="x", has_token=True, requires_token=False)
    d = k.policy.evaluate(req, killed=False, quota_zeroed=True)
    assert d.outcome is GateOutcome.DENY, "Gate chain must deny on quota_zeroed alone"
    k.kill._quota_zeroed = False  # restore for remaining checks

    # --- S5: negative risk score clamped to 0.0 ---
    r = k.aggregate_risk([RiskSignal("s", -99.0, "x", trusted=True)])
    assert r == 0.0

    # --- S1: RateLimiter at exactly 60 s boundary ---
    rl = RateLimiter(max_per_minute=1, clock=clock)
    rl.allow()            # consume the one slot at current time
    clock.advance(60.0)   # advance exactly 60 s
    assert rl.allow() is True, "S1: slot at exactly 60 s must be freed"

    # --- S2: second call when max=1 is already filled ---
    rl2 = RateLimiter(max_per_minute=1, clock=clock)
    assert rl2.allow() is True
    assert rl2.allow() is False, "S2: second call within window must be refused"
