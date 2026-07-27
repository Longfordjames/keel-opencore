"""Property-based kernel invariant tests (Hypothesis).

The kernel is the trusted core: if these invariants can be falsified by *any* random
sequence of operations, nothing layered above it is safe. Where the example-based
tests in ``test_kernel.py`` check fixed scenarios, these assert the invariants hold
under randomized quotas, TTLs, consume counts, kill interleavings, and audit payloads.

Time is driven by ``ManualClock`` so TTL/expiry is deterministic and never flaky.
"""

from __future__ import annotations

import copy

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from keel.kernel import (
    ExecutionContext,
    Kernel,
    KernelConfig,
    KillLevel,
    ManualClock,
    RiskSignal,
)

# Bound every property as the deliverable asks (~50 examples) and silence the
# function-scoped-fixture health check since we build kernels by hand, not via fixtures.
COMMON = settings(max_examples=50, deadline=None,
                  suppress_health_check=[HealthCheck.function_scoped_fixture])

# A rate limit high enough that randomized authorize() bursts never trip the sliding
# window (default is 120/min, which a property loop can exceed). We isolate the quota /
# TTL / kill invariants from the *separate* rate-limit concern by lifting it.
_NO_RATE_LIMIT = 10_000


def _kernel(clock: ManualClock, *, quota: int = 100, ttl_sec: int = 300) -> Kernel:
    return Kernel(
        secret=b"k" * 32,
        clock=clock,
        config=KernelConfig(
            token_quota=quota,
            token_ttl_sec=ttl_sec,
            rate_limit_per_minute=_NO_RATE_LIMIT,
            # never let the risk gate spuriously refuse a token in these tests
            max_risk_for_token=1.0,
        ),
    )


# --- quota invariant ----------------------------------------------------------

@COMMON
@given(
    quota=st.integers(min_value=1, max_value=50),
    ttl=st.integers(min_value=10, max_value=10_000),
    attempts=st.integers(min_value=0, max_value=120),
    amount=st.integers(min_value=1, max_value=5),
)
def test_token_never_exceeds_quota(quota: int, ttl: int, attempts: int, amount: int) -> None:
    """A token never lets you consume more than its quota.

    Over any number of consume() attempts (each deducting `amount`), the total
    successfully-deducted units must be <= quota, and once below `amount` no further
    consume of that size can succeed.
    """
    clock = ManualClock()
    k = _kernel(clock, quota=quota, ttl_sec=ttl)
    tok = k.authorize(ExecutionContext("ep", "w", "src/**"))
    assert tok is not None

    consumed = 0
    for _ in range(attempts):
        if k.consume(tok, "src/**", amount=amount):
            consumed += amount
        # invariant after every step: never over quota
        assert consumed <= quota
    # we can never have spent more than the quota allowed
    assert consumed <= quota
    # the remaining quota on the token mirrors what we spent and is never negative
    assert tok.quota == quota - consumed
    assert tok.quota >= 0


@COMMON
@given(
    quota=st.integers(min_value=1, max_value=50),
    ttl=st.integers(min_value=10, max_value=1_000),
    pre=st.integers(min_value=0, max_value=20),
)
def test_consume_after_ttl_always_fails(quota: int, ttl: int, pre: int) -> None:
    """Consuming after the TTL elapses always fails, regardless of remaining quota."""
    clock = ManualClock()
    k = _kernel(clock, quota=quota, ttl_sec=ttl)
    tok = k.authorize(ExecutionContext("ep", "w", "src/**"))
    assert tok is not None

    # spend a bounded, valid number of units before expiry (still within quota+ttl)
    for _ in range(min(pre, quota)):
        k.consume(tok, "src/**")

    # advance strictly past the TTL: the live ManualClock makes expiry deterministic
    clock.advance(ttl + 1)
    # no matter how much quota is left, an expired token can never be consumed
    for _ in range(5):
        assert k.consume(tok, "src/**") is False


# --- kill invariant -----------------------------------------------------------

@COMMON
@given(
    ops=st.lists(
        st.sampled_from(["authorize", "consume", "kill"]),
        min_size=1,
        max_size=40,
    ),
)
def test_quota_zero_kill_freezes_all_tokens(ops: list[str]) -> None:
    """After any QUOTA_ZERO (or higher) kill, NO subsequent consume() on ANY
    previously-issued token succeeds — even tokens minted before the kill."""
    clock = ManualClock()
    k = _kernel(clock, quota=100, ttl_sec=10_000)
    tokens: list = []
    killed = False

    for op in ops:
        if op == "authorize":
            tok = k.authorize(ExecutionContext("ep", "w", "src/**"))
            # before a kill, authorize must succeed; after, it must refuse
            if killed:
                assert tok is None
            else:
                assert tok is not None
                tokens.append(tok)
        elif op == "consume":
            for tok in tokens:
                ok = k.consume(tok, "src/**")
                if killed:
                    # the central invariant: nothing spendable post-kill
                    assert ok is False
        elif op == "kill":
            k.trigger_kill(KillLevel.QUOTA_ZERO, "breach")
            killed = True
            # immediately: every outstanding token is dead
            for tok in tokens:
                assert k.consume(tok, "src/**") is False

    # final sweep: if a kill ever happened, all tokens (any scope) remain unspendable
    if killed:
        for tok in tokens:
            assert k.consume(tok, "src/**") is False
            assert k.consume(tok, "any/scope") is False
    # the audit chain survives the whole interleaving intact
    assert k.verify() is True


# --- audit-chain invariant ----------------------------------------------------

_payloads = st.dictionaries(
    keys=st.text(min_size=0, max_size=12),
    values=st.one_of(
        st.text(max_size=20),
        st.integers(min_value=-1_000_000, max_value=1_000_000),
        st.booleans(),
        st.none(),
    ),
    max_size=5,
)

_record_args = st.tuples(
    st.text(min_size=0, max_size=16),   # episode_id
    st.text(min_size=1, max_size=8),    # actor
    st.text(min_size=1, max_size=16),   # action
    _payloads,                          # payload
)


@COMMON
@given(seq=st.lists(_record_args, min_size=1, max_size=30))
def test_audit_chain_always_verifies(seq: list[tuple]) -> None:
    """For any random sequence of record() calls, verify() is always True: an
    untampered hash chain never self-corrupts."""
    clock = ManualClock()
    k = _kernel(clock)
    for episode_id, actor, action, payload in seq:
        clock.advance(0.5)  # exercise varying timestamps
        k.record(episode_id, actor, action, payload)
    assert k.verify() is True


@COMMON
@given(
    seq=st.lists(_record_args, min_size=1, max_size=20),
    idx=st.integers(min_value=0, max_value=19),
)
def test_audit_payload_tamper_breaks_verify(seq: list[tuple], idx: int) -> None:
    """Tampering with any single record's payload always makes verify() False."""
    clock = ManualClock()
    k = _kernel(clock)
    for episode_id, actor, action, payload in seq:
        clock.advance(0.5)
        k.record(episode_id, actor, action, payload)

    assert k.verify() is True
    records = k.audit.records()  # note: a copy of the list, but records share dict refs

    # pick a record deterministically from the seeded index
    target = k.audit._records[idx % len(k.audit._records)]
    before = copy.deepcopy(target.payload)
    # mutate the payload to a value provably different from whatever was there
    target.payload = {"__tampered__": object().__hash__()}
    assert target.payload != before

    assert k.verify() is False


# --- risk aggregation invariant ----------------------------------------------

_signals = st.lists(
    st.builds(
        RiskSignal,
        source=st.text(max_size=8),
        score=st.floats(min_value=0.0, max_value=1.0,
                        allow_nan=False, allow_infinity=False),
        label=st.text(max_size=8),
        trusted=st.booleans(),
    ),
    max_size=20,
)


@COMMON
@given(signals=_signals)
def test_aggregate_risk_in_unit_interval(signals: list[RiskSignal]) -> None:
    """aggregate_risk is always within [0, 1] for any list of risk signals
    (including the empty list)."""
    clock = ManualClock()
    k = _kernel(clock)
    r = k.aggregate_risk(signals)
    assert 0.0 <= r <= 1.0
    # the cached risk_state mirrors the returned value and stays bounded too
    assert 0.0 <= k.risk_state <= 1.0
    assert k.risk_state == r
