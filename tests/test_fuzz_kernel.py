"""Stateful fuzz / property harness that hammers the trusted kernel.

Where ``test_kernel_properties.py`` checks one invariant per ``@given`` body, this file
drives the kernel as a *single stateful object* under long, randomly-interleaved
operation sequences — the way a real adversary or a buggy scheduler would: arbitrary
``authorize / consume / kill / record / aggregate_risk`` orderings, with random scopes,
quotas, risks, TTL advances, and payloads (unicode, control chars, huge ints, nested
structures). After **every** rule the model re-asserts the kernel's load-bearing
invariants. If any random history can falsify one of them, nothing layered above the
kernel is safe.

Invariants asserted (never break, over any interleaving):

  I1  ``kernel.verify()`` is always True — we never tamper a record here, so an
      untampered hash chain must stay internally consistent forever.
  I2  No token ever spends past its quota: total units successfully consumed on a token
      is always <= the quota it was issued with, and the token's residual quota is the
      difference and is never negative.
  I3  No ``Kernel.consume()`` ever succeeds after *any* active kill (FREEZE and up) — on
      *any* token, including ones minted before the kill, and on any scope. A soft kill
      (FREEZE/ROLLBACK) fail-closes the spend path via the ``_kill_active()`` gate; a hard
      kill (QUOTA_ZERO+) *additionally* revokes every live token.
  I4  ``aggregate_risk()`` is always within [0, 1] (and so is the cached ``risk_state``).
  I5  The audit-chain length is monotonic non-decreasing (append-only: it can only grow).

A dedicated non-stateful test (``test_tampering_breaks_verify``) covers the *one*
documented exception to I1: editing a recorded payload must make ``verify()`` False.

Time is driven by ``ManualClock`` so TTL/expiry is deterministic and never flaky.
The rate limiter is lifted out of the way so we exercise the quota / kill / audit
invariants in isolation from the *separate* sliding-window concern.

Run:  see ``docs/FUZZING.md``.
"""

from __future__ import annotations

import copy

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)

from keel.kernel import (
    ExecutionContext,
    Kernel,
    KernelConfig,
    KillLevel,
    ManualClock,
    RiskSignal,
)

# A rate limit high enough that randomized authorize() bursts never trip the sliding
# window — the quota / kill / audit invariants are what we want to stress, not the
# (separately tested) rate limiter.
_NO_RATE_LIMIT = 10_000_000

# A long TTL by default so tokens don't expire unless a rule deliberately advances time
# past it; expiry is exercised explicitly by the ``advance_time`` rule.
_LONG_TTL = 10_000_000

# A few fixed scopes so authorize / consume sometimes match (consume needs scope==token
# scope) and sometimes don't (a mismatched scope must be refused).
_SCOPES = ["src/**", "tests/**", "docs/**", "", "weird/é你好/**"]


# Text spanning the nastier corners of *serializable* unicode: BMP + astral planes and
# C0/C1 control chars, but excluding the lone-surrogate block (U+D800..U+DFFF). Lone
# surrogates are not valid UTF-8 and cannot round-trip through *any* JSON/UTF-8 store, so
# they are outside the realistic payload space the audit chain promises to handle — not a
# kernel invariant. (A real value can never contain one: it can't be serialized to be
# stored in the first place.)
def _safe_text(max_size: int):
    """Unicode (incl. control chars + astral planes) minus lone surrogates."""
    return st.text(
        alphabet=st.characters(min_codepoint=0, max_codepoint=0x2FFFF,
                               exclude_categories=("Cs",)),  # Cs = lone surrogates
        max_size=max_size,
    )


_payload_text = _safe_text(24)

# Payloads deliberately span the corners of JSON-serializable space: empty and unicode +
# control-char keys/values, huge ints (bigger than 64-bit), nesting, and the JSON scalars
# the audit chain must round-trip through ``json.dumps``.
_json_scalar = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(10**40), max_value=10**40),  # huge ints, both signs
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    _payload_text,
)
_payloads = st.recursive(
    _json_scalar,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(keys=_payload_text, values=children, max_size=4),
    ),
    max_leaves=8,
).filter(lambda p: isinstance(p, dict))  # record() takes a dict payload


# RiskSignal.score is a probability — its contract is the unit interval (matching the
# kernel's example-based and property suites). aggregate_risk() upper-clamps to 1.0; we
# feed in-contract [0,1] scores and assert the *output* stays in [0,1] under any mix of
# trusted/untrusted weights and signal counts. (Out-of-contract negative scores are an
# input-validation concern, not a kernel-aggregation invariant; the kernel only guards the
# upper bound, so we don't assert a lower clamp it never promised.)
_risk_signals = st.lists(
    st.builds(
        RiskSignal,
        source=st.text(max_size=8),
        score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        label=st.text(max_size=8),
        trusted=st.booleans(),
    ),
    max_size=12,
)


class KernelFuzzMachine(RuleBasedStateMachine):
    """A stateful model that interleaves kernel operations and checks invariants
    after every step."""

    def __init__(self) -> None:
        super().__init__()
        self.clock = ManualClock()
        self.kernel = Kernel(
            secret=b"fuzz-secret-key-32-bytes-padding!"[:32],
            clock=self.clock,
            config=KernelConfig(
                token_quota=100,
                token_ttl_sec=_LONG_TTL,
                rate_limit_per_minute=_NO_RATE_LIMIT,
                # never let the risk gate spuriously refuse a token here; risk clamping
                # is asserted separately via aggregate_risk.
                max_risk_for_token=1.0,
            ),
        )
        # Two distinct kill MECHANISMS, tracked separately because they differ in what they
        # do to already-minted tokens (both, however, refuse Kernel.consume — see below):
        #   frozen      -> ANY kill (FREEZE+): issuance stops (authorize() refuses) AND the
        #                  kernel spend path fail-closes via _kill_active() (Kernel.consume() refuses).
        #   quota_zeroed -> QUOTA_ZERO+ only: every live token is *additionally* REVOKED
        #                  (revoke_all purges it) — an INDEPENDENT second mechanism. NB this is
        #                  NOT why Kernel.consume refuses under QUOTA_ZERO: _kill_active() already
        #                  fires (is_frozen is set too), short-circuiting BEFORE any token lookup;
        #                  the revocation is what additionally kills the token itself (so it also
        #                  blocks the raw TokenAuthority layer / a now-unknown-token lookup).
        # The distinction is MECHANISM (freeze-gate vs revocation), NOT whether the KERNEL PATH
        # is blocked: post red-team #9, a soft FREEZE also refuses Kernel.consume on already-minted
        # tokens — it does NOT leave them spendable *via the kernel path*. (SCOPE: this fuzz model
        # asserts the Kernel.consume path only. As of deep-pass #24 the raw exported
        # TokenAuthority.consume(kill_check=None) on THIS kernel's authority (self.kernel.tokens) ALSO
        # fail-closes under FREEZE, because the Kernel binds its _kill_active into the authority at
        # construction — see test_caveats.py; a STANDALONE TokenAuthority() with no bound kill_check
        # remains fail-open. So the earlier "#9 residual: raw layer still fail-open" note is stale for
        # a kernel-bound authority; every assertion here is nonetheless scoped to Kernel.consume.)
        self.frozen = False
        self.quota_zeroed = False
        # Per live token: the quota it was issued with, its scope, and how much we have
        # successfully consumed against it so far.
        self.tokens: dict[str, dict] = {}
        # Highest audit length seen, to assert monotonicity.
        self._max_audit_len = 0

    @initialize()
    def _setup(self) -> None:
        # A clean chain still verifies before anything happens.
        assert self.kernel.verify() is True
        self._max_audit_len = len(self.kernel.audit)

    # --- rules: random operations --------------------------------------------

    @rule(
        scope=st.sampled_from(_SCOPES),
        quota=st.integers(min_value=1, max_value=12),
        risk=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        ep=_safe_text(10),
        agent=_safe_text(6),
    )
    def authorize(self, scope: str, quota: int, risk: float, ep: str, agent: str) -> None:
        ctx = ExecutionContext(episode_id=ep, agent_id=agent, scope=scope, risk_snapshot=risk)
        tok = self.kernel.authorize(ctx, quota=quota)
        if self.frozen:
            # I3 corollary: no new capability may be minted once frozen/killed.
            assert tok is None
        else:
            assert tok is not None
            assert tok.quota == quota
            self.tokens[tok.token_id] = {
                "token": tok,
                "issued_quota": quota,
                "scope": scope,
                "consumed": 0,
            }

    @precondition(lambda self: bool(self.tokens))
    @rule(
        data=st.data(),
        amount=st.integers(min_value=1, max_value=4),
        use_right_scope=st.booleans(),
    )
    def consume(self, data, amount: int, use_right_scope: bool) -> None:
        token_id = data.draw(st.sampled_from(sorted(self.tokens)))
        entry = self.tokens[token_id]
        tok = entry["token"]
        scope = entry["scope"] if use_right_scope else data.draw(st.sampled_from(_SCOPES))

        ok = self.kernel.consume(tok, scope, amount=amount)

        if self.frozen:
            # I3: after ANY active kill (soft FREEZE/ROLLBACK or hard QUOTA_ZERO+), the
            # kernel spend path fail-closes via _kill_active() — an already-minted token is
            # never spendable through Kernel.consume after the emergency stop. (`frozen` is a
            # superset of `quota_zeroed`, so this subsumes the hard-kill case and additionally
            # pins the soft-kill case at the operation site.)
            assert ok is False
            return

        if ok:
            # success requires the scope matched and enough quota remained
            assert scope == entry["scope"]
            entry["consumed"] += amount
            # I2: never spent past the issued quota.
            assert entry["consumed"] <= entry["issued_quota"]
            # the token's residual quota mirrors exactly what's left, never negative.
            assert tok.quota == entry["issued_quota"] - entry["consumed"]
            assert tok.quota >= 0
        else:
            # a refusal must leave the accounting unchanged.
            assert tok.quota == entry["issued_quota"] - entry["consumed"]
            assert tok.quota >= 0

    @rule(seconds=st.integers(min_value=0, max_value=_LONG_TTL * 2))
    def advance_time(self, seconds: int) -> None:
        self.clock.advance(seconds)

    @rule(
        ep=_safe_text(10),
        actor=_safe_text(4).filter(lambda s: len(s) >= 1),
        action=_safe_text(16).filter(lambda s: len(s) >= 1),
        payload=_payloads,
    )
    def record(self, ep: str, actor: str, action: str, payload: dict) -> None:
        self.kernel.record(ep, actor, action, payload)

    @rule(signals=_risk_signals)
    def aggregate_risk(self, signals: list[RiskSignal]) -> None:
        r = self.kernel.aggregate_risk(signals)
        # I4: aggregation output is clamped to the unit interval, even for out-of-band
        # signal scores and mixed trusted/untrusted weights.
        assert 0.0 <= r <= 1.0
        assert self.kernel.risk_state == r

    @rule(level=st.sampled_from([KillLevel.QUOTA_ZERO, KillLevel.IAM_REVOKE,
                                 KillLevel.NETWORK_CUT, KillLevel.POWER_OFF]),
          reason=_safe_text(12).filter(lambda s: len(s) >= 1))
    def kill(self, level: KillLevel, reason: str) -> None:
        self.kernel.trigger_kill(level, reason)
        # QUOTA_ZERO and above both freeze issuance and revoke all live tokens.
        self.frozen = True
        self.quota_zeroed = True
        # I3, checked the instant the kill lands: every outstanding token is dead now.
        for entry in self.tokens.values():
            assert self.kernel.consume(entry["token"], entry["scope"]) is False

    @rule(level=st.sampled_from([KillLevel.FREEZE, KillLevel.ROLLBACK]),
          reason=_safe_text(12).filter(lambda s: len(s) >= 1))
    def soft_kill(self, level: KillLevel, reason: str) -> None:
        # FREEZE/ROLLBACK are below QUOTA_ZERO: per the kernel's _on_kill they do NOT call
        # revoke_all (only QUOTA_ZERO+ does) — that non-revocation is a CODE fact, NOT something
        # the assertion below proves. What they DO do (post red-team #9) is stop new issuance AND
        # fail-close the kernel spend path — Kernel.consume refuses under is_frozen via the
        # _kill_active() gate. The assertion below pins ONLY that Kernel.consume REFUSE half.
        self.kernel.trigger_kill(level, reason)
        self.frozen = True  # authorize() AND Kernel.consume() both refuse under is_frozen
        # I3, checked the instant the soft-kill lands (mirrors the hard `kill` rule): every
        # outstanding token is already dead on the kernel spend path.
        for entry in self.tokens.values():
            assert self.kernel.consume(entry["token"], entry["scope"]) is False

    # --- invariants: checked after every rule --------------------------------

    @invariant()
    def chain_always_verifies(self) -> None:
        # I1: an untampered chain is always internally consistent.
        assert self.kernel.verify() is True

    @invariant()
    def audit_length_monotonic(self) -> None:
        # I5: the audit log is append-only — its length never shrinks.
        n = len(self.kernel.audit)
        assert n >= self._max_audit_len
        self._max_audit_len = n

    @invariant()
    def risk_state_bounded(self) -> None:
        # I4 (resting state): the cached risk is always a valid probability.
        assert 0.0 <= self.kernel.risk_state <= 1.0

    @invariant()
    def killed_blocks_all_consume(self) -> None:
        # I3 (resting state, hard-kill regime): once QUOTA_ZERO'd, every live token is
        # revoked and no token spends on any scope.
        if self.quota_zeroed:
            assert self.kernel.kill.quota_zeroed  # model and kernel agree
            for entry in self.tokens.values():
                assert self.kernel.consume(entry["token"], entry["scope"]) is False
                assert self.kernel.consume(entry["token"], "definitely/other/scope") is False

    @invariant()
    def soft_kill_blocks_consume(self) -> None:
        # I3 (resting state, soft-kill regime — red-team #9 REGRESSION PIN): after a soft
        # FREEZE/ROLLBACK (frozen but NOT quota-zeroed) the KERNEL spend path (Kernel.consume)
        # still refuses every live token on ANY scope, via the _kill_active() gate. The fuzzer
        # pins consume-refused ONLY after QUOTA_ZERO (killed_blocks_all_consume), so the #9
        # soft-FREEZE-refuses-consume property was UN-pinned: with #9 landed but this invariant
        # absent, a regression reverting #9 (a frozen token spending again via Kernel.consume)
        # would pass silently. (Pre-#9 a spending frozen token was the CORRECT behaviour, so the
        # gap is post-#9-until-this-pin, not a pre-existing one.) This invariant closes it. (It
        # pins the Kernel.consume REFUSE only; the FREEZE-gates-vs-QUOTA_ZERO-revokes mechanism
        # split is a code fact in _on_kill, not asserted here.)
        if self.frozen and not self.quota_zeroed:
            assert self.kernel.kill.is_frozen and not self.kernel.kill.quota_zeroed
            for entry in self.tokens.values():
                assert self.kernel.consume(entry["token"], entry["scope"]) is False
                assert self.kernel.consume(entry["token"], "definitely/other/scope") is False


# Bound the search: each "example" is a whole random operation SEQUENCE, and each runs a
# bounded number of rule steps. This keeps the suite fast while still covering long,
# adversarial interleavings. Raise these locally (or via HYPOTHESIS profiles) for a
# deeper soak — see docs/FUZZING.md.
KernelFuzzMachine.TestCase.settings = settings(
    max_examples=120,
    stateful_step_count=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

TestKernelFuzz = KernelFuzzMachine.TestCase


# --- the one documented exception to I1 --------------------------------------

@st.composite
def _tamper_case(draw):
    seq = draw(st.lists(
        st.tuples(
            _safe_text(8),                         # episode_id
            _safe_text(4).filter(lambda s: len(s) >= 1),   # actor
            _safe_text(12).filter(lambda s: len(s) >= 1),  # action
            _payloads,                             # payload
        ),
        min_size=1, max_size=15,
    ))
    idx = draw(st.integers(min_value=0, max_value=10**6))
    return seq, idx


@given(_tamper_case())
@settings(max_examples=60, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_tampering_breaks_verify(case) -> None:
    """The sole exception to I1: editing any recorded payload makes verify() False.

    This is the *intended* failure mode — it proves the chain is tamper-EVIDENT, which
    is exactly why the stateful machine (which never tampers) can assert verify() is
    always True there.
    """
    seq, idx = case
    clock = ManualClock()
    k = Kernel(
        secret=b"k" * 32,
        clock=clock,
        config=KernelConfig(rate_limit_per_minute=_NO_RATE_LIMIT),
    )
    for ep, actor, action, payload in seq:
        clock.advance(0.5)
        k.record(ep, actor, action, payload)
    assert k.verify() is True

    target = k.audit._records[idx % len(k.audit._records)]
    before = copy.deepcopy(target.payload)
    # mutate to something provably different regardless of prior contents
    target.payload = {"__tampered__": [object().__hash__(), "tamper-\u202e-\u0007-marker"]}
    assert target.payload != before

    assert k.verify() is False
