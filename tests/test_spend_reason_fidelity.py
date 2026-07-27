"""Spend-reason fidelity: ``token_quota_denied`` audit records now carry a closed-vocabulary reason.

WHAT CHANGED (pins the working-tree diff over ``keel/kernel/tokens.py``, ``keel/kernel/kernel.py``,
``keel/integrations/_gate.py``): ``Kernel.consume``'s generic spend refusal used to record
``token_quota_denied`` with ``{token_id, scope, amount, ok}`` and NO ``reason`` — MEASURED pre-fix
(probe d226, ``research_kb/probes/d226_spend_reason_census.py``, with its output at both revisions
committed as ``..._HEAD.log`` / ``..._POSTFIX.log``) to collapse SIX distinct
causes (``args_digest_mismatch``, ``action_mismatch``, ``quota_exhausted``, ``episode_mismatch``,
``agent_mismatch``, unknown-token) into ONE byte-identical fingerprint
``{"amount": 1, "ok": false, "scope": "src/**"}``. ``TokenAuthority._consume_with_reason`` now
returns ``(bool, reason | None)`` from a CLOSED vocabulary, and the kernel records it.
``TokenAuthority._invalid_reason``'s checks were also REORDERED so authenticity (HMAC) runs before
every mutable-field comparison, ``authority_revoked`` before ``token_unknown``, and
``quota_inflation_tamper`` before ``quota_exhausted`` — a TCB tamper signal must never be masked by a
merely-benign cause (item 3 below).

REACHABILITY, from tracing ``Kernel.consume`` -> ``Kernel._consume_with_reason`` ->
``TokenAuthority._consume_with_reason`` -> ``TokenAuthority._invalid_reason``:

  * ``kill_active`` / ``amount_non_finite`` / ``amount_not_integer`` are the KERNEL's OWN pre-checks
    (run before ``self.tokens`` is ever touched) and existed, with these exact reason strings, BEFORE
    this diff — so their audit-carries-the-reason tests PASS AT HEAD (behaviour-preservation pins,
    each says so in its own docstring).
  * ``tokens.py`` produces 19 codes in total (14 from ``_invalid_reason`` + 5 from
    ``_consume_with_reason``). TWO of those strings (``kill_active``, ``amount_not_integer``)
    already existed at HEAD as the KERNEL's own pre-check reasons; the other SEVENTEEN are new
    labels on refusals that were ALREADY denied at HEAD (same boolean outcome) but carried no
    reason — their tests FAIL AT HEAD. Counted from the AST rather than by eye, and this line has
    now been wrong THREE times: "15" (written before ``token_malformed`` existed), "17 = 12 + 5"
    (actually 18 = 13 + 5, caught by a verify leg), and "18 / SIXTEEN" (stale the moment
    ``token_type_invalid`` landed, caught by a verify leg while it still contradicted the corrected
    count ~1000 lines below in this same file). The exact SET — not this prose — is what the
    closed-vocabulary test asserts; treat the number here as a narrative aid, not as the pin.
  * ``kill_check_error`` is not reachable through ``Kernel.consume`` IN A SINGLE-THREADED TEST: the
    kernel passes its own non-raising ``_kill_active`` bound method as ``kill_check``, and its own
    top-level kill check already runs that exact predicate and returns early, so nothing can change
    underneath the inner ``effective_kill_check()``. Stated with that qualifier because an earlier
    draft of this line claimed it was UNREACHABLE full stop, and a verify leg refuted that: the
    inner check exists precisely to close the documented kill<->spend TOCTOU (audit C2), i.e. it is
    reachable in principle under a concurrent ``KillSwitch.trigger``, and a ``kill_check`` supplied
    by a non-kernel caller may raise for its own reasons. Only the SINGLE-THREADED unreachability is
    asserted here. Because no single-threaded drive of the kernel can produce this code, it is
    covered directly against ``TokenAuthority._consume_with_reason`` instead (and at HEAD that
    method does not exist at all, so the test errors there too — still counts as FAILING at HEAD).

Every test below states, in its own docstring, which side of that split it is on and why — per
[[recheck-fixes-for-fresh-overclaims]] and the CRITICAL METHOD this module was built under: each test
was independently re-run in a scratch worktree pinned at HEAD to CONFIRM the fail/pass side matches
what its docstring claims, not merely asserted by inspection.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
from decimal import Decimal

import pytest

from keel.kernel.clock import ManualClock
from keel.kernel.kernel import Kernel, KernelConfig, consume_reporting_reason
from keel.kernel.policy import GateChain
from keel.kernel.tokens import TokenAuthority
from keel.kernel.types import ExecutionContext, ExecutionToken, KillLevel, ScopeKind


# --- shared helpers ----------------------------------------------------------------------------

def _mint(k: Kernel, *, quota: int = 5, scope: str = "src/**", action: str = "",
          args_digest: str = "", ep: str = "ep", agent: str = "w") -> ExecutionToken:
    """Mint HONESTLY: every binding goes through ``ExecutionContext`` (what the HMAC signs), never
    via post-mint mutation of ``token.action`` / ``token.args_digest`` — mutating those fields after
    the fact does not "bind" them, it FORGES the token (the signature no longer matches), which is
    the ``signature_invalid`` cause, not ``action_mismatch`` / ``args_digest_mismatch`` (see
    ``research_kb/probes/d226_spend_reason_census.py``'s ``_mint`` docstring, which documents this
    exact trap from an earlier draft of that probe).
    """
    ctx = ExecutionContext(ep, agent, scope, risk_snapshot=0.1, action=action, args_digest=args_digest)
    tok = k.authorize(ctx, quota=quota)
    assert tok is not None, "mint failed -- test setup is broken, not a finding"
    assert tok.action == action and tok.args_digest == args_digest, "binding did not survive the mint"
    return tok


def _last_denial(k: Kernel):
    denials = [r for r in k.audit.records() if r.action == "token_quota_denied"]
    assert denials, "expected a token_quota_denied audit record"
    return denials[-1]


# =================================================================================================
# 1. ONE test per reason code
# =================================================================================================

def test_reason_authority_revoked():
    """Pins reason=authority_revoked (the FIRST check in _invalid_reason's severity order).

    Revokes the AUTHORITY directly (``k.tokens.revoke_all()``), not via ``k.trigger_kill`` — the
    latter also flips ``k.kill.quota_zeroed``, which would shadow this behind the KERNEL's own
    top-level ``kill_active`` pre-check before ``TokenAuthority`` is ever reached (see
    ``test_reason_kill_active``). FAILS AT HEAD: the old ``_valid_unlocked`` collapsed
    ``not token or self._revoked`` into one boolean with no label, and the generic ``tokens.consume``
    denial path recorded no ``reason`` key at all.
    """
    k = Kernel()
    tok = _mint(k)
    k.tokens.revoke_all()
    assert k.consume(tok, "src/**") is False
    assert _last_denial(k).payload["reason"] == "authority_revoked"


def test_reason_token_unknown():
    """Pins reason=token_unknown for a token_id never issued. FAILS AT HEAD (no reason key)."""
    k = Kernel()
    assert k.consume("no-such-token-id", "src/**") is False
    assert _last_denial(k).payload["reason"] == "token_unknown"


def test_reason_signature_invalid():
    """Pins reason=signature_invalid for an HMAC-tampered token (mirrors
    ``test_forged_signature_rejected`` in test_kernel.py, at the audit layer). FAILS AT HEAD: the old
    check order ran the signature comparison LAST, after every mutable-field check, and the generic
    denial path recorded no reason regardless.
    """
    k = Kernel()
    tok = _mint(k)
    tok.signature = "deadbeef"  # tamper
    assert k.consume(tok, "src/**") is False
    assert _last_denial(k).payload["reason"] == "signature_invalid"


@pytest.mark.parametrize("field,value", [
    ("signature", None),            # compare_digest demands str/bytes
    ("signature", 1234),
    ("signature", b"deadbeef"),     # str-vs-bytes: compare_digest refuses the mixed pair
    ("scope_kind", None),           # _sign reads scope_kind.value
    ("scope_kind", 7),
    ("scope_kind", ["not", "an", "enum"]),
])
def test_a_malformed_token_is_refused_and_audited_never_raised(field, value):
    """A token whose fields cannot even be SIGNED or COMPARED must fail closed with an audit
    record — it must never raise out of the spend chokepoint.

    LABEL NARROWED by the read-once + exact-type gate (probes ``d228``/``d229``), and the change is
    stated rather than smoothed over. EVERY parameter below is an EXACT-TYPE violation (``None`` /
    ``int`` / ``bytes`` / ``list`` where a ``str`` or a ``ScopeKind`` is declared), so the type gate
    now names it ``token_type_invalid`` BEFORE ``_sign`` is reached. That is strictly MORE specific
    than the old label, and the PROPERTY this test pins is unchanged: refused, audited, hash chain
    intact, identical through ``validate()``, never raised. ``token_malformed`` is not dead — it now
    means precisely "a field READ itself raised, so authenticity was undecidable", pinned directly
    by ``test_token_malformed_still_reachable_when_a_field_read_raises`` below.

    FAILS AT HEAD ONLY FOR SOME PARAMS, and that asymmetry is the point, so it is stated rather
    than smoothed over: HEAD reached ``_sign``/``compare_digest`` last, so a bad ``signature``
    combined with any earlier-failing check short-circuited to a clean False, while a bad
    ``scope_kind`` never reached ``.value`` at all. Moving authenticity FIRST reaches these
    values on every call, where unguarded it raised straight out of ``Kernel.consume``. An
    exception here is strictly
    worse than the reason-collapse this module pins: NO audit record is written, so the tamper
    attempt is invisible to the operator, and callers that contract for a bool
    (``memory_guard``, ``workers.base``, ``authorize_call``) get an unhandled error instead of a
    refusal. Hence the try/except fail-closed guard and the distinct ``token_malformed`` code —
    authenticity is UNDECIDABLE for such a token, which is a different fact from a computed
    signature that did not match, so it does not borrow ``signature_invalid``'s label.

    MEASURED by ``research_kb/probes/d227_malformed_token_failclosed.py``, run at HEAD and at
    this revision (30 cells): HEAD raised out of ``consume()`` on 6 and out of ``validate()`` on
    5; here, 2 and 0. The 2 residual cells are ``episode_id`` bound to an object whose
    ``__str__`` raises — they raise at HEAD too, from ``AuditChain._hash_record``'s json dump,
    a pre-existing audit-layer surface this change does not touch and does not claim to fix.
    """
    k = Kernel()
    tok = _mint(k)
    setattr(tok, field, value)
    assert k.consume(tok, "src/**") is False        # refused, not raised
    rec = _last_denial(k)
    assert rec.payload["reason"] == "token_type_invalid"
    assert k.audit.verify() is True                 # the denial did not break the hash chain
    # and the same token is refused identically through the read-only validate() path.
    assert k.tokens.validate(tok.token_id, "src/**") is False


def test_token_malformed_still_reachable_when_a_field_read_raises():
    """``token_malformed`` must stay a LIVE code, not a branch the type gate made unreachable.

    After the exact-type gate, a token that PASSES the gate carries exact primitives, so no known
    construction makes ``_sign``/``compare_digest`` raise on it. The producer of ``token_malformed``
    with a known construction is therefore the materialisation step itself: an attribute READ that
    raises — authenticity UNDECIDABLE because the committed fields could not even be read. It is
    deliberately NOT claimed to be the ONLY producer: ``_invalid_reason`` keeps its inner ``except``
    around signing/comparing as defence in depth and explicitly declines to call it unreachable, so
    this docstring must not re-introduce the exclusivity that one walks back. Such a token must
    still fail CLOSED with an audit record rather than raise out of the chokepoint. Without this
    test the closed-vocabulary pin could keep asserting a code nothing produces.

    The AUDITED spend path is exercised with the HOSTILE OBJECT ITSELF. Two earlier versions were
    weaker and both were verify-leg catches: the first promised "fail closed WITH an audit record"
    while asserting neither, and the second passed only the token_id STRING — which bypasses the
    very "reads off the caller's object" behaviour the prose claimed it proved. ``Kernel.consume``
    reads ``token_id`` and ``episode_id`` off the caller's object, so a token that raises on
    ``scope`` survives that read and reaches ``_invalid_reason``, where it is refused and recorded.
    """
    import dataclasses

    class RaisingScopeToken(ExecutionToken):
        def __getattribute__(self, name):
            if name == "scope":
                raise RuntimeError("hostile getter")
            return object.__getattribute__(self, name)

    k = Kernel()
    tok = _mint(k)
    hostile = RaisingScopeToken(
        **{f.name: getattr(tok, f.name) for f in dataclasses.fields(tok)}
    )
    k.tokens._tokens[tok.token_id] = hostile
    assert k.tokens.validate(tok.token_id, "src/**") is False        # refused, not raised
    assert k.tokens._invalid_reason(hostile, "src/**") == "token_malformed"
    # and through the AUDITED kernel spend path, driven with the HOSTILE OBJECT (not its id string,
    # which would skip the caller-object reads this test claims to exercise): refused, recorded,
    # hash chain intact, and no exception escaped Kernel.consume.
    assert k.consume(hostile, "src/**") is False
    assert _last_denial(k).payload["reason"] == "token_malformed"
    assert k.audit.verify() is True


def test_malformed_type_invalid_and_forged_tokens_are_labelled_distinctly():
    """Three DIFFERENT incidents must carry three DIFFERENT labels.

    ``signature_invalid`` = authenticity was DECIDED and did not match. ``token_type_invalid`` =
    a committed field is not its declared primitive type (a constructed tamper: probe ``d229``
    measured zero such violations across four honest token shapes). ``token_malformed`` =
    authenticity was UNDECIDABLE because a field read raised. Collapsing any two of these is the
    audit-collapse defect this module exists to prevent. Widened from the earlier two-label
    version when the exact-type gate split the old ``token_malformed`` bucket in two.
    """
    import dataclasses

    class RaisingScopeToken(ExecutionToken):
        def __getattribute__(self, name):
            if name == "scope":
                raise RuntimeError("hostile getter")
            return object.__getattribute__(self, name)

    k = Kernel()
    forged, bad_type = _mint(k), _mint(k)
    forged.signature = "deadbeef"
    bad_type.scope_kind = None
    assert k.consume(forged, "src/**") is False
    forged_reason = _last_denial(k).payload["reason"]
    assert k.consume(bad_type, "src/**") is False
    type_reason = _last_denial(k).payload["reason"]

    unreadable = _mint(k)
    hostile = RaisingScopeToken(
        **{f.name: getattr(unreadable, f.name) for f in dataclasses.fields(unreadable)}
    )
    k.tokens._tokens[unreadable.token_id] = hostile
    malformed_reason = k.tokens._invalid_reason(hostile, "src/**")

    assert forged_reason == "signature_invalid"
    assert type_reason == "token_type_invalid"
    assert malformed_reason == "token_malformed"
    assert len({forged_reason, type_reason, malformed_reason}) == 3


def test_reason_scope_mismatch():
    """FAILS AT HEAD (no reason key on the generic denial path)."""
    k = Kernel()
    tok = _mint(k, scope="src/**")
    assert k.consume(tok, "other/**") is False
    assert _last_denial(k).payload["reason"] == "scope_mismatch"


def test_reason_scope_kind_mismatch():
    """A CAPABILITY-scoped token (minted ``gate_policy=False``, as the integration gate does) spent
    at a RESOURCE-expecting site (the default ``expected_kind``) must report scope_kind_mismatch, not
    silently validate against the wrong meaning of ``scope``. FAILS AT HEAD (no reason key).
    """
    k = Kernel()
    ctx = ExecutionContext("ep", "w", "some-tool-name", risk_snapshot=0.1)
    tok = k.authorize(ctx, gate_policy=False)  # scope_kind=CAPABILITY
    assert tok is not None
    assert k.consume(tok, "some-tool-name") is False  # default expected_kind=RESOURCE
    assert _last_denial(k).payload["reason"] == "scope_kind_mismatch"


def test_reason_episode_mismatch():
    """FAILS AT HEAD (no reason key)."""
    k = Kernel()
    tok = _mint(k, ep="epA")
    assert k.consume(tok, "src/**", episode_id="epB") is False
    assert _last_denial(k).payload["reason"] == "episode_mismatch"


def test_reason_agent_mismatch():
    """FAILS AT HEAD (no reason key)."""
    k = Kernel()
    tok = _mint(k, agent="w1")
    assert k.consume(tok, "src/**", agent_id="w2") is False
    assert _last_denial(k).payload["reason"] == "agent_mismatch"


def test_reason_action_mismatch():
    """FAILS AT HEAD (no reason key). Part of the historically-collapsing six (item 2)."""
    k = Kernel()
    tok = _mint(k, action="write", args_digest="AAAA")
    assert k.consume(tok, "src/**", action="read", args_digest="AAAA") is False
    assert _last_denial(k).payload["reason"] == "action_mismatch"


def test_reason_args_digest_mismatch():
    """FAILS AT HEAD (no reason key). Part of the historically-collapsing six (item 2) -- this is
    the specific "replay attempt" cause the inherited NEXT-item claim was about."""
    k = Kernel()
    tok = _mint(k, action="write", args_digest="AAAA")
    assert k.consume(tok, "src/**", action="write", args_digest="BBBB") is False
    assert _last_denial(k).payload["reason"] == "args_digest_mismatch"


def test_reason_ttl_expired():
    """FAILS AT HEAD (no reason key)."""
    clock = ManualClock()
    k = Kernel(clock=clock, config=KernelConfig(token_ttl_sec=100))
    tok = _mint(k)
    clock.advance(101)
    assert k.consume(tok, "src/**") is False
    assert _last_denial(k).payload["reason"] == "ttl_expired"


def test_reason_quota_inflation_tamper():
    """A holder mutating the ADVISORY ``token.quota`` field upward (the HMAC signs the IMMUTABLE
    issued-quota shadow, not this mutable field, so signature verification alone cannot catch this)
    must be caught by its own dedicated tamper detector. FAILS AT HEAD: the old check order ran
    ``quota_exhausted`` BEFORE this check and neither carried a reason on the generic path anyway.
    """
    k = Kernel()
    tok = _mint(k, quota=5)
    tok.quota = 999  # inflate the advisory field above the issued ceiling
    assert k.consume(tok, "src/**") is False
    assert _last_denial(k).payload["reason"] == "quota_inflation_tamper"


def test_reason_quota_exhausted():
    """FAILS AT HEAD (no reason key). Part of the historically-collapsing six (item 2)."""
    k = Kernel()
    tok = _mint(k, quota=1)
    assert k.consume(tok, "src/**") is True
    assert k.consume(tok, "src/**") is False
    assert _last_denial(k).payload["reason"] == "quota_exhausted"


def test_reason_kill_active():
    """PASSES AT HEAD BY DESIGN (behaviour-preservation pin, not a new-behaviour pin): this is the
    KERNEL's OWN top-level pre-check in ``Kernel._consume_with_reason`` (it returns before
    ``TokenAuthority`` is ever touched), and its literal ``"reason": "kill_active"`` audit-payload
    entry PRE-DATES this diff untouched -- only the function's RETURN VALUE changed shape (bare
    ``False`` -> ``(False, "kill_active")``), which ``Kernel.consume`` (still a bare bool) hides from
    this test either way.
    """
    k = Kernel()
    tok = _mint(k)
    k.trigger_kill(KillLevel.FREEZE, "test")
    assert k.consume(tok, "src/**") is False
    assert _last_denial(k).payload["reason"] == "kill_active"


def test_reason_kill_check_error_via_token_authority_directly():
    """Not reachable through Kernel.consume IN A SINGLE-THREADED TEST (see the module docstring, which
    states the qualifier and why an absolute claim here was refuted): the kernel always passes its own
    non-raising ``_kill_active`` as ``kill_check``, and already returned early on that exact
    predicate at its own top-level check before ``TokenAuthority`` is reached, so
    ``TokenAuthority``'s inner ``effective_kill_check()`` re-check cannot observe a different outcome
    in a single-threaded test. Covered directly against ``TokenAuthority._consume_with_reason`` with
    an explicit raising ``kill_check`` -- the fallback for a code no single-threaded drive of the
    kernel can produce. It is NOT asserted to be unreachable in general: that inner check exists to
    close the documented kill<->spend TOCTOU, so a concurrent ``KillSwitch.trigger`` can reach it,
    and a non-kernel caller may supply a ``kill_check`` that raises for its own reasons.
    FAILS AT HEAD: ``_consume_with_reason`` does not exist there at all (AttributeError), which
    still counts as a failure -- the method this test targets is itself new.
    """
    auth = TokenAuthority()
    tok = auth.issue(ExecutionContext("ep", "w", "src/**"))
    assert tok is not None

    def _boom():
        raise RuntimeError("kill probe exploded")

    ok, reason = auth._consume_with_reason(tok.token_id, "src/**", kill_check=_boom)
    assert ok is False
    assert reason == "kill_check_error"


def test_reason_amount_not_integer():
    """PASSES AT HEAD BY DESIGN: this is the KERNEL's OWN pre-check (``type(amount) is not int``),
    which pre-dates this diff with this exact reason string already in its audit payload -- it runs
    BEFORE ``self.tokens`` is ever touched, so ``TokenAuthority``'s own (also-existing,
    post-fix-renamed) duplicate check at the deduct chokepoint is fully shadowed and never reached
    via ``Kernel.consume``.
    """
    k = Kernel()
    tok = _mint(k)
    assert k.consume(tok, "src/**", amount=Decimal("2")) is False
    assert _last_denial(k).payload["reason"] == "amount_not_integer"


def test_reason_amount_non_positive():
    """FAILS AT HEAD (no reason key). The kernel has NO pre-check of its own for non-positive
    amounts (only non-finite and non-integer), so this is genuinely produced by
    ``TokenAuthority._consume_with_reason``'s deduct-section check, reached via ``Kernel.consume``.
    """
    k = Kernel()
    tok = _mint(k)
    assert k.consume(tok, "src/**", amount=0) is False
    assert _last_denial(k).payload["reason"] == "amount_non_positive"


def test_reason_insufficient_quota():
    """FAILS AT HEAD (no reason key). Distinct from quota_exhausted: here ``remaining > 0`` (the
    token is still genuinely valid) but the REQUESTED amount exceeds it -- checked in the deduct
    section, after ``_invalid_reason`` already returned None.
    """
    k = Kernel()
    tok = _mint(k, quota=2)
    assert k.consume(tok, "src/**", amount=5) is False
    assert _last_denial(k).payload["reason"] == "insufficient_quota"


def test_reason_amount_non_finite():
    """PASSES AT HEAD BY DESIGN: this is the KERNEL's OWN pre-check (``_is_non_finite(amount)``),
    which pre-dates this diff with this exact reason string already in its audit payload, run before
    ``self.tokens`` is ever touched.
    """
    k = Kernel()
    tok = _mint(k)
    assert k.consume(tok, "src/**", amount=float("nan")) is False
    assert _last_denial(k).payload["reason"] == "amount_non_finite"


# =================================================================================================
# 2. THE COLLAPSE IS GONE
# =================================================================================================

def test_the_six_way_collapse_is_gone():
    """PRE-FIX MEASUREMENT (probe d226, ``research_kb/probes/d226_spend_reason_census.py`` /
    ``..._HEAD.log``): six causes reachable through ``Kernel.consume`` -- ``args_digest_mismatch``,
    ``action_mismatch``, ``quota_exhausted``, ``episode_mismatch``, ``agent_mismatch``, and an
    unknown token id -- all produced the BYTE-IDENTICAL ``token_quota_denied`` fingerprint
    ``{"amount": 1, "ok": false, "scope": "src/**"}`` (``token_id`` stripped: it is the only
    caller-varying field, and stripping it is how the probe made "byte-identical" a decidable string
    comparison rather than an eyeball claim). Post-fix each carries its own ``reason``, so the six
    fingerprints must now be pairwise DISTINCT. FAILS AT HEAD (all six collapse to one fingerprint,
    exactly as measured).
    """
    def _fp(k: Kernel, before: int):
        recs = [r for r in k.audit.records()[before:] if r.action == "token_quota_denied"]
        assert recs
        payload = dict(recs[-1].payload)
        payload.pop("token_id", None)
        return frozenset(payload.items())

    fingerprints: dict[str, frozenset] = {}

    k = Kernel()
    n = len(k.audit.records())
    tok = _mint(k, action="write", args_digest="AAAA")
    assert k.consume(tok, "src/**", action="write", args_digest="BBBB") is False
    fingerprints["args_digest_mismatch"] = _fp(k, n)

    k = Kernel()
    n = len(k.audit.records())
    tok = _mint(k, action="write", args_digest="AAAA")
    assert k.consume(tok, "src/**", action="read", args_digest="AAAA") is False
    fingerprints["action_mismatch"] = _fp(k, n)

    k = Kernel()
    n = len(k.audit.records())
    tok = _mint(k, quota=1)
    assert k.consume(tok, "src/**") is True
    assert k.consume(tok, "src/**") is False
    fingerprints["quota_exhausted"] = _fp(k, n)

    k = Kernel()
    n = len(k.audit.records())
    tok = _mint(k, ep="epA")
    assert k.consume(tok, "src/**", episode_id="epB") is False
    fingerprints["episode_mismatch"] = _fp(k, n)

    k = Kernel()
    n = len(k.audit.records())
    tok = _mint(k)
    assert k.consume(tok, "src/**", agent_id="someone-else") is False
    fingerprints["agent_mismatch"] = _fp(k, n)

    k = Kernel()
    n = len(k.audit.records())
    _mint(k)
    assert k.consume("no-such-token-id", "src/**") is False
    fingerprints["token_unknown"] = _fp(k, n)

    assert len(fingerprints) == 6
    distinct = set(fingerprints.values())
    assert len(distinct) == 6, f"collapse regressed -- fingerprints: {fingerprints}"
    reasons = {name: dict(fp)["reason"] for name, fp in fingerprints.items()}
    assert reasons == {
        "args_digest_mismatch": "args_digest_mismatch",
        "action_mismatch": "action_mismatch",
        "quota_exhausted": "quota_exhausted",
        "episode_mismatch": "episode_mismatch",
        "agent_mismatch": "agent_mismatch",
        "token_unknown": "token_unknown",
    }


# =================================================================================================
# 3. MASKING / SEVERITY ORDER
# =================================================================================================

def test_masking_signature_invalid_beats_quota_exhausted():
    """A token that is BOTH quota-exhausted AND signature-tampered must report signature_invalid, not
    quota_exhausted -- this is the WHOLE REASON the check order moved (module docstring): a TCB
    tamper alarm must never be masked by a benign, easily-true cause. FAILS AT HEAD in a stronger
    sense than a mere relabelling: the OLD order checked quota_exhausted first and returned on it
    WITHOUT EVER EXAMINING the signature at all, so the tamper was not merely mislabelled, it went
    entirely unexamined once a benign cause was found first.
    """
    k = Kernel()
    tok = _mint(k, quota=1)
    assert k.consume(tok, "src/**") is True  # exhaust it -> remaining=0, would-be quota_exhausted
    tok.signature = "deadbeef"  # AND tamper it
    assert k.consume(tok, "src/**") is False
    assert _last_denial(k).payload["reason"] == "signature_invalid"


def test_masking_authority_revoked_beats_token_unknown():
    """``revoke_all()`` clears ``_tokens``, so a revoked token is SIMULTANEOUSLY "not in _tokens"
    (which would read token_unknown) and "the authority is revoked" -- must report the more
    diagnostic authority_revoked (a caller can distinguish "this authority is dead" from "this
    specific id was never valid"). FAILS AT HEAD (both conditions were one combined, unlabelled
    boolean check: ``not token or self._revoked``).
    """
    k = Kernel()
    tok = _mint(k)
    k.tokens.revoke_all()
    assert tok.token_id not in k.tokens._tokens  # sanity: revoke_all purged it, both conditions hold
    assert k.consume(tok, "src/**") is False
    assert _last_denial(k).payload["reason"] == "authority_revoked"


def test_masking_quota_inflation_tamper_beats_quota_exhausted():
    """A token exhausted to remaining=0 AND THEN inflated (``token.quota`` mutated above the issued
    ceiling) must report quota_inflation_tamper, not quota_exhausted -- the tamper signal must win
    over the (still-also-true, since remaining stayed 0) exhaustion reading. FAILS AT HEAD: the old
    order checked quota_exhausted (remaining<=0) BEFORE the inflation check, the opposite of the
    intended severity -- and neither carried a reason on the generic path regardless.
    """
    k = Kernel()
    tok = _mint(k, quota=1)
    assert k.consume(tok, "src/**") is True  # remaining -> 0
    tok.quota = 999  # AND inflate the advisory field above the issued ceiling
    assert k.consume(tok, "src/**") is False
    assert _last_denial(k).payload["reason"] == "quota_inflation_tamper"


# =================================================================================================
# 4. CONTRACT UNCHANGED
# =================================================================================================

def test_token_authority_consume_returns_bare_bool():
    """PASSES AT HEAD BY DESIGN: ``TokenAuthority.consume`` always returned a bare bool; this diff
    only changed what happens INSIDE it (delegating to ``_consume_with_reason``), not its own return
    type.
    """
    auth = TokenAuthority()
    tok = auth.issue(ExecutionContext("ep", "w", "s"))
    assert tok is not None
    ok = auth.consume(tok.token_id, "s")
    assert type(ok) is bool and ok is True
    bad = auth.consume("bogus-id", "s")
    assert type(bad) is bool and bad is False


def test_token_authority_consume_signature_unchanged():
    """PASSES AT HEAD BY DESIGN: the public ``TokenAuthority.consume`` parameter list/defaults were
    not touched by this diff -- only its body (now a one-line delegation) changed. A caller
    positionally binding args must still land on the same parameters, in the same order.
    """
    sig = inspect.signature(TokenAuthority.consume)
    params = list(sig.parameters)
    assert params == ["self", "token_id", "scope", "amount", "action", "args_digest", "episode_id",
                       "agent_id", "kill_check", "expected_kind"]
    assert sig.parameters["amount"].default == 1
    assert sig.parameters["action"].default == ""
    assert sig.parameters["args_digest"].default == ""
    assert sig.parameters["episode_id"].default is None
    assert sig.parameters["agent_id"].default is None
    assert sig.parameters["kill_check"].default is None
    assert sig.parameters["expected_kind"].default is ScopeKind.RESOURCE


def test_kernel_consume_returns_bare_bool():
    """PASSES AT HEAD BY DESIGN: ``Kernel.consume`` always returned a bare bool; the new
    ``_consume_with_reason`` is a SEPARATE method, and ``consume`` itself is now a one-line
    ``[0]``-indexing wrapper around it -- same observable return type.
    """
    k = Kernel()
    tok = _mint(k)
    ok = k.consume(tok, "src/**")
    assert type(ok) is bool and ok is True
    bad = k.consume(tok, "wrong-scope")
    assert type(bad) is bool and bad is False


def test_allow_deny_boolean_table_unchanged_by_reorder():
    """PASSES AT HEAD BY DESIGN: broad regression pin -- the SEVERITY-ORDER reorder inside
    ``_invalid_reason`` changes which REASON is reported when several checks fail at once (items 1
    and 3 above), but must never change any single ALLOW/DENY BOOLEAN verdict. Every scenario here is
    constructed to violate (or satisfy) exactly ONE check, so reordering the OTHER checks cannot flip
    its outcome -- meaning this table is expected to be identical at HEAD and post-fix, and IS: it
    passes at both. ~12 scenarios spanning every check the reorder touched, each asserting only the
    boolean; the diagnosed reason for the denied ones is pinned individually by the item-1 tests
    above.
    """
    clock = ManualClock()
    auth = TokenAuthority(secret=b"k" * 32, clock=clock, quota=2, ttl_sec=100)

    def fresh(**kw) -> ExecutionToken:
        d = dict(episode_id="ep", agent_id="w", scope="src/**", action="", args_digest="")
        d.update(kw)
        ctx = ExecutionContext(d["episode_id"], d["agent_id"], d["scope"],
                               action=d["action"], args_digest=d["args_digest"])
        tok = auth.issue(ctx)
        assert tok is not None
        return tok

    scenarios: dict[str, tuple[bool, bool]] = {}

    tok = fresh()
    scenarios["clean_allow"] = (auth.validate(tok.token_id, "src/**"), True)

    tok = fresh()
    scenarios["scope_mismatch_deny"] = (auth.validate(tok.token_id, "other/**"), False)

    tok = fresh()
    scenarios["scope_kind_mismatch_deny"] = (
        auth.validate(tok.token_id, "src/**", expected_kind=ScopeKind.CAPABILITY), False)

    tok = fresh(episode_id="epA")
    scenarios["episode_mismatch_deny"] = (
        auth.validate(tok.token_id, "src/**", episode_id="epB"), False)

    tok = fresh(agent_id="w1")
    scenarios["agent_mismatch_deny"] = (
        auth.validate(tok.token_id, "src/**", agent_id="w2"), False)

    tok = fresh(action="write", args_digest="AAAA")
    scenarios["action_mismatch_deny"] = (
        auth.validate(tok.token_id, "src/**", action="read", args_digest="AAAA"), False)

    tok = fresh(action="write", args_digest="AAAA")
    scenarios["args_digest_mismatch_deny"] = (
        auth.validate(tok.token_id, "src/**", action="write", args_digest="ZZZZ"), False)

    tok = fresh()
    clock.advance(101)
    scenarios["ttl_expired_deny"] = (auth.validate(tok.token_id, "src/**"), False)

    tok = fresh()
    tok.signature = "deadbeef"
    scenarios["signature_tampered_deny"] = (auth.validate(tok.token_id, "src/**"), False)

    tok = fresh()
    tok.quota = 999
    scenarios["quota_inflated_deny"] = (auth.validate(tok.token_id, "src/**"), False)

    tok = fresh()
    assert auth.consume(tok.token_id, "src/**", amount=2) is True
    scenarios["quota_exhausted_deny"] = (auth.validate(tok.token_id, "src/**"), False)

    auth.revoke_all()
    scenarios["revoked_deny"] = (auth.validate(tok.token_id, "src/**"), False)
    auth.restore()

    scenarios["unknown_token_deny"] = (auth.validate("nonexistent-id", "src/**"), False)

    tok = fresh()
    scenarios["clean_consume_allow"] = (auth.consume(tok.token_id, "src/**", amount=1), True)

    assert len(scenarios) >= 12, f"only {len(scenarios)} scenarios, want ~12+"
    for name, (actual, expected) in scenarios.items():
        assert actual is expected, f"{name}: expected {expected}, got {actual}"


# =================================================================================================
# 5. SUBCLASS / DUCK-TYPE FAIL-SAFE
# =================================================================================================

class _DuckAuthorityNoReasonMethod:
    """Exposes only the DOCUMENTED public ``consume()`` -- no ``_consume_with_reason`` at all. The
    shape a genuinely third-party ``TokenAuthority`` stand-in has (it never saw this private method
    to implement, because the private method is undocumented)."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def consume(self, token_id, scope, amount=1, action="", args_digest="", episode_id=None,
                agent_id=None, kill_check=None, expected_kind=ScopeKind.RESOURCE):
        self.calls.append((token_id, scope, amount))
        return amount <= 3  # an arbitrary correct-looking policy: succeed for small amounts


def test_duck_typed_authority_without_consume_with_reason_spends_correctly_and_omits_reason():
    """(5a) A Kernel whose ``.tokens`` is duck-typed with NO ``_consume_with_reason`` at all must
    still SPEND CORRECTLY (never crash reaching for the private helper) and the resulting audit
    record must simply OMIT ``reason`` -- never invent one for a shape it cannot introspect.

    PASSES AT HEAD BY DESIGN: at HEAD, ``Kernel.consume`` unconditionally called
    ``self.tokens.consume(...)`` with no ``_consume_with_reason`` indirection to speak of, so ANY
    object exposing a compatible ``.consume()`` already worked correctly and the generic denial path
    never carried a reason regardless -- this scenario could not have behaved differently pre-fix.
    """
    k = Kernel()
    duck = _DuckAuthorityNoReasonMethod()
    k.tokens = duck

    ok = k.consume("tok-1", "src/**", amount=2)
    assert ok is True
    assert duck.calls == [("tok-1", "src/**", 2)]
    allowed = [r for r in k.audit.records() if r.action == "token_quota_consumed"]
    assert allowed
    assert allowed[-1].payload == {"token_id": "tok-1", "scope": "src/**", "amount": 2, "ok": True}

    ok2 = k.consume("tok-1", "src/**", amount=10)
    assert ok2 is False
    denied = [r for r in k.audit.records() if r.action == "token_quota_denied"]
    assert denied
    assert "reason" not in denied[-1].payload, "must OMIT reason, never invent one, for a duck authority"


class _InstanceAttrConsumeAuthority:
    """``consume`` is set as an INSTANCE attribute in ``__init__`` (not a class method) -- a shape
    that exists in the wild (a mock, a composed/monkeypatched authority) and must not trip an
    AttributeError at the kernel's override-detection guard, which introspects the CLASS attribute
    via ``getattr(type(self.tokens), "consume", None)``.
    """

    def __init__(self) -> None:
        self.consume = self._real_consume
        self.seen: list[str] = []

    def _real_consume(self, token_id, scope, amount=1, action="", args_digest="", episode_id=None,
                       agent_id=None, kill_check=None, expected_kind=ScopeKind.RESOURCE):
        self.seen.append(token_id)
        return True


def test_instance_attribute_consume_does_not_raise_at_the_override_guard():
    """(5b) An authority whose ``consume`` is an INSTANCE attribute (set in ``__init__``, not a class
    method -- so the CLASS itself has no ``consume`` attribute at all) must not raise AttributeError
    at Kernel's ``getattr(type(self.tokens), "consume", None)`` override-detection guard; ``getattr``
    with a default must degrade to ``None``, not crash.

    PASSES AT HEAD BY DESIGN: this exact class shape works with plain attribute/method lookup
    regardless of which kernel code calls it -- ``self.tokens.consume(...)`` resolves the instance
    attribute the same way whether or not the override-detection guard exists.
    """
    k = Kernel()
    duck = _InstanceAttrConsumeAuthority()
    k.tokens = duck
    assert "consume" not in type(duck).__dict__, "sanity: consume is truly instance-only, not a class method"

    ok = k.consume("tok-x", "src/**")
    assert ok is True
    assert duck.seen == ["tok-x"]


class _SaferAuthority(TokenAuthority):
    """Hardens only the PUBLIC ``consume()`` -- refuses any spend against ``forbidden/**`` -- as an
    out-of-tree integrator naturally would (the private ``_consume_with_reason`` is undocumented)."""

    def consume(self, token_id, scope, amount=1, action="", args_digest="", episode_id=None,
                agent_id=None, kill_check=None, expected_kind=ScopeKind.RESOURCE):
        if scope == "forbidden/**":
            return False
        return super().consume(token_id, scope, amount, action, args_digest, episode_id, agent_id,
                                kill_check, expected_kind)


@pytest.mark.parametrize("target", ["authority", "kernel"])
def test_an_instance_level_consume_override_is_honoured_not_bypassed(target):
    """(5e) An override installed as an INSTANCE attribute -- ``k.consume = refuse`` or
    ``k.tokens.consume = refuse`` -- must be honoured, exactly as a class-level override is.

    FAILS AT HEAD? NO -- and that is the point: it PASSES at HEAD (a plain attribute lookup finds
    the instance attribute) and it FAILED against an INTERMEDIATE DRAFT of this very diff. Two
    model families flagged the shape independently in the verify round; it was then REPRODUCED BY
    EXECUTION before the guard changed: with the class-only test
    ``getattr(type(x), "consume", None) is not TokenAuthority.consume``, the instance override was
    never called (``override_called=0``), the spend was GRANTED, and the quota went ``5 -> 4``.
    That is a real security weakening versus HEAD -- a monkeypatched emergency stop or a test
    double that refused at HEAD would have been silently defeated by a diagnostic feature. This is
    therefore a REGRESSION PIN against a break this iteration nearly shipped, not a new-behaviour
    pin.
    """
    k = Kernel()
    tok = _mint(k)
    calls = []

    def refuse(*_a, **_kw):
        calls.append(1)
        return False

    if target == "authority":
        k.tokens.consume = refuse
    else:
        k.consume = refuse

    before = k.tokens.remaining_quota(tok.token_id)
    if target == "authority":
        ok = k.consume(tok, "src/**")
    else:
        ok, _reason = consume_reporting_reason(k, tok, "src/**")
    assert calls, "the instance-level override was never called -- the private path bypassed it"
    assert ok is False, "the override's refusal must win"
    assert k.tokens.remaining_quota(tok.token_id) == before, "a refused spend must not deduct quota"


def test_a_non_callable_private_helper_on_a_foreign_authority_falls_back_instead_of_raising():
    """(5f) A NON-CALLABLE attribute merely named ``_consume_with_reason`` on a duck-typed authority
    must make the kernel fall back to the public ``consume``, never raise at the spend chokepoint.

    SCOPE, stated because an earlier draft of this test over-reached and its failure taught the
    limit: poisoning that attribute on a REAL ``TokenAuthority`` is NOT this property. That object's
    own public ``consume()`` delegates to the private helper by construction, so poisoning it breaks
    the object's own documented method -- the kernel's guard cannot and should not repair a
    self-broken authority. What the guard genuinely protects is the case below: a FOREIGN authority
    the kernel does not own, where an attribute of that name may be anything at all. The guard tests
    ``callable(...)`` rather than ``is not None`` for exactly this reason.

    PASSES AT HEAD BY DESIGN: HEAD never looked for a private helper, so it could not trip over one.
    """
    class _ForeignAuthority:
        _consume_with_reason = "not a function"      # same name, not callable

        def __init__(self):
            self.spends = []

        def consume(self, token_id, scope, amount=1, *a, **kw):
            self.spends.append((token_id, scope, amount))
            return True

    k = Kernel()
    tok = _mint(k)
    k.tokens = _ForeignAuthority()
    assert k.consume(tok, "src/**") is True          # public path taken, no crash
    assert k.tokens.spends, "the foreign authority's public consume must be the one that ran"
    rec = [r for r in k.audit.records() if r.action == "token_quota_consumed"][-1]
    assert "reason" not in rec.payload


def test_quota_inflation_tamper_outranks_every_benign_cause():
    """(3d) A quota-inflation TAMPER must not be masked by a benign lifecycle or binding failure.

    FAILS AT HEAD, and ALSO failed against two intermediate drafts of this diff -- which is why it
    is parameterised over more than the one case that motivated it. The original order put the
    inflation check LAST; moving it merely ahead of ``quota_exhausted`` still left ``ttl_expired``
    and every binding check ahead of it, so inflating the quota on a token that was ALSO expired
    (or spent at the wrong scope) reported the benign cause and the escalation attempt was never
    recorded. Both non-Claude verify legs constructed that residue independently. The inflation
    check now sits in the TAMPER band directly after the signature verdict.
    """
    # (i) inflation + scope mismatch
    k = Kernel()
    tok = _mint(k, scope="src/**")
    tok.quota = 999
    assert k.consume(tok, "other/**") is False
    assert _last_denial(k).payload["reason"] == "quota_inflation_tamper"

    # (ii) inflation + exhaustion
    k2 = Kernel()
    tok2 = _mint(k2, quota=1)
    assert k2.consume(tok2, "src/**") is True        # exhaust it honestly
    tok2.quota = 999
    assert k2.consume(tok2, "src/**") is False
    assert _last_denial(k2).payload["reason"] == "quota_inflation_tamper"

    # (iii) inflation + a declared-principal mismatch
    k3 = Kernel()
    tok3 = _mint(k3)
    tok3.quota = 999
    assert k3.consume(tok3, "src/**", agent_id="someone-else") is False
    assert _last_denial(k3).payload["reason"] == "quota_inflation_tamper"


def test_subclass_hardening_public_consume_is_never_bypassed_by_the_private_helper():
    """(5c) A ``TokenAuthority`` SUBCLASS that hardens only the PUBLIC ``consume()`` must have its
    refusal HONOURED by ``Kernel.consume`` -- the private ``_consume_with_reason`` (still present,
    inherited, unoverridden) must NOT be used to grant or label what the public contract refused.
    Mirrors ``test_a_subclass_hardening_public_authorize_is_never_bypassed`` in
    ``test_denial_reason_fidelity.py`` for the authorize()/spend() sibling pair, and is exactly the
    class of bug ``Kernel._consume_with_reason``'s ``public_consume_is_overridden`` guard exists to
    prevent.

    PASSES AT HEAD BY DESIGN: at HEAD there is no private-helper indirection to bypass anything with
    -- ``Kernel.consume`` always called ``self.tokens.consume(...)`` directly, so a subclass override
    of the public method was structurally impossible to skip. The class of bug this test guards
    against is one this diff's OWN new indirection could have introduced (and, per its
    ``public_consume_is_overridden`` guard, did not) -- it necessarily passes both before and after.
    """
    k = Kernel()
    k.tokens = _SaferAuthority(secret=b"s" * 32, quota=100, ttl_sec=300)
    ctx = ExecutionContext("ep", "w", "forbidden/**", risk_snapshot=0.1)
    tok = k.tokens.issue(ctx)
    assert tok is not None

    ok = k.consume(tok, "forbidden/**")
    assert ok is False, "the subclass's own refusal must be honoured through Kernel.consume"
    denied = [r for r in k.audit.records() if r.action == "token_quota_denied"]
    assert denied
    assert "reason" not in denied[-1].payload, (
        "no cause is invented when the public override decided -- the private helper is bypassed "
        "entirely by the guard, so there is nothing for it to report"
    )

    # positive control: an allowed scope still works correctly through the subclass's delegation
    allowed_ctx = ExecutionContext("ep", "w", "workspace/**", risk_snapshot=0.1)
    tok2 = k.tokens.issue(allowed_ctx)
    assert tok2 is not None
    assert k.consume(tok2, "workspace/**") is True


class _CustomValidUnlockedAuthority(TokenAuthority):
    """Overrides ONLY the private DECISION method ``_valid_unlocked`` (not the public ``consume``) --
    an integrator adding an extra business-rule check the base class knows nothing about. Refuses any
    spend at scope ``quarantine/**``, on top of every base check."""

    def _valid_unlocked(self, token, scope, action="", args_digest="", episode_id=None,
                        agent_id=None, expected_kind=ScopeKind.RESOURCE) -> bool:
        if scope == "quarantine/**":
            return False
        return super()._valid_unlocked(token, scope, action, args_digest, episode_id, agent_id,
                                        expected_kind)


def test_subclass_overriding_valid_unlocked_wins_and_reason_is_none_not_relabelled():
    """(5d) A subclass overriding the private ``_valid_unlocked`` (not the public ``consume``) has
    its verdict HONOURED via ``TokenAuthority._consume_with_reason``'s own override-detection
    (``type(self)._valid_unlocked is not TokenAuthority._valid_unlocked``), and the reported reason
    is None -- NOT relabelled with one of the closed-vocabulary base-class codes, because the base
    class cannot know WHY the subclass's own ``_valid_unlocked`` refused.

    PASSES AT HEAD BY DESIGN: at HEAD, ``TokenAuthority.consume`` already called
    ``self._valid_unlocked(...)`` via ordinary Python method dispatch, so a subclass override was
    already honoured, and the generic denial path never carried a reason regardless of WHO decided
    it. Only the LABEL machinery (whose absence this test also checks) is new.
    """
    k = Kernel()
    k.tokens = _CustomValidUnlockedAuthority(secret=b"q" * 32, quota=100, ttl_sec=300)
    ctx = ExecutionContext("ep", "w", "quarantine/**", risk_snapshot=0.1)
    tok = k.tokens.issue(ctx)
    assert tok is not None

    ok = k.consume(tok, "quarantine/**")
    assert ok is False
    denied = [r for r in k.audit.records() if r.action == "token_quota_denied"]
    assert denied
    assert "reason" not in denied[-1].payload, "subclass verdict must not be relabelled with a base reason"

    allowed_ctx = ExecutionContext("ep", "w", "workspace/**", risk_snapshot=0.1)
    tok2 = k.tokens.issue(allowed_ctx)
    assert tok2 is not None
    assert k.consume(tok2, "workspace/**") is True


# =================================================================================================
# 6. ANTI-ORACLE PIN
# =================================================================================================

class _PreSpendingKernel(Kernel):
    """Simulates a spend-refused-AFTER-a-successful-mint: right after minting, it spends the SAME
    quota unit itself with the exact params ``authorize_call`` is about to use, so
    ``authorize_call``'s own spend deterministically hits ``quota_exhausted`` -- forcing exactly the
    SPEND-refusal path this pin needs (every scenario in ``test_denial_boundary_model_facing.py`` is
    a MINT-side refusal; none exercises the spend side this diff actually changed).
    """

    def authorize(self, ctx: ExecutionContext, **kw):
        tok = super().authorize(ctx, **kw)
        if tok is not None:
            super().consume(tok, ctx.scope, 1, action=ctx.action, args_digest=ctx.args_digest,
                            episode_id=ctx.episode_id, agent_id=ctx.agent_id,
                            expected_kind=ScopeKind.CAPABILITY)
        return tok


def test_spend_refusal_reason_reaches_audit_but_not_the_model_facing_exception():
    """(6i) ANTI-ORACLE PIN: the new closed-vocabulary SPEND reason codes must reach the
    operator-only ``call_blocked`` audit record but NEVER the model-facing ``KeelDenied`` exception --
    ``str(e)`` / ``.reason`` must stay the SAME per-adapter constant regardless of cause, exactly as
    ``test_denial_boundary_model_facing.py`` already pins for the three pre-existing MINT-side causes
    (policy/kill/rate). This drives a SPEND refusal specifically (see ``_PreSpendingKernel``) and
    cross-checks it against an entirely different, pre-existing MINT-side refusal (rate-limit) on a
    fresh kernel, to prove the invariant holds ACROSS layers, not merely within one.

    FAILS AT HEAD: at HEAD, ``keel/integrations/_gate.py``'s spend-refusal site had no cause to
    report at all and recorded the HARD-CODED placeholder ``"consume_refused"`` -- never
    ``"quota_exhausted"`` -- so the audit-side assertion below fails there.
    """
    from keel.integrations import generic_adapter
    from keel.integrations._gate import KeelDenied

    k = _PreSpendingKernel()

    def tool(path: str) -> str:  # pragma: no cover - never reached on deny
        return path

    gated = generic_adapter.gate(k, tool, name="reader", episode_id="ep")
    with pytest.raises(KeelDenied) as ei:
        gated("workspace/report.txt")
    exc = ei.value

    blocked = [r for r in k.audit.records() if r.action == "call_blocked"]
    assert blocked, "expected a call_blocked audit record"
    spend_blocked = [r for r in blocked if r.payload.get("reason") == "quota_exhausted"]
    assert spend_blocked, f"expected a quota_exhausted call_blocked record; got {[r.payload for r in blocked]}"

    spend_text = str(exc)
    spend_reason_attr = exc.reason
    assert spend_text == "keel denied 'reader': kernel refused generic tool call"
    assert spend_reason_attr == "kernel refused generic tool call"

    # cross-check: an entirely different, MINT-side refusal cause (rate-limit) on a fresh kernel must
    # yield the SAME caller-visible text/reason -- the caller cannot distinguish spend vs mint, or
    # WHICH cause, from what reaches it.
    k2 = Kernel(config=KernelConfig(token_quota=100, rate_limit_per_minute=0), policy=GateChain([]))

    def tool2(path: str) -> str:  # pragma: no cover - never reached on deny
        return path

    gated2 = generic_adapter.gate(k2, tool2, name="reader", episode_id="ep")
    with pytest.raises(KeelDenied) as ei2:
        gated2("workspace/report.txt")
    assert str(ei2.value) == spend_text
    assert ei2.value.reason == spend_reason_attr

    mint_blocked = [r for r in k2.audit.records() if r.action == "call_blocked"]
    assert mint_blocked and mint_blocked[-1].payload.get("reason") == "rate_limit"
    # positive control / non-vacuity: the AUDIT does still distinguish the two causes, even though
    # the model-facing text does not.
    assert mint_blocked[-1].payload.get("reason") != spend_blocked[-1].payload.get("reason")


def _is_keel_denied_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    if isinstance(f, ast.Name):
        return f.id == "KeelDenied"
    return isinstance(f, ast.Attribute) and f.attr == "KeelDenied"


def test_no_keel_denied_raise_site_interpolates_the_spend_reason():
    """(6ii) Source-level ANTI-ORACLE pin: no ``raise KeelDenied(...)`` anywhere in
    ``keel/keel/integrations/`` may thread ``spend_reason`` (the variable this diff introduces at the
    ``_gate.py`` spend-refusal site) or a ``_consume_with_reason`` call/result into the model-facing
    exception. Walks the AST of every raise-KeelDenied call's ENTIRE argument subtree (not just the
    top-level node, and covering both positional args and keyword values via ``ast.walk``) so a
    nested expression -- an f-string, a ternary, a dict literal -- burying the reference still trips
    this.

    PASSES AT HEAD BY DESIGN: this diff never added a NEW ``raise KeelDenied`` call site (only
    changed the AUDIT-record payload construction inside ``authorize_call``, which is not a raise
    site) and no EXISTING raise site anywhere in the package ever referenced ``spend_reason`` or
    ``_consume_with_reason`` in either version -- this is a forward-looking regression pin, true at
    both HEAD and post-fix, guarding against a future change threading the new variable across the
    boundary.
    """
    root = pathlib.Path(__file__).resolve().parents[1] / "keel" / "integrations"
    forbidden_names = {"spend_reason", "_consume_with_reason"}
    offenders: list[tuple[str, str, str]] = []
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or node.exc is None or not _is_keel_denied_call(node.exc):
                continue
            for sub in ast.walk(node.exc):
                if isinstance(sub, ast.Name) and sub.id in forbidden_names:
                    offenders.append((path.name, "Name", sub.id))
                elif isinstance(sub, ast.Attribute) and sub.attr in forbidden_names:
                    offenders.append((path.name, "Attribute", sub.attr))
    assert offenders == [], f"a KeelDenied raise site threads the spend reason: {offenders}"


# =================================================================================================
# 7. CLOSED VOCABULARY PIN
# =================================================================================================

def test_tokens_reason_codes_are_closed_vocabulary_string_constants():
    """(7) CLOSED VOCABULARY PIN: every reason string ``_invalid_reason`` / ``_consume_with_reason``
    can return must be a literal ``ast.Constant`` string -- never an f-string (``JoinedStr``), a
    concatenation (``BinOp``), or ARBITRARY variable -- so no caller-supplied or token-derived data
    can ever enter an audit reason.

    ONE deliberate, narrowly-verified exception: ``_consume_with_reason`` has one
    ``return False, reason`` site where ``reason`` is a bare ``Name``, not a literal -- but that name
    is verified (by walking ``_consume_with_reason``'s own ``Assign`` nodes) to be a direct,
    unmodified pass-through of ``self._invalid_reason(...)``'s result and NOTHING else. That call's
    own return sites are independently checked (immediately below) to be Constants-or-None, so the
    pass-through cannot smuggle in new data -- it only forwards a value already drawn from the closed
    set. Any OTHER Name, or any BinOp/JoinedStr/Call, fails this test.

    SCOPE, stated because "no caller data can EVER enter an audit reason" would overclaim what an
    AST test over ONE class can establish (verify-leg finding): this pin covers ``TokenAuthority``'s
    OWN source. A SUBCLASS overriding ``_invalid_reason`` could return arbitrary strings, which
    ``_consume_with_reason``'s pass-through would then forward into the audit. That is not a hole in
    the shipped code -- no such subclass exists in-tree -- but the guarantee is "this class cannot",
    not "no code can". The complementary defence is the boundary test below: whatever a reason
    string contains, it never reaches the model-facing channel.

    Also pins the EXACT set of 19 codes (the 14 from ``_invalid_reason`` plus the 5 additional ones
    ``_consume_with_reason`` returns directly: ``kill_active``, ``kill_check_error``,
    ``amount_not_integer``, ``amount_non_positive``, ``insufficient_quota``) so adding one is a
    deliberate, reviewed act. ``amount_non_finite`` is deliberately NOT in this set: it is a
    KERNEL-level-only reason (``keel/kernel/kernel.py``), never produced inside ``tokens.py``.

    FAILS AT HEAD: neither ``_invalid_reason`` nor ``_consume_with_reason`` exists in ``tokens.py``
    at HEAD, so the function lookup below finds nothing and ``found_codes`` stays empty.
    """
    from keel.kernel import tokens as tokens_mod

    tree = ast.parse(inspect.getsource(tokens_mod))
    functions = {
        node.name: node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in ("_invalid_reason", "_consume_with_reason")
    }
    assert set(functions) == {"_invalid_reason", "_consume_with_reason"}, (
        f"expected both functions to exist in tokens.py; found {sorted(functions)} -- either the fix "
        "has not landed, or the module was refactored and this pin needs review"
    )

    found_codes: set[str] = set()

    # --- _invalid_reason: every `return` is a bare Constant (string or None). -----------------
    invalid_reason_fn = functions["_invalid_reason"]
    for node in ast.walk(invalid_reason_fn):
        if not isinstance(node, ast.Return):
            continue
        value = node.value
        assert isinstance(value, ast.Constant) and (value.value is None or isinstance(value.value, str)), (
            f"_invalid_reason has a non-constant return: {ast.dump(value)}"
        )
        if isinstance(value.value, str):
            found_codes.add(value.value)

    # --- _consume_with_reason: every `return` is a 2-tuple (bool, reason). reason must be a bare
    # Constant, or a Name verified as a direct pass-through of self._invalid_reason(...)'s result. --
    consume_fn = functions["_consume_with_reason"]

    invalid_reason_aliases: set[str] = set()
    for node in ast.walk(consume_fn):
        if not isinstance(node, ast.Assign):
            continue
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        call = node.value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "_invalid_reason"):
            invalid_reason_aliases.add(node.targets[0].id)

    for node in ast.walk(consume_fn):
        if not isinstance(node, ast.Return):
            continue
        value = node.value
        assert isinstance(value, ast.Tuple) and len(value.elts) == 2, (
            f"_consume_with_reason has a non-2-tuple return: {ast.dump(value)}"
        )
        reason_expr = value.elts[1]
        if isinstance(reason_expr, ast.Constant):
            assert reason_expr.value is None or isinstance(reason_expr.value, str), (
                f"non-string, non-None reason constant: {ast.dump(reason_expr)}"
            )
            if isinstance(reason_expr.value, str):
                found_codes.add(reason_expr.value)
        elif isinstance(reason_expr, ast.Name):
            assert reason_expr.id in invalid_reason_aliases, (
                f"_consume_with_reason returns a bare Name {reason_expr.id!r} that is not a verified "
                "pass-through of self._invalid_reason(...) -- could carry non-constant data"
            )
            # a verified pass-through only forwards values already accounted for above.
        else:
            raise AssertionError(
                f"_consume_with_reason reason must be Constant or a verified Name pass-through, got "
                f"{type(reason_expr).__name__}: {ast.dump(reason_expr)}"
            )

    expected = {
        "authority_revoked", "token_unknown", "signature_invalid", "token_malformed",
        "token_type_invalid",
        "scope_mismatch",
        "scope_kind_mismatch", "episode_mismatch", "agent_mismatch", "action_mismatch",
        "args_digest_mismatch", "ttl_expired", "quota_inflation_tamper", "quota_exhausted",
        "kill_active", "kill_check_error", "amount_not_integer", "amount_non_positive",
        "insufficient_quota",
    }
    assert found_codes == expected, f"closed vocabulary drifted: {found_codes ^ expected}"
