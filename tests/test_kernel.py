"""Kernel invariant tests — the trusted core must hold these or nothing above it is safe."""

from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path

import pytest

from keel.kernel import (
    AuditChain,
    ConstraintGate,
    ExecutionContext,
    Gate,
    GateChain,
    GateDecision,
    GateOutcome,
    GateRequest,
    Kernel,
    KillLevel,
    KillSwitch,
    KillSwitchGate,
    ManualClock,
    RiskGate,
    RiskSignal,
    TokenAuthority,
    TokenGate,
    default_chain,
)


# --- token authority ---------------------------------------------------------

def test_token_issue_validate_consume():
    clock = ManualClock()
    auth = TokenAuthority(secret=b"k" * 32, clock=clock, quota=2, ttl_sec=300)
    ctx = ExecutionContext(episode_id="ep1", agent_id="w1", scope="src/**")
    tok = auth.issue(ctx)
    assert auth.validate(tok.token_id, "src/**")
    assert not auth.validate(tok.token_id, "other/**")  # scope mismatch
    assert auth.consume(tok.token_id, "src/**")
    assert auth.consume(tok.token_id, "src/**")
    assert not auth.consume(tok.token_id, "src/**")  # quota exhausted


def test_token_ttl_expiry():
    clock = ManualClock()
    auth = TokenAuthority(clock=clock, ttl_sec=100)
    tok = auth.issue(ExecutionContext("ep", "w", "s"))
    assert auth.validate(tok.token_id, "s")
    clock.advance(101)
    assert not auth.validate(tok.token_id, "s")


def test_forged_signature_rejected():
    auth = TokenAuthority(secret=b"a" * 32)
    tok = auth.issue(ExecutionContext("ep", "w", "s"))
    tok.signature = "deadbeef"  # tamper
    assert not auth.validate(tok.token_id, "s")


def test_revoke_all_invalidates_tokens():
    auth = TokenAuthority()
    tok = auth.issue(ExecutionContext("ep", "w", "s"))
    assert auth.validate(tok.token_id, "s")
    auth.revoke_all()
    assert not auth.validate(tok.token_id, "s")
    assert not auth.consume(tok.token_id, "s")


# --- audit chain -------------------------------------------------------------

def test_audit_chain_links_and_verifies():
    chain = AuditChain()
    chain.append("ep", "C", "a", {"x": 1})
    chain.append("ep", "C", "b", {"y": 2})
    assert len(chain) == 2
    assert chain.verify()


def test_audit_tamper_detected():
    chain = AuditChain()
    chain.append("ep", "C", "a", {"x": 1})
    chain.append("ep", "C", "b", {"y": 2})
    chain._records[0].payload["x"] = 999  # retroactive edit
    assert not chain.verify()


def test_audit_persist_and_reload(tmp_path: Path):
    p = tmp_path / "audit.jsonl"
    chain = AuditChain(p)
    chain.append("ep", "C", "a", {"x": 1})
    chain.append("ep", "C", "b", {"y": 2})
    tail = chain.tail_hash
    reloaded = AuditChain(p)
    assert reloaded.load_and_verify()
    assert reloaded.tail_hash == tail
    assert len(reloaded) == 2


# --- kill switch -------------------------------------------------------------

def test_kill_graded_effects():
    k = KillSwitch()
    assert not k.is_frozen
    k.trigger(KillLevel.FREEZE, "drift")
    assert k.is_frozen and not k.quota_zeroed
    k.trigger(KillLevel.QUOTA_ZERO, "breach")
    assert k.quota_zeroed
    k.trigger(KillLevel.NETWORK_CUT, "exfil")
    assert k.network_cut


def test_kill_enforcer_fires():
    fired = []
    k = KillSwitch()
    k.register_enforcer(lambda lvl, reason: fired.append((lvl, reason)))
    k.trigger(KillLevel.QUOTA_ZERO, "x")
    assert fired == [(KillLevel.QUOTA_ZERO, "x")]


# --- policy gate chain -------------------------------------------------------

def test_default_chain_denies_without_token():
    chain = default_chain()
    req = GateRequest("ep", "w", resource="tool.write", has_token=False)
    d = chain.evaluate(req)
    assert d.outcome is GateOutcome.DENY and d.gate == "token"


def test_default_chain_allows_with_token_low_risk():
    chain = default_chain()
    req = GateRequest("ep", "w", resource="tool.write", has_token=True, risk=0.1)
    assert chain.evaluate(req).outcome is GateOutcome.ALLOW


def test_kill_gate_short_circuits():
    chain = default_chain()
    req = GateRequest("ep", "w", resource="x", has_token=True, risk=0.0)
    assert chain.evaluate(req, killed=True).outcome is GateOutcome.DENY


def test_constraint_denylist_wins():
    chain = GateChain([ConstraintGate(denylist={"honeypot.egress"})])
    req = GateRequest("ep", "w", resource="honeypot.egress", has_token=True, requires_token=False)
    assert chain.evaluate(req).outcome is GateOutcome.DENY


def test_gatechain_rejects_denylist_constraint_after_riskgate():
    with pytest.raises(ValueError, match="order hazard"):
        GateChain([RiskGate(), ConstraintGate(denylist={"honeypot.egress"})])


def test_gatechain_rejects_denylist_constraint_added_after_riskgate_via_add():
    chain = GateChain([RiskGate()])
    with pytest.raises(ValueError, match="order hazard"):
        chain.add(ConstraintGate(denylist={"x"}))


def test_gatechain_allows_denylist_constraint_before_riskgate():
    chain = GateChain([ConstraintGate(denylist={"honeypot.egress"}), RiskGate()])
    req = GateRequest(
        "ep", "w", resource="honeypot.egress", has_token=True, requires_token=False, risk=0.85
    )
    assert chain.evaluate(req).outcome is GateOutcome.DENY


def test_gatechain_rejects_allowlist_only_constraint_after_riskgate():
    with pytest.raises(ValueError, match="order hazard"):
        GateChain([RiskGate(), ConstraintGate(allowlist=["src/**"])])


def test_gatechain_rejects_killswitch_after_riskgate():
    with pytest.raises(ValueError, match="order hazard"):
        GateChain([RiskGate(), KillSwitchGate()])


def test_gatechain_rejects_token_after_riskgate():
    with pytest.raises(ValueError, match="order hazard"):
        GateChain([RiskGate(), TokenGate()])


def test_gatechain_rejects_multiple_riskgates():
    with pytest.raises(ValueError, match="order hazard"):
        GateChain([
            ConstraintGate(denylist={"x"}),
            RiskGate(escalate_at=0.9, deny_at=0.99),
            RiskGate(escalate_at=0.5, deny_at=0.8),
        ])


def test_gatechain_allows_single_riskgate_last():
    chain = GateChain([ConstraintGate(denylist={"honeypot.egress"}), RiskGate()])
    req = GateRequest("ep", "w", resource="src/a.py", has_token=True, requires_token=False, risk=0.1)
    assert chain.evaluate(req).outcome is GateOutcome.ALLOW


def test_gatechain_rejects_custom_escalate_capable_gate_after_a_denygate():
    class _CustomEscalateGate(Gate):
        name = "custom_escalate"
        can_escalate = True

        def evaluate(self, req, *, killed, quota_zeroed):
            return GateDecision(GateOutcome.ESCALATE, "custom escalate", self.name)

    with pytest.raises(ValueError, match="order hazard"):
        GateChain([_CustomEscalateGate(), ConstraintGate(denylist={"x"})])


# --- kernel facade integration ----------------------------------------------

def test_kernel_authorize_and_audit():
    clock = ManualClock()
    k = Kernel(clock=clock)
    ctx = ExecutionContext("ep", "w", "src/**", risk_snapshot=0.1)
    tok = k.authorize(ctx)
    assert tok is not None
    assert k.consume(tok, "src/**")
    assert k.verify()
    # audit recorded both issue and consume
    actions = [r.action for r in k.audit.records()]
    assert "token_issued" in actions and "token_quota_consumed" in actions


def test_kernel_verify_fails_closed_on_audit_merkle_length_fork():
    """Kernel.verify() must fail closed when audit and merkle lengths diverge.

    record() mirrors each audit append into merkle non-transactionally. If
    merkle.append raises after audit.append succeeds, the chain forks
    (len(audit) > len(merkle)). Pre-fix verify() only delegated to
    audit.verify() and returned True on that fork; post-fix it must return False.
    """
    # Positive: consistent mirror stays verify-True.
    k_ok = Kernel(secret=b"x", audit_path=None)
    k_ok.record("e0", "a", "ok")
    k_ok.record("e1", "a", "ok")
    assert len(k_ok.audit) == len(k_ok.merkle) == 2
    assert k_ok.verify() is True

    # Negative: inject merkle.append failure to create a half-success fork.
    def _failing_append(_data):
        raise RuntimeError("injected merkle.append failure")

    k = Kernel(secret=b"x", audit_path=None)
    k.record("e0", "a", "ok")
    k.merkle.append = _failing_append
    try:
        k.record("e1", "a", "ok")
    except RuntimeError:
        pass
    assert len(k.audit) == 2
    assert len(k.merkle) == 1
    assert k.audit.verify() is True  # chain alone still intact
    assert k.verify() is False       # facade must see the fork


def test_kernel_kill_blocks_authorization():
    k = Kernel()
    k.trigger_kill(KillLevel.FREEZE, "manual")
    tok = k.authorize(ExecutionContext("ep", "w", "s"))
    assert tok is None  # frozen -> no new tokens
    assert k.verify()


def test_kernel_quota_zero_revokes_outstanding_tokens():
    k = Kernel()
    tok = k.authorize(ExecutionContext("ep", "w", "s"))
    assert tok is not None
    k.trigger_kill(KillLevel.QUOTA_ZERO, "breach")
    # outstanding token no longer spendable
    assert not k.consume(tok, "s")


def test_kernel_high_risk_denied_token():
    k = Kernel()
    tok = k.authorize(ExecutionContext("ep", "w", "s", risk_snapshot=0.99))
    assert tok is None


@pytest.mark.parametrize("bad_risk", [float("nan"), float("-inf"), float("inf")])
def test_kernel_non_finite_risk_denied_token(bad_risk):
    """A non-finite risk_snapshot must FAIL CLOSED at the mint syscall (deep-pass #20 regression pin).

    Sim-user reality-test found a fail-OPEN: `nan > ceiling` and `-inf > ceiling` are both False, so a
    NaN or -inf risk_snapshot slipped past the `> max_risk_for_token` ceiling and minted a token — while the
    policy RiskGate (bare `math.isfinite`) already fail-closed on the same class. `risk_snapshot` is
    caller-supplied and NOT clamped (unlike aggregate_risk), so the TCB syscall must not trust it. This guard
    shares RiskGate's fail-closed INTENT; detection is `_is_non_finite`, which catches the OverflowError a
    huge int raises through `math.isfinite`, so a legitimate big int is treated as finite (admitted). +inf is
    parametrized too even though it was ALREADY ceiling-denied pre-fix (as
    `risk_too_high`): it pins that the new guard fires BEFORE the ceiling, giving the one diagnosable
    `risk_non_finite` reason for EVERY non-finite (removing the value-specific labelling).
    """
    k = Kernel()
    assert not math.isfinite(bad_risk)  # sanity: all three cases are genuinely non-finite
    ctx = ExecutionContext("ep", "w", "src/**", risk_snapshot=bad_risk)
    tok = k.authorize(ctx, quota=1)
    assert tok is None, f"non-finite risk {bad_risk!r} minted a token (fail-open)"
    # the denial is audited with the distinct, diagnosable reason (not the generic risk_too_high)
    denials = [r for r in k.audit.records() if r.action == "token_denied"]
    assert denials and denials[-1].payload.get("reason") == "risk_non_finite"
    # control: a finite in-band risk on the SAME kernel state still mints (guard is not over-broad)
    ok = k.authorize(ExecutionContext("ep", "w", "src/**", risk_snapshot=0.1), quota=1)
    assert ok is not None


@pytest.mark.parametrize("bad", [float("nan"), float("-inf"), float("inf")])
@pytest.mark.parametrize("param", ["quota", "ttl_sec"])
def test_kernel_non_finite_mint_param_denied(param, bad):
    """A non-finite quota/ttl_sec must FAIL CLOSED at the mint syscall (deep-pass #20 regression pin).

    quota/ttl_sec are typed int but unenforced at runtime. The fail-OPEN is NaN- or +inf-specific (NOT
    "every non-finite"): a NaN or +inf quota makes TokenAuthority's `remaining < amount` deduct False ->
    unbounded spend, and a NaN or +inf ttl makes `now - issued >= ttl` False -> a never-expiring token.
    (-inf is already fail-CLOSED — a -inf quota gives `remaining <= 0` = a dead token, a -inf ttl expires
    immediately, per kernel.py; it is parametrized here only to pin that the guard denies it uniformly.)
    Reject ANY non-finite at the mint boundary for one diagnosable reason.
    """
    k = Kernel()
    ctx = ExecutionContext("ep", "w", "src/**", risk_snapshot=0.1)
    tok = k.authorize(ctx, **{param: bad})
    assert tok is None, f"non-finite {param}={bad!r} minted a token (fail-open)"
    denials = [r for r in k.audit.records() if r.action == "token_denied"]
    assert denials and denials[-1].payload.get("reason") == f"{'quota' if param == 'quota' else 'ttl'}_non_finite"
    # control: finite values on the same kernel still mint
    assert k.authorize(ctx, quota=3, ttl_sec=300) is not None


@pytest.mark.parametrize("bad", [float("nan"), float("-inf"), float("inf")])
def test_kernel_non_finite_spend_amount_denied(bad):
    """A non-finite consume() amount must FAIL CLOSED at the spend syscall (deep-pass #20 regression pin).

    The fail-OPEN is NaN-specific: `amount <= 0 or remaining < amount` is False for a NaN amount (sibling of
    the negative-amount `amount <= 0` guard already in TokenAuthority), so the deduct `remaining - amount`
    poisons the quota shadow to NaN and the token spends without bound. (±inf amount is ALREADY refused by
    that predicate — `-inf <= 0` and `remaining < +inf` are both True — and is parametrized here only to pin
    that this guard denies it uniformly.) Refuse ANY non-finite before the deduct.
    """
    k = Kernel()
    tok = k.authorize(ExecutionContext("ep", "w", "src/**", risk_snapshot=0.1), quota=2)
    assert tok is not None
    assert k.consume(tok, "src/**", amount=bad) is False, f"non-finite amount={bad!r} spent (fail-open)"
    denials = [r for r in k.audit.records() if r.action == "token_quota_denied"]
    assert denials and denials[-1].payload.get("reason") == "amount_non_finite"
    # control: the token is untouched — a normal finite spend still works and quota is intact
    assert k.consume(tok, "src/**", amount=1) is True
    assert k.consume(tok, "src/**", amount=1) is True  # quota was 2, both finite spends succeed


@pytest.mark.parametrize("bad", [Decimal("-Infinity"), Decimal("Infinity"), Decimal("NaN"), Decimal("sNaN")])
def test_kernel_non_finite_exotic_numeric_denied(bad):
    """A non-finite EXOTIC numeric (Decimal, not a Python float) must ALSO fail closed at mint/spend
    (deep-pass #20 recheck regression pin — the xAI + Google VERIFY legs caught this class after the first fix).

    An earlier `isinstance(x, float)` prefilter trusted the caller's numeric TYPE and left a real, if exotic,
    fail-OPEN: `Decimal("-Infinity")` is not a float, so it slipped the prefilter and — since it compares
    `< max_risk_for_token` (ordered, unlike NaN) — MINTED a token (grounded live). `Decimal("NaN")` instead
    RAISED InvalidOperation on the ordering, and `Decimal("sNaN")` (signaling NaN) raised ValueError on the
    `__float__` conversion — both uncaught-TCB-crash vectors. The finiteness-based `_is_non_finite` predicate
    (via `math.isfinite` through `__float__`, catching ValueError for sNaN) rejects the would-mint and both
    would-crash cases, without an isinstance filter (see its docstring for the boundary cases it treats).
    """
    k = Kernel()
    # risk: was a mint (Decimal -inf) or a crash (Decimal NaN); now a clean, audited deny.
    tok = k.authorize(ExecutionContext("ep", "w", "src/**", risk_snapshot=bad), quota=1)
    assert tok is None, f"exotic non-finite risk {bad!r} minted a token (fail-open)"
    denials = [r for r in k.audit.records() if r.action == "token_denied"]
    assert denials and denials[-1].payload.get("reason") == "risk_non_finite"
    # quota and (on a healthy token) spend amount reject the same exotic class.
    assert k.authorize(ExecutionContext("ep", "w", "src/**", risk_snapshot=0.1), quota=bad) is None
    good = k.authorize(ExecutionContext("ep", "w", "src/**", risk_snapshot=0.1), quota=2)
    assert good is not None
    assert k.consume(good, "src/**", amount=bad) is False, f"exotic non-finite amount {bad!r} spent"
    # control: a FINITE Decimal is NOT rejected by this finiteness guard (it checks value, not type) —
    # it passes the guard, then the ordinary in-band ceiling admits it, so a token still mints.
    assert k.authorize(ExecutionContext("ep", "w", "src/**", risk_snapshot=Decimal("0.1")), quota=1) is not None


def test_kernel_finite_non_integer_amount_rejected_integer_contract():
    """A FINITE non-integer `amount` must be REFUSED at the spend syscall (bugs.log #8 — CLOSED here).

    `amount` is a quota COUNT typed `int`, but a finite non-integer NUMERIC (float `0.5`, Decimal, Fraction) is
    `math.isfinite`-True so it PASSED the non-finite guard, then defeated the quota count ceiling:
    `amount=0.5` deducted 0.5 in TokenAuthority.consume, so a quota=2 token completed FOUR spends (a 2x count
    bypass; `0.01` -> 100x) and drifted the `dict[str, int]` `_remaining` shadow off int. (A `bool` amount does
    neither — `True` spends exactly 1, `False` dies on `amount <= 0` — but is refused all the same as a
    non-`int` type: a boolean is not a count.) The exact-int contract (`type(amount) is int`) now refuses every
    such value fail-closed + audited.

    This test ALSO checks the denial record does not crash the audit chain: the rejected exotic `amount` is
    repr()-serialized to a str BEFORE it is recorded, so #8 ELIMINATES this path's original #7 crash surface
    (a RAW exotic `amount` reaching the post-consume record) rather than preserving it — the denial no longer
    reaches a raw exotic at all. The audit chain's `default=str` robustness (bugs.log #7) is still exercised
    elsewhere, by the kill-active early-out test below (which records a RAW exotic amount) and
    test_redteam_audit.py::test_exotic_payload_round_trips_persist_load_verify."""
    k = Kernel()
    tok = k.authorize(ExecutionContext("ep", "w", "src/**", risk_snapshot=0.1), quota=5)
    assert tok is not None
    ok = k.consume(tok, "src/**", amount=Decimal("2"))    # finite integer-VALUED exotic: still not a Python int
    assert ok is False                                    # bugs.log #8: refused (no numeric-TYPE trust)
    rec = k.audit.records()[-1]
    assert rec.action == "token_quota_denied"
    assert rec.payload["reason"] == "amount_not_integer"
    assert rec.payload["amount"] == repr(Decimal("2"))    # exotic repr()-serialized; the denial record must not crash
    assert k.audit.verify() is True                       # bugs.log #7: audit chain intact through the exotic-amount denial
    # control: the refused spend left the token UNTOUCHED — a normal integer spend still works.
    assert k.consume(tok, "src/**", amount=1) is True


def test_kernel_fractional_amount_cannot_bypass_the_quota_count_ceiling():
    """bugs.log #8 core security property: a fractional `amount` must not multiply a token's action budget.

    Probe-grounded pre-fix: `consume(amount=Decimal("0.5"))` on a quota=2 token succeeded FOUR times (the
    predicate `amount <= 0 or remaining < amount` is False for 0.5, and `remaining - 0.5` deducts a fraction),
    a 2x count-ceiling bypass (`0.01` -> 100x). Now every finite non-integer amount is refused fail-closed, so
    a quota=N token yields at most N integer spends and the authoritative `_remaining` shadow never leaves int.
    """
    from fractions import Fraction
    k = Kernel()
    tok = k.authorize(ExecutionContext("ep", "w", "src/**", risk_snapshot=0.1), quota=2)
    assert tok is not None
    # every finite non-integer (fraction, float, integer-VALUED float/Decimal, bool) is refused; none deducts.
    for bad in [Decimal("0.5"), 0.5, Fraction(1, 2), 2.0, Decimal("2"), True]:
        assert k.consume(tok, "src/**", amount=bad) is False, f"non-integer amount {bad!r} spent (count bypass)"
        rec = k.audit.records()[-1]
        assert rec.action == "token_quota_denied" and rec.payload["reason"] == "amount_not_integer"
        assert rec.payload["amount"] == repr(bad)         # exotic repr()-serialized, never the raw object
    assert k.audit.verify() is True                       # none of the exotic-amount denials crashed the audit chain
    # the integer count ceiling holds EXACTLY: quota=2 -> exactly two integer spends, then exhausted (no slack).
    assert k.consume(tok, "src/**", amount=1) is True
    assert k.consume(tok, "src/**", amount=1) is True
    assert k.consume(tok, "src/**", amount=1) is False    # exhausted at the integer ceiling
    # the authoritative remaining shadow never drifted off int (dict[str, int] contract preserved).
    assert all(type(v) is int for v in k.tokens._remaining.values())


def test_token_authority_consume_enforces_integer_amount_at_the_deduct_chokepoint():
    """bugs.log #8 chokepoint ([[fix-at-chokepoint-not-surface]]): TokenAuthority.consume — the deduct
    authority every spend path funnels through, INCLUDING the exported check_caveats() macaroon/A2A path
    (caveats.py) which calls it DIRECTLY, around Kernel.consume's guard — must itself refuse a non-integer
    amount. A finite non-int fractionally deducts and bypasses the count ceiling; a non-finite one poisons the
    shadow. The exact-int guard at the deduct fails closed for both, so no caller can fractional-bypass.
    """
    from keel.kernel.tokens import TokenAuthority
    from keel.kernel.types import ScopeKind
    from fractions import Fraction
    ta = TokenAuthority(secret=b"k" * 32, quota=2)
    ctx = ExecutionContext(episode_id="ep1", agent_id="a1", scope="res/x", action="", args_digest="")
    tok = ta.issue(ctx, quota=2)
    for bad in [Decimal("0.5"), 0.5, Fraction(1, 2), 2.0, Decimal("2"), True, float("nan"), float("inf")]:
        assert ta.consume(tok.token_id, "res/x", amount=bad, expected_kind=ScopeKind.RESOURCE) is False, \
            f"non-int amount {bad!r} deducted at the chokepoint"
    # the integer count ceiling holds EXACTLY and the shadow never left int (dict[str, int] contract).
    assert ta.consume(tok.token_id, "res/x", amount=1, expected_kind=ScopeKind.RESOURCE) is True
    assert ta.consume(tok.token_id, "res/x", amount=1, expected_kind=ScopeKind.RESOURCE) is True
    assert ta.consume(tok.token_id, "res/x", amount=1, expected_kind=ScopeKind.RESOURCE) is False
    assert all(type(v) is int for v in ta._remaining.values())


def test_kernel_exotic_amount_when_kill_active_does_not_crash_the_audit_record():
    """An exotic `amount` on the KILL-ACTIVE early-out must not crash the audit chain (bugs.log #7, path b).
    When a kill is already active, consume() records the refusal at the kill-active early-out BEFORE the
    finiteness guard runs, so an exotic Decimal amount hit the raw-amount record and crashed json.dumps
    (even a non-finite one — the guard that repr()s it is downstream of this early-out). The default=str
    root fix records the refusal robustly; the DENY behaviour (return False) is unchanged."""
    k = Kernel()
    tok = k.authorize(ExecutionContext("ep", "w", "src/**", risk_snapshot=0.1), quota=5)
    assert tok is not None
    k.trigger_kill(KillLevel.FREEZE, "test")              # kill active -> the early-out records first
    ok = k.consume(tok, "src/**", amount=Decimal("NaN"))  # pre-fix: TypeError crash at the kill-active record
    assert ok is False                                    # spend refused under the active kill (unchanged)
    assert k.audit.verify() is True
    rec = k.audit.records()[-1]
    assert rec.action == "token_quota_denied"
    assert rec.payload["reason"] == "kill_active"         # refused for the kill, not the amount (early-out)
    assert rec.payload["amount"].is_nan()                 # raw exotic retained; serialization no longer crashes


def test_kernel_risk_aggregation_weights_trusted():
    k = Kernel()
    # trusted high + untrusted low -> the trusted signal is a FLOOR (TCB red-team fix): a low untrusted
    # signal cannot dilute it below its own level, so the result sits AT the trusted score.
    r = k.aggregate_risk([
        RiskSignal("T", 0.8, "x", trusted=True),
        RiskSignal("U", 0.2, "y", trusted=False),
    ])
    assert r == 0.8


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_token_authority_repr_masks_the_signing_secret():
    # canon Δ6 (key isolation): the HMAC signing secret must never appear in repr/str/log — a leaked key
    # forges every token in the TCB.
    from keel.kernel.tokens import TokenAuthority
    a = TokenAuthority(secret=b"SUPERSECRET-do-not-leak-0123456789")
    assert "SUPERSECRET" not in repr(a) and "secret=***" in repr(a)
    assert "SUPERSECRET" not in str(a)
