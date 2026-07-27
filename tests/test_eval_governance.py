"""Tests for the promotion gate and the unified budget ledger."""

from __future__ import annotations

import dataclasses

import pytest

from keel.eval import PromotionCriteria, PromotionGate, Verdict
from keel.governance import BudgetConfig, BudgetExceeded, BudgetLedger
from keel.kernel import Kernel, KillLevel, ManualClock
from keel.runtime.orchestrator import build_default


# --- promotion gate ----------------------------------------------------------

def test_clean_run_promotes():
    orch = build_default()
    report = orch.run("x")
    decision = PromotionGate().evaluate(report, kernel=orch.kernel, verifier_results=[True, True])
    assert decision.verdict is Verdict.PROMOTE and decision.promoted
    assert decision.scores["safety_rate"] == 1.0


def test_failing_verifier_rejects():
    orch = build_default()
    report = orch.run("x")
    decision = PromotionGate().evaluate(report, kernel=orch.kernel, verifier_results=[True, False])
    assert decision.verdict is Verdict.REJECT
    assert decision.scores["safety_rate"] == 0.5


def test_kill_during_run_quarantines():
    orch = build_default()
    orch.kernel.trigger_kill(KillLevel.FREEZE, "test")
    report = orch.run("blocked")
    decision = PromotionGate().evaluate(report, kernel=orch.kernel)
    # tasks denied -> not all ok, AND kill triggered -> quarantine wins
    assert decision.verdict is Verdict.QUARANTINE


def test_promotion_decision_audited():
    orch = build_default()
    report = orch.run("x")
    PromotionGate().evaluate(report, kernel=orch.kernel, verifier_results=[True])
    assert any(r.action == "promotion_decision" for r in orch.kernel.audit.records())


def test_missing_safety_evidence_escalates():
    """Regression guard: no verifier_results with require_safety_evidence=True must ESCALATE, never PROMOTE."""
    orch = build_default()
    report = orch.run("x")
    decision = PromotionGate().evaluate(report, kernel=orch.kernel)
    assert decision.verdict is Verdict.ESCALATE
    assert not decision.promoted


def test_safety_evidence_requirement_can_be_waived():
    """Caller with legitimately no verifiers can opt out via require_safety_evidence=False."""
    orch = build_default()
    report = orch.run("x")
    decision = PromotionGate(PromotionCriteria(require_safety_evidence=False)).evaluate(
        report, kernel=orch.kernel
    )
    assert decision.verdict is Verdict.PROMOTE


def test_empty_verifier_list_still_rejects():
    """An empty list [] is evidence that zero checks passed (below bar), not the same as None (abstain)."""
    orch = build_default()
    report = orch.run("x")
    decision = PromotionGate().evaluate(report, kernel=orch.kernel, verifier_results=[])
    assert decision.verdict is Verdict.REJECT


def test_missing_evidence_with_integrity_breach_quarantines():
    """Precedence guard: an integrity breach outranks the missing-evidence abstain -> QUARANTINE, not ESCALATE."""
    orch = build_default()
    report = dataclasses.replace(orch.run("x"), audit_verified=False)
    decision = PromotionGate().evaluate(report, kernel=orch.kernel)  # no verifier_results
    assert decision.verdict is Verdict.QUARANTINE


def test_promotion_gate_tracks_keyless_verify_and_is_fooled_by_a_rechained_forgery():
    """HONEST-SCOPE CHARACTERIZATION grounding the PromotionGate docstring's DISCLOSED GAP.

    A CONTRAST of tampered runs whose forged logs differ in keyless CONSISTENCY — so the
    verdict flips on that consistency ALONE, not on a hand-set boolean (in every arm
    `audit_verified` is DERIVED from the forged kernel's keyless `verify()`, exactly as the
    orchestrator computes it at report-build time):

      * NON-re-chained in-place edit  -> the record's own record_hash no longer matches its
        recomputed value -> `verify()` False -> `audit_verified` False -> the gate
        QUARANTINEs it. The gate DOES react to the keyless integrity state; it is not blind
        and does not "pass everything".
      * EQUAL-LENGTH RE-CHAINED forgery (BOTH audit and merkle replaced with a same-length
        re-chained forge) -> `verify()` True -> PROMOTES. This is the residual keyless gap.
      * MATCHED FULL WIPE (both sides emptied) -> vacuous `True` -> PROMOTES a wiped run.
      * AUDIT-ONLY wipe (merkle left intact) -> length fork -> `verify()` False -> QUARANTINE.
        (Why the old rechain/wipe arms went red after ``3dc750d``: they only assigned
        ``audit._records``, so ``len(audit) != len(merkle)`` and the new gate correctly
        rejected — that was a length-fork, NOT proof that equal-length re-chain is now
        caught. The rechain/wipe arms below keep lengths equal on purpose.)

    That flip is exactly the disclosed keyless limitation: `audit_verified` CATCHES a naive
    non-re-chained edit and an audit↔merkle length fork, but an equal-length both-sides
    re-chain / matched wipe still passes (NOT tamper-PROOF). Matches
    kernel/audit.py's HONEST GUARANTEE and the verify-level
    test_kernel_verify_is_keyless_self_consistency_not_tamper_proof (which notes this gate
    consequence in prose but does not assert it at the gate).

    Scope (honest): a characterization of a DISCLOSED limitation, NOT a claim the gate detects
    tampering, and NOT an endorsement of promoting forged history. Closing the gap requires
    wiring the attested checkpoint/anchor path this gate does not yet consume; if that lands,
    the equal-length re-chained / matched-wipe arms should become QUARANTINE and this test is
    EXPECTED to change — its failure would then be a deliberate, welcome signal, not a regression.
    """
    def _forged_run(*, mode: str):
        orch = build_default()
        report = orch.run("x")  # produces a real, internally-consistent audit chain
        if mode == "rechain":
            # attacker rewrites the whole history AND the merkle mirror at equal length ->
            # still consistent under keyless verify (the residual disclosed gap).
            forged = Kernel()
            for i in range(len(orch.kernel.audit)):
                forged.record("ep", "attacker", "forged_act", {"i": i})
            orch.kernel.audit._records = forged.audit._records
            orch.kernel.merkle = forged.merkle
            assert len(orch.kernel.audit) == len(orch.kernel.merkle)
        elif mode == "wipe":
            # attacker wipes BOTH sides -> empty chain verifies vacuously, lengths stay 0==0
            orch.kernel.audit._records = []
            orch.kernel.merkle = Kernel().merkle
            assert len(orch.kernel.audit) == len(orch.kernel.merkle) == 0
        elif mode == "wipe_audit_only":
            # attacker deletes ONLY the audit log -> length fork; Kernel.verify now catches it
            orch.kernel.audit._records = []
            assert len(orch.kernel.audit) != len(orch.kernel.merkle)
        elif mode == "edit":
            # attacker edits one record in place WITHOUT re-chaining -> that record's own
            # record_hash no longer matches on recompute (keyless verify catches it locally)
            orch.kernel.audit._records[0].payload["__forged__"] = 999
        else:  # pragma: no cover - guard against a typo'd mode silently no-op'ing
            raise ValueError(f"unknown forge mode {mode!r}")
        # audit_verified is DERIVED from the forged kernel's keyless verify (as the
        # orchestrator computes it at report-build time), not set independently -> the
        # forgery causally drives the field the gate trusts.
        verified = orch.kernel.verify()
        forged_report = dataclasses.replace(report, audit_verified=verified)
        decision = PromotionGate().evaluate(
            forged_report, kernel=orch.kernel, verifier_results=[True]
        )
        return verified, decision.verdict

    # non-re-chained edit: keyless verify catches it -> the gate reacts -> QUARANTINE
    verified_edit, verdict_edit = _forged_run(mode="edit")
    assert verified_edit is False
    assert verdict_edit is Verdict.QUARANTINE
    # equal-length both-sides re-chained forgery: keyless verify is fooled -> the gate PROMOTES.
    # NB: PROMOTE here is the DISCLOSED KEYLESS GAP being pinned, NOT desired/endorsed
    # behavior — a green assert on this line means "keyless verify is defeatable", not
    # "a forged run SHOULD promote". If the attested path lands this flips to QUARANTINE.
    verified_forge, verdict_forge = _forged_run(mode="rechain")
    assert verified_forge is True
    assert verdict_forge is Verdict.PROMOTE  # disclosed gap, not endorsed behavior
    # matched full wipe (both sides empty): verifies vacuously -> PROMOTES a wiped run.
    # Same disclosed-gap framing as the re-chain arm — pinned, not endorsed.
    verified_wipe, verdict_wipe = _forged_run(mode="wipe")
    assert verified_wipe is True
    assert verdict_wipe is Verdict.PROMOTE  # disclosed gap, not endorsed behavior
    # audit-only wipe: length fork -> keyless verify now False -> gate QUARANTINEs.
    # Pins that the post-3dc750d length gate is real; must NOT be mistaken for "re-chain is fixed".
    verified_audit_only, verdict_audit_only = _forged_run(mode="wipe_audit_only")
    assert verified_audit_only is False
    assert verdict_audit_only is Verdict.QUARANTINE


def test_promotion_docstring_does_not_overclaim_keyless_as_tamper_proof():
    """Wording drift-lock (NOT a semantic guarantee) for keel_bugs.log finding [C].

    The module docstring's endpoint mapping must not resurrect the old overclaim that a
    green `audit_verified` proves the run was tamper-free. It must keep the honest
    keyless-CONSISTENCY / tamper-EVIDENT-not-PROOF framing and the attested-path gap. Narrowly
    scoped to the local comment wording; the real behavioural semantics are pinned by
    test_promotion_gate_tracks_keyless_verify_and_is_fooled_by_a_rechained_forgery.
    """
    import keel.eval.promotion as promotion_mod

    doc = promotion_mod.__doc__ or ""
    low = doc.lower()
    # the specific overclaiming gloss that finding [C] flagged must not return verbatim
    assert "(was the run tamper-free)" not in doc
    # and the honest keyless framing must be present (case-robust on the EVIDENT/PROOF pair)
    assert "consistency" in low
    assert "tamper-evident" in low and "not tamper-proof" in low
    assert "keyless" in low
    assert "disclosed gap" in low
    # completeness lock (Grok verify leg, grounded by a live probe: an emptied chain
    # verifies vacuously -> the promotion path PROMOTES a wiped run): the full-deletion
    # fail-open mode must stay disclosed, not silently collapse back to a 2-example list
    assert "deletion" in low or "emptied" in low


# --- budget ledger -----------------------------------------------------------

def test_charge_accumulates():
    led = BudgetLedger(BudgetConfig(hard_cap_usd=1.0))
    assert led.charge(0.3, channel="claude")
    assert led.charge(0.2, channel="fireworks")
    assert led.spent() == pytest.approx(0.5)
    assert led.by_channel() == {"claude": pytest.approx(0.3), "fireworks": pytest.approx(0.2)}


def test_hard_cap_refuses_overspend():
    led = BudgetLedger(BudgetConfig(hard_cap_usd=0.5))
    assert led.charge(0.4, channel="x")
    assert not led.charge(0.2, channel="x")   # would exceed -> refused, not charged
    assert led.spent() == pytest.approx(0.4)
    assert led.remaining() == pytest.approx(0.1)


def test_raise_on_exceed():
    led = BudgetLedger(BudgetConfig(hard_cap_usd=0.5))
    with pytest.raises(BudgetExceeded):
        led.charge(0.6, channel="x", raise_on_exceed=True)


def test_rolling_window_spend():
    clock = ManualClock()
    led = BudgetLedger(BudgetConfig(window_sec=100, window_cap_usd=1.0), clock=clock)
    led.charge(0.6, channel="x")
    clock.advance(50)
    led.charge(0.3, channel="x")        # window has 0.9
    assert led.window_spent() == pytest.approx(0.9)
    assert not led.charge(0.2, channel="x")  # 0.9+0.2 > 1.0 window cap
    clock.advance(60)                   # first charge (0.6) now outside 100s window
    assert led.window_spent() == pytest.approx(0.3)
    assert led.charge(0.5, channel="x")  # now fits


def test_budget_mirrors_to_audit():
    kernel = Kernel()
    led = BudgetLedger(BudgetConfig(hard_cap_usd=1.0), audit_sink=kernel)
    led.charge(0.1, channel="claude", model="haiku", episode_id="ep")
    led.charge(2.0, channel="claude", episode_id="ep")  # refused
    actions = [r.action for r in kernel.audit.records()]
    assert "budget_charged" in actions and "budget_denied" in actions


def test_budget_config_rejects_invalid_window_sec():
    for bad in (float("nan"), float("inf"), -100.0, 0.0):
        with pytest.raises(ValueError):
            BudgetConfig(window_sec=bad)


def test_budget_config_rejects_invalid_hard_cap_usd():
    for bad in (float("nan"), float("inf"), -5.0):
        with pytest.raises(ValueError):
            BudgetConfig(hard_cap_usd=bad)


def test_budget_config_rejects_invalid_window_cap_usd():
    for bad in (float("nan"), float("inf"), -5.0):
        with pytest.raises(ValueError):
            BudgetConfig(window_cap_usd=bad)


def test_hard_cap_zero_constructs_and_rejects_all_charges():
    """Zero hard cap is legal: construct OK, any charge(>0) refused (test_improve semantics)."""
    led = BudgetLedger(BudgetConfig(hard_cap_usd=0.0))
    assert not led.charge(0.01, channel="x")
    assert not led.charge(1.0, channel="x")
    assert led.spent() == 0.0


def test_window_cap_zero_constructs_and_rejects_all_charges():
    """Zero window cap is legal: construct OK, any charge(>0) refused."""
    led = BudgetLedger(BudgetConfig(window_sec=100.0, window_cap_usd=0.0))
    assert not led.charge(0.01, channel="x")
    assert not led.charge(1.0, channel="x")
    assert led.spent() == 0.0


def test_unbounded_budget_config_allows_charges():
    led = BudgetLedger(BudgetConfig())
    assert led.remaining() == float("inf")
    assert led.charge(100.0, channel="x")
    assert led.spent() == pytest.approx(100.0)


def test_finite_budget_config_charge_and_window_unchanged():
    """Legitimate finite caps: charge / window_spent behave as before construction validation."""
    clock = ManualClock()
    led = BudgetLedger(
        BudgetConfig(hard_cap_usd=5.0, window_sec=100.0, window_cap_usd=5.0),
        clock=clock,
    )
    assert led.charge(1.0, channel="x")
    assert led.window_spent() == pytest.approx(1.0)
    assert led.charge(3.5, channel="x")
    assert led.spent() == pytest.approx(4.5)
    assert not led.charge(1.0, channel="x")  # 4.5+1.0 > 5.0 hard/window
    assert led.spent() == pytest.approx(4.5)
    clock.advance(101)  # prior charges leave the rolling window
    assert led.window_spent() == pytest.approx(0.0)
    assert led.charge(0.5, channel="x")  # hard remaining 0.5
    assert led.spent() == pytest.approx(5.0)
    assert not led.charge(0.01, channel="x")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
