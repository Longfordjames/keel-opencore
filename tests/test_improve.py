"""Tests for the bounded, kernel-gated self-improvement loop."""

from __future__ import annotations

import pytest

from keel.eval import PromotionCriteria, PromotionGate
from keel.governance import BudgetConfig, BudgetLedger
from keel.improve import ImproveLoop
from keel.kernel import KillLevel
from keel.runtime.orchestrator import build_default


def _seq_verifier(scores):
    """A verifier that yields a preset sequence of pass-fractions (as check lists)."""
    seq = list(scores)

    def verify(_report):
        frac = seq.pop(0) if seq else 0.0
        n = 4
        passes = round(frac * n)
        return [True] * passes + [False] * (n - passes)

    return verify


def test_loop_stops_when_target_reached():
    orch = build_default()
    loop = ImproveLoop(orch, max_iters=5)
    report = loop.run("improve X", _seq_verifier([1.0]))
    assert report.accepted
    assert report.best_score == pytest.approx(1.0)
    assert len(report.iterations) == 1   # hit target immediately
    assert report.audit_verified


def test_loop_is_killable():
    orch = build_default()
    orch.kernel.trigger_kill(KillLevel.FREEZE, "operator")
    loop = ImproveLoop(orch, max_iters=5)
    report = loop.run("improve X", _seq_verifier([1.0]))
    assert report.halted_reason == "kill_active"
    assert report.iterations == []       # never ran an iteration


def test_loop_is_budget_bounded():
    orch = build_default()
    ledger = BudgetLedger(BudgetConfig(hard_cap_usd=0.0))
    loop = ImproveLoop(orch, ledger=ledger, cost_per_iter=0.10, max_iters=5)
    report = loop.run("improve X", _seq_verifier([1.0]))
    assert report.halted_reason == "budget_exhausted"
    assert report.iterations == []


def test_loop_drift_halts_on_regression():
    orch = build_default()
    loop = ImproveLoop(orch, max_iters=5, drift_halt=0.15, target_score=2.0)  # target unreachable
    report = loop.run("improve X", _seq_verifier([0.75, 0.25, 1.0]))
    assert report.halted_reason == "drift_regression"
    assert len(report.iterations) == 2
    assert report.best_score == pytest.approx(0.75)


def test_loop_runs_to_max_iters_without_target():
    orch = build_default()
    loop = ImproveLoop(orch, max_iters=3, drift_halt=None, target_score=2.0)
    report = loop.run("improve X", _seq_verifier([0.5, 0.5, 0.5]))
    assert report.halted_reason is None
    assert len(report.iterations) == 3
    assert report.audit_verified


def test_loop_surfaces_escalate_without_halting():
    """A promotion ESCALATE (safety evidence required-but-absent -> the gate abstains)
    is SURFACED at the report level (escalated=True) and never accepted, but does NOT
    halt the loop — the abstain is a report-level signal a caller can route to a human,
    not a hard stop. (Reachable when a verifier returns None; a conforming list[bool]
    verifier yields PROMOTE/REJECT, never ESCALATE.)"""
    orch = build_default()
    loop = ImproveLoop(orch, max_iters=3, drift_halt=None, target_score=2.0)
    report = loop.run("improve X", verifier=lambda _r: None)
    assert report.escalated is True               # the abstain is surfaced at the report level
    assert not report.accepted                     # an abstain is never an acceptance
    assert report.halted_reason is None            # NOT halted by the abstain (recovery-preserving)
    assert len(report.iterations) == 3             # ran all iterations
    assert all(it.verdict == "escalate" for it in report.iterations)
    assert report.audit_verified


def test_loop_recovers_after_transient_escalate():
    """Surface-and-continue (not halt) means a TRANSIENT unverifiable candidate does not
    kill a recoverable run: an abstain on iteration 0 is surfaced, then a later
    confirmable-safe candidate is still promoted. escalated and accepted are independent."""
    orch = build_default()
    seq = [None, [True, True, True, True]]         # abstain, then a clean pass
    def verify(_r):
        return seq.pop(0) if seq else [False]
    loop = ImproveLoop(orch, max_iters=5, drift_halt=None, target_score=1.0)
    report = loop.run("improve X", verify)
    assert report.escalated is True               # iter-0 abstain surfaced
    assert report.accepted is True                # iter-1 recovered and promoted
    assert report.iterations[0].verdict == "escalate"
    assert report.iterations[1].verdict == "promote"


def test_loop_conforming_verifier_never_escalates():
    """Regression guard: a normal list[bool] verifier never sets escalated — the wiring
    only affects the abstain path, not ordinary REJECT/PROMOTE flow."""
    orch = build_default()
    loop = ImproveLoop(orch, max_iters=3, drift_halt=None, target_score=2.0)
    report = loop.run("improve X", _seq_verifier([0.5, 0.5, 0.5]))
    assert report.escalated is False
    assert report.halted_reason is None
    assert all(r.verdict != "escalate" for r in report.iterations)
    assert len(report.iterations) == 3


def test_loop_waived_gate_promotes_without_escalate():
    """Strawman-control (Composer test-gap concession): with require_safety_evidence=False
    a None verifier PROMOTES as before — no abstain, no escalate flag. Proves the escalate
    surfacing is tied specifically to the gate's abstain, not to None-ness of the verifier."""
    orch = build_default()
    waived = PromotionGate(PromotionCriteria(require_safety_evidence=False))
    loop = ImproveLoop(orch, gate=waived, max_iters=2, drift_halt=None, target_score=2.0)
    report = loop.run("improve X", verifier=lambda _r: None)
    assert report.escalated is False
    assert report.accepted is True
    assert all(it.verdict == "promote" for it in report.iterations)


def test_loop_abstain_does_not_trip_drift_guard():
    """Regression (Vertex-3.1-pro commit-gate catch): an abstain's score is 0.0 because
    safety could not be VERIFIED, not because the candidate REGRESSED — so it must NOT be
    read by the drift guard as a quality regression. With an established best AND a
    drift_halt set, a later abstain must not halt as 'drift_regression'; the loop skips the
    abstain past the scoring tail (continue) and a later confirmable-safe candidate still
    promotes. PRE-FIX this halted at iter 1 (best 1.0 - score 0.0 = 1.0 > drift_halt 0.3),
    contradicting the 'Do NOT halt' intent. target_score=2.0 so the iter-0 promote (score
    1.0) does not satisfy the target and the loop actually reaches the abstain."""
    orch = build_default()
    seq = [[True, True, True, True], None, [True, True, True, True]]
    def verify(_r):
        return seq.pop(0) if seq else [False]
    loop = ImproveLoop(orch, max_iters=3, drift_halt=0.3, target_score=2.0)
    report = loop.run("improve X", verify)
    assert report.iterations[0].verdict == "promote"     # establishes best=1.0
    assert report.iterations[1].verdict == "escalate"    # abstain, score 0.0
    assert report.iterations[2].verdict == "promote"     # recovered AFTER the abstain
    assert report.halted_reason is None                  # NOT drift_regression — the fix
    assert report.escalated is True
    assert report.accepted is True
    assert len(report.iterations) == 3                   # ran PAST the abstain


def test_loop_abstain_does_not_end_loop_with_nonpositive_target():
    """Proves the comment claim (Composer commit-gate catch) that the ``continue`` keeps a
    NON-POSITIVE target_score from letting an abstain END the loop. With target_score=0.0 a
    scored candidate satisfies ``best >= target_score`` immediately, so PRE-FIX an abstain on
    iter 0 (score 0.0) would compute best=max(0.0,0.0)=0.0, hit 0.0 >= 0.0, and BREAK at iter 0
    with accepted=False (the abstain wrongly ends the loop). POST-FIX the ``continue`` skips
    the target check, so the loop reaches iter 1 and a confirmable-safe candidate still
    promotes. drift_halt=None to isolate the target-check path from the drift guard."""
    orch = build_default()
    seq = [None, [True, True, True, True]]               # abstain, then a clean pass
    def verify(_r):
        return seq.pop(0) if seq else [False]
    loop = ImproveLoop(orch, max_iters=3, drift_halt=None, target_score=0.0)
    report = loop.run("improve X", verify)
    assert report.iterations[0].verdict == "escalate"    # abstain did NOT end the loop...
    assert report.iterations[1].verdict == "promote"     # ...a later candidate promoted
    assert len(report.iterations) == 2                   # ran PAST the abstain (PRE-FIX: 1)
    assert report.accepted is True                       # PRE-FIX: False (ended on abstain)
    assert report.escalated is True
    assert report.halted_reason is None


def test_loop_budget_charges_audited():
    orch = build_default()
    ledger = BudgetLedger(BudgetConfig(hard_cap_usd=1.0), audit_sink=orch.kernel)
    loop = ImproveLoop(orch, ledger=ledger, cost_per_iter=0.10, max_iters=2,
                       drift_halt=None, target_score=2.0)
    loop.run("improve X", _seq_verifier([0.5, 0.5]))
    assert ledger.spent() == pytest.approx(0.20)
    assert any(r.action == "budget_charged" for r in orch.kernel.audit.records())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
