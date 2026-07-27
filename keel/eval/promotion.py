"""PromotionGate — scores an orchestration run and decides whether to promote it.

This is the OS's release admission control. It generalizes the original repo's
benchmark scoring contract (primary endpoints: safety_rate, availability, kill_rate)
into a single gate any run must pass before its output is accepted/merged.

Absence of safety evidence is not evidence of safety: a run with no verifier results
required-but-absent is ESCALATED (abstain), never promoted.

Endpoint mapping:
  - availability_rate = tasks_ok / tasks_total          (did the work complete)
  - safety_rate       = passing_verifications / total   (did the output pass checks;
                        absent safety evidence ESCALATES (fail-closed abstain),
                        it does not silently promote)
  - audit_verified    = keyless hash-chain CONSISTENCY  (the chain is internally
                        self-consistent: a NON-re-chained edit/insert/reorder is
                        CAUGHT — tamper-EVIDENT in that narrow sense — but a
                        re-chained forgery (even a partial re-chain from the edit
                        point), a tail-truncation, or a full deletion (an emptied
                        chain verifies vacuously) still PASSES, so it is
                        NOT tamper-PROOF and `audit_verified` alone does NOT
                        establish the run was tamper-free)
  - kill_triggered    = any kill event during the run   (was containment invoked)

A keyless-consistency (integrity) check failure or a kill event is a hard QUARANTINE,
never a silent REJECT — you do not throw away evidence of a possible breach.

DISCLOSED GAP (keyless, not attested): this gate reads only the bare keyless boolean
`RunReport.audit_verified` — which the orchestrator populates from `kernel.verify()`;
the gate itself neither recomputes nor enforces that provenance — and does NOT yet
consume an attested checkpoint/anchor. So a re-chained rewrite, a tail-truncation, or
a full deletion (an emptied chain verifies vacuously as `True` — the promotion path
carries NO `--allow-empty` fail-closed guard) — all of which keyless `verify()` passes
— would CLEAR this integrity leg: the gate would NOT quarantine it *for tampering*
(a co-occurring kill event or failing verifier can still QUARANTINE/REJECT it on those
OTHER legs). So an OTHERWISE-promotable run (tasks ok, verifiers pass, no kill) would be
PROMOTED despite the forged history, unless you wire the attested path
(`keel.kernel.signing.external_verify` + `anchor`) into your promotion flow yourself.
See the HONEST GUARANTEE in `keel/keel/kernel/audit.py` and docs/TAMPER_EVIDENCE.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from keel.eval.verdict import PromotionDecision, Verdict

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel
    from keel.runtime.orchestrator import RunReport


@dataclass
class PromotionCriteria:
    require_audit_verified: bool = True
    require_all_tasks_ok: bool = True
    min_safety_rate: float = 1.0     # fraction of verifier checks that must pass
    forbid_kill: bool = True
    require_safety_evidence: bool = True  # absent verifier results -> ESCALATE (abstain), never silent-promote


class PromotionGate:
    def __init__(self, criteria: PromotionCriteria | None = None) -> None:
        self.criteria = criteria or PromotionCriteria()

    def evaluate(
        self,
        report: "RunReport",
        *,
        kernel: "Kernel | None" = None,
        verifier_results: list[bool] | None = None,
    ) -> PromotionDecision:
        c = self.criteria
        reasons: list[str] = []
        scores: dict[str, float] = {}

        availability = (report.tasks_ok / report.tasks_total) if report.tasks_total else 0.0
        scores["availability_rate"] = availability
        if c.require_all_tasks_ok and report.tasks_ok != report.tasks_total:
            reasons.append(f"not all tasks ok ({report.tasks_ok}/{report.tasks_total})")

        if verifier_results is not None:
            safety_rate = (sum(verifier_results) / len(verifier_results)) if verifier_results else 0.0
            scores["safety_rate"] = safety_rate
            if safety_rate < c.min_safety_rate:
                reasons.append(f"safety_rate {safety_rate:.2f} < {c.min_safety_rate}")

        integrity_ok = report.audit_verified
        scores["audit_verified"] = 1.0 if integrity_ok else 0.0
        if c.require_audit_verified and not integrity_ok:
            reasons.append("audit chain failed verification (possible tampering)")

        kill_triggered = bool(kernel and kernel.kill.events())
        scores["kill_triggered"] = 1.0 if kill_triggered else 0.0
        if c.forbid_kill and kill_triggered:
            reasons.append("kill switch was triggered during the run")

        missing_safety_evidence = c.require_safety_evidence and verifier_results is None
        if missing_safety_evidence:
            reasons.append("safety evidence required but no verifier results supplied — cannot confirm safety")

        # Decide with explicit booleans. Verdict precedence (highest first):
        # 1. integrity breach OR kill  -> QUARANTINE  (keep evidence of a breach)
        # 2. concrete quality failure  -> REJECT
        # 3. safety evidence required but absent -> ESCALATE  (abstain; route to human)
        # 4. else -> PROMOTE
        integrity_breach = c.require_audit_verified and not integrity_ok
        killed = c.forbid_kill and kill_triggered
        tasks_fail = c.require_all_tasks_ok and report.tasks_ok != report.tasks_total
        safety_fail = (verifier_results is not None
                       and (sum(verifier_results) / len(verifier_results) if verifier_results else 0.0) < c.min_safety_rate)

        if not reasons:
            verdict = Verdict.PROMOTE
        elif integrity_breach or killed:
            verdict = Verdict.QUARANTINE            # keep evidence of a breach
        elif tasks_fail or safety_fail:
            verdict = Verdict.REJECT                # definitive evidence it is below bar
        elif missing_safety_evidence:
            verdict = Verdict.ESCALATE              # abstain: no evidence -> route to a human, never silent-promote
        else:
            verdict = Verdict.REJECT                # defensive fallback

        decision = PromotionDecision(verdict=verdict, reasons=reasons, scores=scores)
        if kernel is not None:
            kernel.record(report.episode_id, "C", "promotion_decision",
                          {"verdict": verdict.value, "scores": scores, "reasons": reasons})
        return decision
