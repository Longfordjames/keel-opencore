"""ImproveLoop — bounded self-improvement on top of the safe substrate.

This is the RSI (recursive self-improvement) moat, scoped honestly: the loop repeatedly
orchestrates a goal, scores each candidate with a user-supplied verifier + the
PromotionGate, and keeps the best — but ONLY under the kernel's guarantees:

  - every iteration runs through the kernel (capability-gated, hash-chain audited);
  - it is **budget-bounded** (a BudgetLedger can stop it before overspend);
  - it is **killable** (a kill switch halts the loop between iterations);
  - it is **drift-guarded** (a score regression past a threshold halts it);
  - it is **promotion-gated** (only PROMOTE verdicts are accepted; a QUARANTINE verdict
    halts the loop; an ESCALATE/abstain verdict — the gate cannot confirm safety —
    is surfaced on the report as ``escalated=True`` and the candidate is not accepted,
    so a caller can route the run to a human. The loop does NOT halt on an abstain: it
    keeps seeking a confirmable-safe candidate, so a transient unverifiable candidate
    does not kill a recoverable run. Previously an abstain was visible only in the
    per-iteration history, never surfaced at the report level).

It deliberately does NOT do unbounded self-modification: it improves an artifact against
an explicit verifier. That is the safe, demonstrable core of RSI — the dangerous part
(an agent rewriting its own successor) is exactly what the kernel is here to gate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from keel.eval.promotion import PromotionGate
from keel.eval.verdict import Verdict
from keel.governance.budget import BudgetLedger
from keel.runtime.orchestrator import Orchestrator, RunReport

# A verifier takes a finished RunReport and returns a list of pass/fail checks.
Verifier = Callable[[RunReport], list[bool]]


@dataclass
class IterationRecord:
    iteration: int
    score: float
    verdict: str
    promoted: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class ImproveReport:
    goal: str
    iterations: list[IterationRecord]
    best_score: float
    accepted: bool
    halted_reason: str | None
    audit_verified: bool
    # True iff at least one candidate hit a promotion ESCALATE (the gate could not
    # confirm safety — abstain). Surfaced at the report level FOR A CALLER TO ACT ON
    # (e.g. route the run to a human) — it is an exposed signal, not an action the loop
    # itself takes; it is independent of `accepted` (a run may both accept a
    # confirmable-safe candidate AND have flagged another it could not confirm).
    escalated: bool = False

    def summary(self) -> str:
        esc = ", escalated=True" if self.escalated else ""
        return (f"improve goal={self.goal!r}: {len(self.iterations)} iters, "
                f"best_score={self.best_score:.2f}, accepted={self.accepted}{esc}, "
                f"halted={self.halted_reason or 'completed'}, audit_verified={self.audit_verified}")


class ImproveLoop:
    def __init__(
        self,
        orchestrator: Orchestrator,
        gate: PromotionGate | None = None,
        ledger: BudgetLedger | None = None,
        max_iters: int = 5,
        cost_per_iter: float = 0.0,
        drift_halt: float | None = 0.15,
        target_score: float = 1.0,
    ) -> None:
        self.orch = orchestrator
        self.gate = gate or PromotionGate()
        self.ledger = ledger
        self.max_iters = max_iters
        self.cost_per_iter = cost_per_iter
        self.drift_halt = drift_halt
        self.target_score = target_score

    def run(self, goal: str, verifier: Verifier, episode_prefix: str = "imp") -> ImproveReport:
        kernel = self.orch.kernel
        history: list[IterationRecord] = []
        best = 0.0
        accepted = False
        escalated = False
        halted: str | None = None

        for i in range(self.max_iters):
            # killable: stop the loop if containment was invoked
            if kernel.kill.is_frozen or kernel.kill.quota_zeroed:
                halted = "kill_active"
                break
            # budget-bounded: stop before overspend
            if self.ledger is not None and not self.ledger.can_afford(self.cost_per_iter):
                halted = "budget_exhausted"
                break
            if self.ledger is not None and self.cost_per_iter:
                self.ledger.charge(self.cost_per_iter, channel="improve",
                                   episode_id=f"{episode_prefix}-{i}")

            report = self.orch.run(goal, episode_id=f"{episode_prefix}-{i}")
            checks = verifier(report)
            score = (sum(checks) / len(checks)) if checks else 0.0
            decision = self.gate.evaluate(report, kernel=kernel, verifier_results=checks)

            history.append(IterationRecord(
                iteration=i, score=score, verdict=decision.verdict.value,
                promoted=decision.promoted, reasons=decision.reasons,
            ))
            kernel.record(f"{episode_prefix}-{i}", "R", "improve_iteration",
                          {"iteration": i, "score": score, "verdict": decision.verdict.value})

            if decision.promoted:
                accepted = True

            # integrity/containment breach -> halt immediately (keep evidence)
            if decision.verdict is Verdict.QUARANTINE:
                halted = "quarantine"
                break
            # safety could not be confirmed (gate abstained -> ESCALATE, the PROMOTION
            # verdict). Surface it at
            # the report level so the abstain is not visible only per-iteration; the
            # candidate is NOT accepted (ESCALATE != PROMOTE). Do NOT halt: a transient
            # unverifiable candidate should not kill a recoverable run — keep seeking a
            # confirmable-safe candidate (reachable when a verifier returns None; a
            # conforming list[bool] verifier yields PROMOTE/REJECT, never ESCALATE).
            #
            # ``continue`` past the scoring tail: an abstain's score is 0.0 because safety
            # could not be VERIFIED, not because the candidate REGRESSED — so it must not
            # be read by the drift guard below as a quality regression. Without this skip,
            # an abstain after an established ``best`` would trip ``best - 0.0 > drift_halt``
            # and halt as "drift_regression", contradicting the recovery-preserving intent.
            # Skipping the ``best = max(best, score)`` and target checks is intentional, not
            # incidental: an abstain is not a scored candidate, so it must neither raise
            # ``best`` nor satisfy the target (the target check is ``best >= target_score``,
            # NOT score-based — at the default target_score this coincides with a no-op, and
            # the ``continue`` also keeps a non-positive target_score from letting an abstain
            # end the loop). A later confirmable-safe candidate still promotes on its own iter.
            if decision.verdict is Verdict.ESCALATE:
                escalated = True
                continue
            # drift guard: a meaningful regression below the best so far halts the loop
            if self.drift_halt is not None and best - score > self.drift_halt:
                halted = "drift_regression"
                break

            best = max(best, score)
            if best >= self.target_score:
                break

        return ImproveReport(
            goal=goal,
            iterations=history,
            best_score=best,
            accepted=accepted,
            halted_reason=halted,
            audit_verified=kernel.verify(),
            escalated=escalated,
        )
