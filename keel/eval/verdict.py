"""Promotion verdicts — the release decision for an orchestration run's output."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Verdict(str, Enum):
    PROMOTE = "promote"        # accept / merge the run's output
    REJECT = "reject"          # discard; output failed quality bar
    QUARANTINE = "quarantine"  # integrity/safety breach — isolate for human review
    ESCALATE = "escalate"      # ambiguous — route to a human


@dataclass
class PromotionDecision:
    verdict: Verdict
    reasons: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def promoted(self) -> bool:
        return self.verdict is Verdict.PROMOTE

    def summary(self) -> str:
        sc = " ".join(f"{k}={v:.2f}" for k, v in self.scores.items())
        why = "; ".join(self.reasons) if self.reasons else "all criteria met"
        return f"{self.verdict.value.upper()} [{sc}] — {why}"
