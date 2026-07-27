"""keel.eval — promotion/release admission control for orchestration runs."""

from keel.eval.promotion import PromotionCriteria, PromotionGate
from keel.eval.verdict import PromotionDecision, Verdict

__all__ = ["PromotionGate", "PromotionCriteria", "PromotionDecision", "Verdict"]
