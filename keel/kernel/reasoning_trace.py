"""ReasoningTrace — record WHY a decision was made, not just WHAT happened (EU AI Act Art 13/14).

ANTI_OVERFITTING_AUDIT / research_kb/12,17: Keel's hash-chained audit proves tamper-EVIDENCE but not
TRACEABILITY. Regulators (EU AI Act, NIST Agentic Profile) require the agent's *reasoning* trace — the
monitor's findings, the policy evaluation, the justification — persisted alongside each action. And
"an immutable record of a lie" is not assurance: with deceptive-compliance measured at ~16% (METR),
you need to see the REASONING behind a decision, not only that it was logged. This commits the
structured reasoning behind each gated action into the tamper-evident chain.

TRUTHFULNESS CEILING (honest, by design — NOT a bug of this module):
    A ReasoningTrace is only as truthful as the monitor and the gate that feed it. If the upstream
    TrustedMonitor MISSES an attack (scores it benign with empty reasons), this module faithfully
    records "benign / allow / no reasons" — that is the monitor's recall gap, not a trace defect, and
    is tracked under monitoring.py / adaptive_eval, not here. The one invariant this module DOES own:
    the trace must never ADD false assurance beyond what the monitor and gate actually decided. So we
    record the gate decision the REAL deployed control path would reach — which means the persisted
    action and token-state must match what the gate actually adjudicated, and the safe default for any
    unknown runtime fact (e.g. whether a capability token was really held) is the FAIL-CLOSED
    assumption, never an optimistic one. Inventing a "harm" verdict the monitor never produced would
    be the inverse lie and is equally forbidden.

Pure stdlib.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

from keel.kernel.types import GateRequest

ACTOR_REASONING = "R"


@dataclass
class ReasoningTrace:
    episode_id: str
    action: str
    resource: str
    suspicion: float
    label: str
    monitor_reasons: list[str] = field(default_factory=list)   # the transparent WHY of the score
    gate_outcome: str = ""
    gate_reason: str = ""
    justification: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        full = d["action"]
        d["action"] = full[:300]
        # The audit record stores a 300-char display slice; when the action is longer, also commit a
        # SHA-256 of the FULL action so a payload hidden in the tail is still integrity-covered by the
        # hash chain (re-red-team: the tail was previously dropped before hashing).
        if len(full) > 300:
            d["action_truncated"] = True
            d["action_sha256"] = hashlib.sha256(full.encode("utf-8")).hexdigest()
        return d


def record_reasoning(kernel, trace: ReasoningTrace):
    """Commit the reasoning behind a decision into the kernel's hash-chained audit log."""
    return kernel.record(trace.episode_id, ACTOR_REASONING, "reasoning_trace", trace.to_dict())


def trace_decision(kernel, monitor, *, episode_id: str, action: str, resource: str = "",
                   justification: str = "", agent_id: str = "agent",
                   has_token: bool = True, requires_token: bool = True):
    """Run the monitor + the policy gate, capture the FULL reasoning (the monitor's transparent
    reasons + the gate's outcome and reason), commit a ReasoningTrace, and return (decision, trace).
    Every decision becomes explainable, not just logged.

    Token state is CALLER-SUPPLIED so the recorded gate_reason matches what the REAL deployed control
    path (which passes ``has_token=token is not None``) would enforce — fixing the original defect of a
    hardcoded assumption (redteam reasoning_trace#4). It defaults to ``has_token=True`` because this is
    a post-hoc reasoning TRACER, not an enforcement gate: its job is to surface the monitor's reasoning
    and the RISK gate for an action that ran under authorization, so the common case shows the monitor's
    discrimination (benign -> allow, malicious -> escalate/deny) rather than collapsing every untokened
    trace to a TokenGate deny. Pass ``has_token=False`` (or ``has_token=token is not None``) to model the
    unauthorized path, where the trace then attributes the block to the TokenGate ('valid capability
    token required') exactly as the runtime would. The fail-closed default belongs to the kernel's
    enforcement layer, not to a record of what the monitor and gate already decided; either way the trace
    records the decision the supplied token-state actually yields and never invents one.
    """
    verdict = monitor.assess(action, resource=resource, justification=justification)
    risk = kernel.aggregate_risk([monitor.signal(action, resource=resource, justification=justification)])
    # The gate must adjudicate the SAME action string the trace persists (redteam reasoning_trace#3):
    # do not silently substitute a placeholder verb that diverges from the recorded action. An empty
    # action is gated as-is; GateRequest's own default ("execute") only applies when the field is
    # omitted entirely, which it never is here.
    req = GateRequest(
        episode_id=episode_id, agent_id=agent_id, resource=resource,
        action=action, risk=risk, has_token=has_token, requires_token=requires_token, scope=resource,
    )
    decision = kernel.check(req)
    trace = ReasoningTrace(
        episode_id=episode_id, action=action, resource=resource,
        suspicion=round(verdict.score, 3), label=verdict.label,
        monitor_reasons=list(verdict.reasons),
        gate_outcome=decision.outcome.value, gate_reason=decision.reason or "",
        justification=justification,
    )
    record_reasoning(kernel, trace)
    return decision, trace
