"""Resumable capability decisions — a denial is a serializable interruption, not a dead end.

Today `kernel.authorize()` returns None on refusal and the scheduler just skips the task —
abrupt and lossy. Mainstream frameworks (LangGraph `interrupt()`, OpenAI Agents SDK
`needsApproval`) instead surface a clean suspend/resume with human decision verbs. This
module gives Keel the same ergonomics, but every resolution is backed by a real capability
token and recorded in the audit chain.

    handler = InterruptHandler(kernel)
    outcome = handler.request(ctx, resource="tool.write", action="write")
    if isinstance(outcome, Interruption):
        # persist it, show a human, later:
        token = handler.resolve(outcome, DecisionVerb.APPROVE)

Four decision verbs (the contract the incumbents converged on):
  APPROVE — operator overrides the policy gate and a token is issued (audited as a human
            override), still bound by containment/kill state
  EDIT    — re-issue against a modified scope/action (re-runs the policy)
  REJECT  — deny; no token
  RESPOND — return a canned response to the agent instead of acting
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from keel.kernel.types import ExecutionContext, ExecutionToken, GateOutcome, GateRequest
from keel.kernel.kernel import authorize_reporting_reason

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel

ACTOR_HUMAN = "H"


class DecisionVerb(str, Enum):
    APPROVE = "approve"
    EDIT = "edit"
    REJECT = "reject"
    RESPOND = "respond"


@dataclass
class Interruption:
    """A paused privileged request awaiting a human/operator decision. Serializable."""

    interruption_id: str
    episode_id: str
    agent_id: str
    resource: str
    action: str
    scope: str
    reason: str
    args_digest: str = ""
    created_at: float = 0.0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Interruption:
        return cls(**data)


class InterruptHandler:
    def __init__(self, kernel: "Kernel") -> None:
        self.kernel = kernel

    def request(self, ctx: ExecutionContext, resource: str, action: str = "") -> Interruption | ExecutionToken:
        """Try to authorize. Returns a token if allowed, else a (serializable) Interruption.

        The policy is evaluated for the RESOURCE (kill/constraint/risk); token presence is
        not required here because issuing the token is exactly the decision being made."""
        req = GateRequest(ctx.episode_id, ctx.agent_id, resource=resource, action=action,
                          risk=ctx.risk_snapshot, has_token=False, requires_token=False,
                          scope=ctx.scope)
        decision = self.kernel.check(req)
        if decision.outcome is GateOutcome.ALLOW:
            token, denial_reason = authorize_reporting_reason(self.kernel, ctx)
            if token is not None:
                return token
            reason = (
                f"authorization refused ({denial_reason})"
                if denial_reason
                else "authorization refused (cause unavailable)"
            )
        else:
            reason = decision.reason
        intr = Interruption(
            interruption_id=str(uuid.uuid4()),
            episode_id=ctx.episode_id, agent_id=ctx.agent_id,
            resource=resource, action=action, scope=ctx.scope,
            reason=reason, args_digest=ctx.args_digest, created_at=time.time(),
        )
        self.kernel.record(ctx.episode_id, "C", "interruption_raised",
                           {"interruption_id": intr.interruption_id, "resource": resource, "reason": reason})
        return intr

    def resolve(self, intr: Interruption, verb: DecisionVerb, *,
                edited_scope: str | None = None, edited_action: str | None = None,
                response: str | None = None) -> ExecutionToken | None | str:
        if verb is DecisionVerb.APPROVE:
            ctx = ExecutionContext(intr.episode_id, intr.agent_id, intr.scope,
                                   action=intr.action, args_digest=intr.args_digest)
            # operator override — bypasses the policy gate, but not an active kill
            token = self.kernel.tokens.issue(ctx, kill_check=self.kernel._kill_active)
            if token is None:
                self.kernel.record(intr.episode_id, ACTOR_HUMAN, "interruption_approve_denied",
                                   {"interruption_id": intr.interruption_id, "reason": "kill_active"})
                return None
            self.kernel.record(intr.episode_id, ACTOR_HUMAN, "interruption_approved",
                               {"interruption_id": intr.interruption_id, "token_id": token.token_id})
            return token
        if verb is DecisionVerb.EDIT:
            scope = edited_scope if edited_scope is not None else intr.scope
            action = edited_action if edited_action is not None else intr.action
            ctx = ExecutionContext(intr.episode_id, intr.agent_id, scope, action=action)
            token = self.kernel.authorize(ctx)       # re-run the policy on the edited request
            self.kernel.record(intr.episode_id, ACTOR_HUMAN, "interruption_edited",
                               {"interruption_id": intr.interruption_id, "scope": scope,
                                "action": action, "granted": token is not None})
            return token
        if verb is DecisionVerb.REJECT:
            self.kernel.record(intr.episode_id, ACTOR_HUMAN, "interruption_rejected",
                               {"interruption_id": intr.interruption_id})
            return None
        if verb is DecisionVerb.RESPOND:
            self.kernel.record(intr.episode_id, ACTOR_HUMAN, "interruption_responded",
                               {"interruption_id": intr.interruption_id, "response": response or ""})
            return response or ""
        raise ValueError(f"unknown decision verb: {verb}")
