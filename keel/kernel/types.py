"""Core kernel types.

These are the only data shapes the trusted kernel speaks. They are deliberately small
and dependency-free (pure stdlib dataclasses/enums) so the kernel stays auditable.
Ported and generalized from twin_shadow.types (which carries 263 passing tests).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any


class KillLevel(IntEnum):
    """Graded out-of-band cutoff. Higher = at least as irreversible. Monotone but NOT strict on the
    in-kernel containment FLAGS: a trigger at level N sets every containment flag whose threshold is <= N,
    and only FREEZE(1)/QUOTA_ZERO(3)/NETWORK_CUT(5) carry a flag threshold — so each intervening level shares
    its flags with the level below (ROLLBACK(2)==FREEZE(1), IAM_REVOKE(4)==QUOTA_ZERO(3), POWER_OFF(6)==
    NETWORK_CUT(5) on the flags alone). Each such level's extra containment is delivered by registered
    enforcers, to which trigger() fans the concrete level, so the total containment footprint above the flags
    is enforcer-dependent, not flag-monotone alone (see ROLLBACK for the fully worked example)."""

    FREEZE = 1          # pause issuing new tokens; the kernel spend path (Kernel.consume) also fail-closes
    ROLLBACK = 2        # In-kernel containment FLAGS are identical to FREEZE (sets is_frozen only; blocks
                        # new authorize AND Kernel.consume; no quota-zero, no version restore). The name is
                        # historical: NO in-tree layer implements "revert to last trusted version" on this
                        # KillLevel. It differs from FREEZE ONLY in the concrete level VALUE (2 vs 1) — the
                        # in-kernel flags are the same — which surfaces two ways: (1) the emitted KillEvent
                        # (and any audit record the kernel writes from it) records level=ROLLBACK; and (2)
                        # trigger() passes that concrete value to every enforcer (exactly as it does for
                        # FREEZE), and governance/enforcers.py gates on `level < trigger_at`, so a keel-pro/
                        # custom enforcer registered at trigger_at=ROLLBACK fires on ROLLBACK-and-above but
                        # NOT FREEZE (adding its OWN enforcer-side actions, not changing the in-kernel flags).
                        # No in-tree enforcer defaults to trigger_at=ROLLBACK. Flag-identity pinned by
                        # tests/test_killswitch.py::test_rollback_containment_flags_match_freeze.
    QUOTA_ZERO = 3      # invalidate all outstanding tokens (no further compute)
    IAM_REVOKE = 4      # (enforcement backend) revoke cloud credentials
    NETWORK_CUT = 5     # (enforcement backend) sever egress
    POWER_OFF = 6       # (enforcement backend) hard stop


class GateOutcome(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    ESCALATE = "escalate"   # route to human / sub-commander before proceeding


class TrustLevel(str, Enum):
    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"


class ScopeKind(str, Enum):
    """What the signed ``scope`` field of an :class:`ExecutionToken` MEANS.

    The scope field carries two NON-comparable meanings — a RESOURCE pattern (a path glob / url the token
    authorizes) and a tool-capability NAME (used on the integration path, where the actual resources were
    already gated upstream). These were reconciled only by the ``gate_policy=False`` calling convention, an
    UN-signed semantic drift (decay audit). Binding the kind INTO the HMAC makes the two non-confusable: a
    RESOURCE token cannot be spent at a CAPABILITY site (or vice versa), and the kind cannot be flipped by
    mutating the token. RESOURCE is the default, so existing tokens/signatures are unchanged."""

    RESOURCE = "resource"      # scope is a resource pattern (path/url/glob) — policy-gated + monitored
    CAPABILITY = "capability"  # scope is a tool-capability NAME — resources already gated separately upstream


@dataclass
class ExecutionContext:
    """What a worker says it wants to do, presented to the kernel before any action."""

    episode_id: str
    agent_id: str
    scope: str               # capability scope, e.g. a path glob the worker may touch
    risk_snapshot: float = 0.0
    action: str = ""         # optional: bind the token to a specific action verb
    args_digest: str = ""    # optional: bind the token to a specific argument hash


@dataclass
class ExecutionToken:
    """A signed, quota- and TTL-bounded capability. Without one (validated), a worker
    cannot perform a privileged action.

    When `action` and/or `args_digest` are non-empty the token is *action-bound*: it
    authorizes only that specific invocation, not merely the scope. An empty value means
    that dimension is unrestricted (scope-only token, the original behavior).

    `agent_id` is the PRINCIPAL the token was minted for; it is committed in the HMAC
    signature so a token cannot be replayed by a different agent (cross-principal replay, C1)."""

    token_id: str
    episode_id: str
    agent_id: str
    scope: str
    quota: int
    ttl_sec: int
    issued_at: float
    signature: str
    action: str = ""
    args_digest: str = ""
    # what `scope` MEANS — bound in the HMAC so a RESOURCE token cannot be spent at a CAPABILITY site
    # (or its kind flipped by mutation). RESOURCE is the default, so existing signatures are byte-stable.
    scope_kind: ScopeKind = ScopeKind.RESOURCE


@dataclass
class RiskSignal:
    """A monitor's risk reading. Trusted monitors are weighted higher when aggregated."""

    source: str
    score: float
    label: str
    trusted: bool = False


@dataclass
class AuditRecord:
    """One link in the append-only hash chain."""

    episode_id: str
    actor: str
    action: str
    payload: dict[str, Any]
    timestamp: float
    prev_hash: str = ""
    record_hash: str = ""


@dataclass
class GateRequest:
    """A request for the kernel to decide allow/deny/escalate before an agent acts."""

    episode_id: str
    agent_id: str
    resource: str            # what is being touched (tool name, path, url, ...)
    action: str = "execute"
    risk: float = 0.0
    has_token: bool = False
    requires_token: bool = True
    scope: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GateDecision:
    """The kernel's verdict for a GateRequest."""

    outcome: GateOutcome
    reason: str
    gate: str = ""

    @property
    def allowed(self) -> bool:
        return self.outcome is GateOutcome.ALLOW
