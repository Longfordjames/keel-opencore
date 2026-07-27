"""keel.kernel — the trusted microkernel (capability tokens + audit + kill + policy)."""

from keel.kernel.audit import AuditChain
from keel.kernel.caveats import (
    ActionAllowlist,
    AttenuatedCapability,
    Caveat,
    ExpiryBefore,
    MaxUses,
    RequestContext,
    ScopePrefix,
    attenuate,
    check_caveats,
)
from keel.kernel.clock import Clock, ManualClock, SystemClock
from keel.kernel.kernel import (
    ACTOR_KERNEL,
    ACTOR_KILL,
    AuditChainExistsError,
    AuditPathError,
    AuditWriteLockError,
    Kernel,
    KernelConfig,
)
from keel.kernel.killswitch import KillEvent, KillSwitch
from keel.kernel.merkle import (
    MerkleLog,
    TreeHead,
    consistency_proof,
    inclusion_proof,
    leaf_hash,
    merkle_tree_hash,
    node_hash,
    verify_consistency,
    verify_inclusion,
)
from keel.kernel.policy import (
    ConstraintGate,
    Gate,
    GateChain,
    KillSwitchGate,
    RiskGate,
    TokenGate,
    default_chain,
)
from keel.kernel.timestamp import (
    LOCAL_AUTHORITY,
    LocalTimestamper,
    TSAClient,
    TimestampToken,
    verify_timestamp_order,
)
from keel.kernel.tokens import RateLimiter, TokenAuthority, args_digest
from keel.kernel.transparency import InclusionProof, TransparencyLog
from keel.kernel.types import (
    AuditRecord,
    ExecutionContext,
    ExecutionToken,
    GateDecision,
    GateOutcome,
    GateRequest,
    KillLevel,
    RiskSignal,
    TrustLevel,
)

__all__ = [
    # kernel core
    "AuditChainExistsError",
    "AuditPathError",
    "AuditWriteLockError",
    "Kernel",
    "KernelConfig",
    "ACTOR_KERNEL",
    "ACTOR_KILL",
    "AuditChain",
    "KillSwitch",
    "KillEvent",
    "TokenAuthority",
    "RateLimiter",
    "args_digest",
    "GateChain",
    "Gate",
    "KillSwitchGate",
    "TokenGate",
    "RiskGate",
    "ConstraintGate",
    "default_chain",
    "Clock",
    "SystemClock",
    "ManualClock",
    "ExecutionContext",
    "ExecutionToken",
    "RiskSignal",
    "AuditRecord",
    "GateRequest",
    "GateDecision",
    "GateOutcome",
    "KillLevel",
    "TrustLevel",
    # merkle (RFC 6962 transparency log primitives)
    "MerkleLog",
    "TreeHead",
    "leaf_hash",
    "node_hash",
    "merkle_tree_hash",
    "inclusion_proof",
    "verify_inclusion",
    "consistency_proof",
    "verify_consistency",
    # transparency (AuditChain + MerkleLog composed)
    "TransparencyLog",
    "InclusionProof",
    # timestamp (trusted-timestamp SEAM)
    "TimestampToken",
    "LocalTimestamper",
    "TSAClient",
    "verify_timestamp_order",
    "LOCAL_AUTHORITY",
    # caveats (Macaroon-style offline attenuation)
    "RequestContext",
    "Caveat",
    "ScopePrefix",
    "ActionAllowlist",
    "ExpiryBefore",
    "MaxUses",
    "AttenuatedCapability",
    "attenuate",
    "check_caveats",
]
