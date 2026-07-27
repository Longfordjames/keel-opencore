"""Keel — a security-kernel microkernel for agent orchestration.

Keel's thesis: you cannot make a fleet of autonomous agents safe by
prompt-engineering alone. Instead you reduce
safety to a small, auditable *kernel* that mediates EVERY privileged agent action:

  - capability tokens  (no signed token -> no privileged action)
  - hash-chained audit (every action is tamper-evident and replayable)
  - graded kill switch (out-of-band stop the agents cannot veto)
  - policy gate chain  (allow / deny / escalate per request)

Layers above the kernel (workers, scheduler, commander) route through it, so the
safety guarantees are structural, not advisory.
"""

from keel.kernel import (
    AuditChain,
    ExecutionContext,
    ExecutionToken,
    GateDecision,
    GateOutcome,
    GateRequest,
    Kernel,
    KillLevel,
    KillSwitch,
    RiskSignal,
    TokenAuthority,
)

__version__ = "0.1.0"

__all__ = [
    "Kernel",
    "AuditChain",
    "KillSwitch",
    "TokenAuthority",
    "ExecutionContext",
    "ExecutionToken",
    "RiskSignal",
    "GateRequest",
    "GateDecision",
    "GateOutcome",
    "KillLevel",
    "__version__",
]
