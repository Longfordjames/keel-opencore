"""AnomalyGate — live audit-chain anomaly Gate.

Reads the kernel's live audit chain to detect denial-rate or kill-event spikes
in a recent sliding window, and short-circuits with DENY or ESCALATE accordingly.

Pure stdlib; no third-party imports at module level.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from keel.kernel.policy import Gate
from keel.kernel.types import GateDecision, GateOutcome, GateRequest

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel

_DENIAL_ACTIONS = frozenset({
    "token_denied",
    "token_quota_denied",
    "gate_denied",
    "task_denied",
})


class AnomalyGate(Gate):
    """A Gate that inspects the live audit chain for denial/kill spikes.

    Parameters
    ----------
    kernel:
        A ``keel.kernel.kernel.Kernel`` instance whose ``audit`` chain is read
        on every ``evaluate`` call.  Validated lazily (inside evaluate) to avoid
        a top-level import cycle.
    window:
        Number of most-recent audit records to scan.
    max_denials:
        Maximum count of denial-class actions allowed within the window before
        DENY is returned.
    escalate_on_kill:
        When *True* (default), any ``kill_triggered`` record in the window
        causes ESCALATE to be returned before the denial check.
    name:
        Gate name reported in ``GateDecision.gate``.
    """

    def __init__(
        self,
        kernel: "Kernel",
        *,
        window: int = 20,
        max_denials: int = 5,
        escalate_on_kill: bool = True,
        name: str = "anomaly",
    ) -> None:
        # Lazy type check — import here to avoid circular top-level import.
        from keel.kernel.kernel import Kernel as _Kernel  # noqa: PLC0415

        if not isinstance(kernel, _Kernel):
            raise TypeError(f"kernel must be a Kernel instance, got {type(kernel)!r}")

        self._kernel = kernel
        self.window = window
        self.max_denials = max_denials
        self.escalate_on_kill = escalate_on_kill
        self.can_escalate = escalate_on_kill
        self.name = name

    def evaluate(
        self,
        req: GateRequest,
        *,
        killed: bool,
        quota_zeroed: bool,
    ) -> GateDecision | None:
        """Evaluate the recent audit window for anomalies.

        Returns
        -------
        None
            When no anomaly is detected (pass through to the next gate).
        GateDecision(ESCALATE, ...)
            When a ``kill_triggered`` record is present in the window and
            ``escalate_on_kill`` is *True*.
        GateDecision(DENY, ...)
            When the denial-action count in the window meets or exceeds
            ``max_denials``.
        """
        # (a) Let KillSwitchGate handle active kill/quota states.
        if killed or quota_zeroed:
            return None

        # (b) Read the recent window of audit records.
        recent = self._kernel.audit.records()[-self.window :]

        # (c) Count denial-class actions.
        count = sum(1 for r in recent if r.action in _DENIAL_ACTIONS)

        # (d) Escalate on kill event (checked before denial threshold).
        if self.escalate_on_kill and any(r.action == "kill_triggered" for r in recent):
            return GateDecision(
                GateOutcome.ESCALATE,
                "kill event in recent window",
                self.name,
            )

        # (e) Deny on denial spike.
        if count >= self.max_denials:
            return GateDecision(
                GateOutcome.DENY,
                f"denial spike: {count} denials in last {self.window} records",
                self.name,
            )

        # (f) No anomaly detected.
        return None
