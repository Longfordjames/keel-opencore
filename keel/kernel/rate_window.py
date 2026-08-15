"""Sliding-window rate-limit gate for the kernel policy chain.

RateWindowGate enforces a maximum call count within a rolling time window.
It is pure stdlib and accepts an injectable clock for deterministic testing.
"""

from __future__ import annotations

import collections
import math
import threading
import time

from keel.kernel.clock import Clock
from keel.kernel.policy import Gate
from keel.kernel.types import GateDecision, GateOutcome, GateRequest


class _MonotonicClock:
    """Default clock for RateWindowGate: time.monotonic() cannot jump backward or be affected by
    discontinuous wall-clock jumps/corrections (NTP step, VM live-migration resync, manual
    date -s), so it cannot be tricked into over- or under-admitting relative to real elapsed
    time the way SystemClock (time.time()) can. Callers who inject their own Clock take on
    responsibility for its monotonicity -- this only changes the DEFAULT."""

    def now(self) -> float:
        return time.monotonic()


class RateWindowGate(Gate):
    """Deny gate that caps calls to `max_calls` within the last `window_sec` seconds.

    Uses a deque of float timestamps (one entry per admitted call).  On each
    `evaluate` call it first evicts timestamps older than the window, then either
    denies (window full) or records the current timestamp and returns None
    (pass-through to the next gate).

    Default clock is monotonic (time.monotonic) so wall-clock jumps cannot inflate admissions.

    Note: this limit is process-global per instance, not scoped per episode_id/agent_id/resource
    -- evaluate() never reads those fields, so sharing one instance across multiple callers pools
    their admission budget together (one noisy or malicious caller can exhaust the window for
    everyone else sharing the instance). That pooling is a legitimate, intentional design when
    used as an org-wide spend cap; deploy separate instances if you need per-caller isolation.
    """

    name = "rate_window"

    def __init__(
        self,
        max_calls: int,
        window_sec: float,
        clock: Clock | None = None,
        deny_outcome: GateOutcome = GateOutcome.DENY,
    ) -> None:
        self.max_calls = max_calls
        self.window_sec = window_sec
        # Default is monotonic so NTP/VM wall-clock jumps cannot over-admit; injected clocks are caller's responsibility.
        self._clock: Clock = clock if clock is not None else _MonotonicClock()
        # Coerce to the real GateOutcome member (pre-existing bug, surfaced by round13 round-5 triangle
        # review): GateOutcome is a (str, Enum), and the type hint above is NOT enforced at runtime, so a
        # caller could pass the plain string "deny"/"escalate" instead of the enum member. Storing it
        # unconverted would make every downstream `outcome is GateOutcome.X` identity check (e.g.
        # Kernel.authorize()'s policy_escalate vs policy reason, GateDecision.allowed / ALLOW-only mint,
        # ConfidentialReadObserver/MonitorChain's `decision.outcome is GateOutcome.ESCALATE`) silently
        # fail even though the value is equal -- a fail-OPEN authorization bypass, not just an order-hazard
        # gap. Coercing here (GateOutcome(...) raises ValueError on an invalid value, fail-closed) makes
        # self.deny_outcome always the true enum member, so both this can_escalate check and every
        # downstream `is` comparison work correctly regardless of how the caller spelled the argument.
        self.deny_outcome = GateOutcome(deny_outcome)
        self.can_escalate = (self.deny_outcome is GateOutcome.ESCALATE)
        self._timestamps: collections.deque[float] = collections.deque()
        self._lock = threading.Lock()

    @property
    def max_calls(self) -> int:
        return self._max_calls_val

    @max_calls.setter
    def max_calls(self, value: int) -> None:
        if not math.isfinite(value):
            raise ValueError("max_calls must be finite")
        self._max_calls_val = value

    @property
    def window_sec(self) -> float:
        return self._window_sec_val

    @window_sec.setter
    def window_sec(self, value: float) -> None:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("window_sec must be > 0")
        self._window_sec_val = value

    def evaluate(
        self, req: GateRequest, *, killed: bool, quota_zeroed: bool
    ) -> GateDecision | None:
        """Note: on a local admit, this consumes a window slot (appends the timestamp)
        immediately, before returning None -- i.e. before any later gate in the same
        GateChain runs. GateChain is a single forward pass with no check-then-commit/
        rollback: if a later gate (e.g. TokenGate) subsequently denies the same request,
        this slot is NOT refunded and only ages out naturally after window_sec. Only
        killed/quota_zeroed containment traffic is special-cased to skip consumption (see
        below). Callers should place RateWindowGate last in a chain when possible, or
        accept that traffic ultimately denied by a later gate still burns this gate's
        rate-limit budget.
        """
        # Containment-period traffic must not consume quota; leave the decision to a
        # containment-aware gate later in the chain (e.g. KillSwitchGate). Without this,
        # requests denied elsewhere for containment reasons would still burn window slots,
        # starving legitimate traffic once containment lifts.
        if killed or quota_zeroed:
            return None
        now = self._clock.now()
        cutoff = now - self.window_sec

        # M1: the evict-check-append triple must be atomic so that concurrent
        # threads under a ThreadPoolExecutor cannot both see len < max_calls and
        # both append, overcounting admissions.  The lock is not held across any
        # I/O; only in-memory deque operations are inside the critical section.
        with self._lock:
            # Evict entries that have slid outside the window.
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()

            if len(self._timestamps) >= self.max_calls:
                return GateDecision(
                    self.deny_outcome,
                    reason=f"rate {len(self._timestamps)}/{self.max_calls} per {self.window_sec}s exceeded",
                    gate=self.name,
                )

            self._timestamps.append(now)
        return None
