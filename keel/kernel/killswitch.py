"""Graded out-of-band kill switch.

The agents being orchestrated can neither veto nor (by design) observe the trigger
path. In keel-core the higher levels (IAM_REVOKE / NETWORK_CUT / POWER_OFF) are
*simulated* in-process; keel-pro binds them to real enforcement backends (cloud IAM,
firewall, power). The honest distinction is documented in ARCHITECTURE.md.

Ported from twin_shadow.tcb.kill_switch (tested).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from keel.kernel.types import KillLevel


@dataclass
class KillEvent:
    level: KillLevel
    reason_code: str
    timestamp: float
    visible_to_untrusted: bool = False
    enforcer_errors: list[str] = field(default_factory=list)
    # True when this trigger() call was a no-op because its level was <= the highest level already
    # triggered (KillSwitch._max_triggered_level) — no new KillEvent was appended to self._events and
    # no enforcer was re-run. NOTE: this is a level-ordinal comparison, not a per-flag one — a level
    # that shares its three containment FLAGS with the one below it (ROLLBACK/IAM_REVOKE/POWER_OFF) is
    # still NOT a no-op, since it is a materially higher level with its own enforcer-relevant meaning.
    already_active: bool = False


class KillSwitch:
    """Out-of-band kill switch with graded, monotonic effects."""

    def __init__(self) -> None:
        self._armed = True
        self._events: list[KillEvent] = []
        self._frozen = False
        self._quota_zeroed = False
        self._network_cut = False
        self._max_triggered_level: KillLevel | None = None
        # Containment-state lock. The flag SET in trigger() and the flag READS (is_frozen/quota_zeroed)
        # are serialized through it, giving a well-defined happens-before so a concurrent spend that reads
        # the flags (under the token lock, via kernel._kill_active) cannot observe a half-applied trigger.
        # Previously trigger() mutated the flags with no lock, leaving the kill<->spend race undefined (C2).
        self._lock = threading.Lock()
        # Optional real-enforcement hooks (keel-pro wires these). Each receives the level.
        self._enforcers: list[Callable[[KillLevel, str], None]] = []
        # Hooks run on reset() — e.g. to restore token validity that a kill revoked.
        self._reset_hooks: list[Callable[[], None]] = []

    @property
    def is_frozen(self) -> bool:
        with self._lock:
            return self._frozen

    @property
    def quota_zeroed(self) -> bool:
        with self._lock:
            return self._quota_zeroed

    @property
    def network_cut(self) -> bool:
        with self._lock:
            return self._network_cut

    @property
    def is_armed(self) -> bool:
        return self._armed

    def register_enforcer(self, fn: Callable[[KillLevel, str], None]) -> None:
        """Attach a real-world enforcement backend (keel-pro)."""
        self._enforcers.append(fn)

    def register_reset(self, fn: Callable[[], None]) -> None:
        """Attach a hook run on reset() (e.g. restore token validity a kill revoked)."""
        self._reset_hooks.append(fn)

    def trigger(self, level: KillLevel, reason_code: str) -> KillEvent:
        if not isinstance(level, KillLevel):
            raise ValueError(
                f"KillSwitch.trigger() requires a KillLevel member, got {level!r} "
                f"({type(level).__name__}); refusing to apply containment on an unvalidated level"
            )
        if not self._armed:
            raise RuntimeError("kill switch disarmed")
        with self._lock:
            # Idempotency: if this level is at or below the highest level already triggered,
            # return a no-op event without appending to history or re-running enforcers.
            # Compare KillLevel values directly (not reconstructed from the three flags), so
            # intervening levels that share flags (ROLLBACK/IAM_REVOKE/POWER_OFF) still fire.
            if self._max_triggered_level is not None and level <= self._max_triggered_level:
                return KillEvent(
                    level=level,
                    reason_code=reason_code,
                    timestamp=time.time(),
                    already_active=True,
                )
            # Set the containment flags ATOMICALLY under the lock and BEFORE running any enforcer, so a
            # concurrent spend reading them (kernel._kill_active, under the token lock) sees all-or-nothing.
            # This is the write side of the C2 fix; the enforcers run OUTSIDE the lock (they may be slow or
            # re-enter the kernel) but only after containment is already in force.
            self._max_triggered_level = level
            if level >= KillLevel.FREEZE:
                self._frozen = True
            if level >= KillLevel.QUOTA_ZERO:
                self._quota_zeroed = True
            if level >= KillLevel.NETWORK_CUT:
                self._network_cut = True
            event = KillEvent(level=level, reason_code=reason_code, timestamp=time.time())
            self._events.append(event)
        # Containment state is now set. Run every enforcer, isolating failures so one bad backend
        # cannot skip the others — and record (not swallow) failures on the event for the audit log.
        for fn in self._enforcers:
            try:
                fn(level, reason_code)
            except Exception as exc:  # noqa: BLE001 — a backend failure must not abort containment
                event.enforcer_errors.append(f"{getattr(fn, '__name__', repr(fn))}: {exc!r}")
        return event

    def reset(self) -> None:
        """Operator-only reset (simulates physical intervention).

        Concurrency note: unlike ``trigger()`` -- which ``Kernel.trigger_kill()`` wraps in
        ``tokens._lock`` for the whole call, including enforcers, to linearize against
        ``TokenAuthority.consume()`` (the C2 fix) -- ``reset()`` only takes this KillSwitch's own
        ``self._lock`` for the flag clear and runs ``_reset_hooks`` outside any token-authority
        lock. There is currently no in-tree production caller of ``reset()`` (it is an
        operator-only, out-of-band recovery action) and no ``tokens._lock``-serialized wrapper
        analogous to ``trigger_kill()``. If a future caller invokes ``reset()`` concurrently with
        an in-flight ``trigger()``/``trigger_kill()`` without adding its own external
        serialization, the reset can silently race and clear a just-triggered, still-executing
        kill.
        """
        with self._lock:
            self._frozen = False
            self._quota_zeroed = False
            self._network_cut = False
            self._max_triggered_level = None
        for fn in self._reset_hooks:   # e.g. TokenAuthority.restore — without this, tokens stay revoked
            fn()

    def events(self) -> list[KillEvent]:
        return list(self._events)
