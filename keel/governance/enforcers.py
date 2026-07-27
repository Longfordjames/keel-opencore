"""Real kill-switch enforcement backends.

In keel-core the kill switch's higher levels flip in-process flags (containment
*signals*). An enforcer turns a signal into a real-world action. This module ships the
one enforcement backend that is genuinely real on a single host and needs no cloud
credentials: kill the worker processes.

    enforcer = ProcessRegistryEnforcer()
    kernel.kill.register_enforcer(enforcer)
    proc = subprocess.Popen(...); enforcer.track_process(proc)
    ...
    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "breach")   # -> SIGKILL to proc

This makes the QUOTA_ZERO+ level a *real* stop for locally-spawned workers, not a
simulation. Cloud-level enforcement (IAM revoke / network cut / power off) lives in
keel-pro because it requires credentials and is environment-specific.
"""

from __future__ import annotations

import os
import signal
import threading

from keel.kernel.types import KillLevel


class ProcessRegistryEnforcer:
    """Tracks worker PIDs and SIGKILLs them when the kill switch fires at/above a level.

    Safe to register as a kill enforcer: it never raises into the kill path (a missing
    or already-dead process is ignored), so a containment action cannot itself crash.
    """

    def __init__(self, trigger_at: KillLevel = KillLevel.QUOTA_ZERO,
                 sig: int = signal.SIGKILL) -> None:
        self._pids: set[int] = set()
        self._trigger_at = trigger_at
        self._sig = sig
        self._lock = threading.Lock()
        self.killed: list[int] = []

    def track(self, pid: int) -> None:
        with self._lock:
            self._pids.add(pid)

    def track_process(self, proc) -> None:
        """Track a subprocess.Popen (or anything with a .pid)."""
        self.track(proc.pid)

    def untrack(self, pid: int) -> None:
        with self._lock:
            self._pids.discard(pid)

    @property
    def tracked(self) -> set[int]:
        with self._lock:
            return set(self._pids)

    def __call__(self, level: KillLevel, reason_code: str) -> None:
        if level < self._trigger_at:
            return
        with self._lock:
            pids = list(self._pids)
            self._pids.clear()
        for pid in pids:
            try:
                os.kill(pid, self._sig)
                self.killed.append(pid)
            except ProcessLookupError:
                pass            # already gone
            except PermissionError:
                pass            # not ours to kill; best-effort
