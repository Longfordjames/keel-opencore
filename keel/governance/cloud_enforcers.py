"""Additional real kill-switch enforcement backends.

`governance/enforcers.py` ships `ProcessRegistryEnforcer` — the SIGKILL backend that is
genuinely real on a single host with no credentials. This module adds three more *real
local* (or operator-credentialed) enforcement backends, each a callable
``(level, reason_code) -> None`` you register via ``kernel.kill.register_enforcer``:

- ``FileLockdownEnforcer`` — on kill, chmod the given paths read-only (``0o444`` files /
  ``0o555`` dirs). A real, revocable local containment: a contained worker can no longer
  write to the locked artifacts. ``restore()`` puts the original modes back (operator
  intervention, like ``KillSwitch.reset``).
- ``CommandEnforcer`` — on kill, run a configurable command (e.g. an operator's
  ``firewall-cut.sh``) via :mod:`subprocess`. The generic real-action hook: anything an
  operator can script — drop a firewall rule, page on-call, detach a volume — becomes a
  kill-switch effect.
- ``CloudIAMEnforcer`` — a thin seam that calls an injected ``revoke_fn(level, reason)``.
  Wiring a *real* cloud SDK (GCP ``iam`` / AWS ``sts``/``iam`` credential revocation)
  lives in **keel-pro** and is operator-credentialed: it needs admin credentials and is
  environment-specific, so core only ships the dependency-injection seam and tests it
  with a fake ``revoke_fn``.

Design invariant (shared with ``ProcessRegistryEnforcer``): an enforcer must not raise
into the kill path. ``KillSwitch.trigger`` calls every registered enforcer inline, so a
backend that threw would corrupt containment for the enforcers after it. Each enforcer
here therefore catches its own failures, records them on ``self.errors``, and returns —
a best-effort real action, never a crash. Pure stdlib only (``os``, ``stat``,
``subprocess``).
"""

from __future__ import annotations

import os
import stat
import subprocess
from collections.abc import Callable, Sequence

from keel.kernel.types import KillLevel

# Read-only permission bits applied on lockdown.
_RO_FILE = 0o444   # r--r--r--
_RO_DIR = 0o555    # r-xr-xr-x  (dirs need +x to remain traversable)


class FileLockdownEnforcer:
    """On kill, make the configured paths read-only — a real, revocable local containment.

    For each path that exists, its current mode is saved and replaced with ``0o444``
    (files) or ``0o555`` (directories), so a contained worker can no longer write to or
    delete the locked artifacts. Idempotent: re-triggering will not clobber the saved
    original mode. ``restore()`` puts the original modes back (operator intervention).

    Never raises into the kill path: a missing path or a chmod that fails (e.g. not the
    owner) is recorded on ``self.errors`` and skipped, so containment cannot itself crash.
    """

    def __init__(self, paths: Sequence[str | os.PathLike],
                 trigger_at: KillLevel = KillLevel.QUOTA_ZERO) -> None:
        self._paths = [os.fspath(p) for p in paths]
        self._trigger_at = trigger_at
        # path -> original st_mode bits, captured on first lockdown (for restore()).
        self._saved: dict[str, int] = {}
        self.locked: list[str] = []
        self.errors: list[tuple[str, str]] = []

    @property
    def trigger_at(self) -> KillLevel:
        return self._trigger_at

    def __call__(self, level: KillLevel, reason_code: str) -> None:
        if level < self._trigger_at:
            return
        for path in self._paths:
            try:
                st = os.stat(path)
            except OSError as exc:
                self.errors.append((path, f"stat: {exc}"))
                continue
            ro = _RO_DIR if stat.S_ISDIR(st.st_mode) else _RO_FILE
            try:
                # Save the original mode once (first lockdown), so restore() is faithful
                # even across repeated triggers.
                if path not in self._saved:
                    self._saved[path] = stat.S_IMODE(st.st_mode)
                os.chmod(path, ro)
                self.locked.append(path)
            except OSError as exc:
                self.errors.append((path, f"chmod: {exc}"))

    def restore(self) -> None:
        """Operator-only: restore the saved original modes (mirrors KillSwitch.reset)."""
        for path, mode in list(self._saved.items()):
            try:
                os.chmod(path, mode)
            except OSError as exc:
                self.errors.append((path, f"restore: {exc}"))
        self._saved.clear()
        self.locked.clear()


class CommandEnforcer:
    """On kill, run a configurable command via :mod:`subprocess` — the generic real hook.

    ``argv`` is a command vector (``["./firewall-cut.sh", "--all"]``). On a kill at/above
    ``trigger_at`` the command is run with ``shell=False`` (no shell injection) and a
    bounded timeout. The completed process is appended to ``self.runs``; a non-zero exit,
    a timeout, or a missing binary is recorded on ``self.errors`` and does not raise into
    the kill path.
    """

    def __init__(self, argv: Sequence[str],
                 trigger_at: KillLevel = KillLevel.NETWORK_CUT,
                 timeout: float = 30.0,
                 env: dict[str, str] | None = None) -> None:
        if not argv:
            raise ValueError("argv must be a non-empty command vector")
        self._argv = list(argv)
        self._trigger_at = trigger_at
        self._timeout = timeout
        self._env = env
        self.runs: list[subprocess.CompletedProcess] = []
        self.errors: list[str] = []

    @property
    def trigger_at(self) -> KillLevel:
        return self._trigger_at

    def __call__(self, level: KillLevel, reason_code: str) -> None:
        if level < self._trigger_at:
            return
        try:
            cp = subprocess.run(
                self._argv,
                capture_output=True,
                text=True,
                timeout=self._timeout,
                env=self._env,
                check=False,
            )
            self.runs.append(cp)
            if cp.returncode != 0:
                self.errors.append(
                    f"exit {cp.returncode}: {cp.stderr.strip() or '(no stderr)'}"
                )
        except (OSError, subprocess.SubprocessError) as exc:
            # Missing binary, timeout, etc. — best-effort; never crash containment.
            self.errors.append(f"{type(exc).__name__}: {exc}")


class CloudIAMEnforcer:
    """Seam for real cloud credential revocation — calls an injected ``revoke_fn``.

    Real IAM revocation (GCP ``google-cloud-iam`` / AWS ``boto3`` ``iam``/``sts``)
    requires admin credentials and is environment-specific, so it cannot live in
    dependency-free, no-network keel-core. This enforcer is the public injection seam:
    keel-pro supplies a credentialed ``revoke_fn(level, reason_code)`` that calls the
    cloud SDK; core ships and tests the seam with a fake function.

    On a kill at/above ``trigger_at`` it invokes ``revoke_fn(level, reason_code)`` and
    records the call on ``self.calls``. A failure in ``revoke_fn`` is captured on
    ``self.errors`` rather than raised into the kill path.
    """

    def __init__(self, revoke_fn: Callable[[KillLevel, str], None],
                 trigger_at: KillLevel = KillLevel.IAM_REVOKE) -> None:
        if not callable(revoke_fn):
            raise TypeError("revoke_fn must be callable")
        self._revoke_fn = revoke_fn
        self._trigger_at = trigger_at
        self.calls: list[tuple[KillLevel, str]] = []
        self.errors: list[str] = []

    @property
    def trigger_at(self) -> KillLevel:
        return self._trigger_at

    def __call__(self, level: KillLevel, reason_code: str) -> None:
        if level < self._trigger_at:
            return
        try:
            self._revoke_fn(level, reason_code)
            self.calls.append((level, reason_code))
        except Exception as exc:  # noqa: BLE001 — a backend fault must not crash the kill
            self.errors.append(f"{type(exc).__name__}: {exc}")
