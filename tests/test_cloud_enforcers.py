"""Tests for the real kill-switch enforcement backends in governance.cloud_enforcers.

Each test builds a *real* Kernel, registers an enforcer on its kill switch, fires
``kernel.trigger_kill`` (the same path the orchestrator uses), and asserts the real
effect — not a simulation:

- FileLockdownEnforcer: a temp file is actually made read-only on kill, then restored.
- CommandEnforcer: a configured command actually runs (it touches a sentinel file).
- CloudIAMEnforcer: an injected revoke_fn is actually called on kill, and NOT called
  below the trigger level (no false containment).

The trigger-level boundary is pinned for every enforcer (fires at/above, no-op below),
matching the monotonic ``>=`` semantics of the kill switch.
"""

from __future__ import annotations

import os
import stat
import sys

import pytest

from keel.governance import (
    CloudIAMEnforcer,
    CommandEnforcer,
    FileLockdownEnforcer,
)
from keel.kernel import Kernel, KillLevel

# Skip the chmod-based lockdown assertions when running as root, where the read-only
# bits do not actually deny the owner a write (root bypasses DAC).
_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


def _writable(path: str) -> bool:
    return os.access(path, os.W_OK)


# --- FileLockdownEnforcer --------------------------------------------------------------

@pytest.mark.skipif(_ROOT, reason="root bypasses read-only file mode")
def test_file_lockdown_makes_file_read_only_on_kill(tmp_path):
    f = tmp_path / "artifact.txt"
    f.write_text("worker output")
    assert _writable(str(f))                       # writable before kill

    enforcer = FileLockdownEnforcer([str(f)])
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    k.trigger_kill(KillLevel.QUOTA_ZERO, "breach")

    assert not _writable(str(f))                   # real containment: no longer writable
    assert stat.S_IMODE(os.stat(f).st_mode) == 0o444
    assert str(f) in enforcer.locked
    assert enforcer.errors == []
    with pytest.raises(PermissionError):
        with open(f, "w"):
            pass

    # restore() reverts the original mode (operator intervention).
    enforcer.restore()
    assert _writable(str(f))
    f.write_text("restored")                       # writable again


@pytest.mark.skipif(_ROOT, reason="root bypasses read-only dir mode")
def test_file_lockdown_locks_directory_with_exec_bit(tmp_path):
    d = tmp_path / "scope"
    d.mkdir()
    enforcer = FileLockdownEnforcer([str(d)])
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    k.trigger_kill(KillLevel.QUOTA_ZERO, "breach")

    assert stat.S_IMODE(os.stat(d).st_mode) == 0o555   # dir keeps +x to stay traversable
    assert not _writable(str(d))                       # cannot create new entries
    enforcer.restore()
    assert _writable(str(d))


def test_file_lockdown_does_not_fire_below_trigger(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    enforcer = FileLockdownEnforcer([str(f)], trigger_at=KillLevel.QUOTA_ZERO)
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    k.trigger_kill(KillLevel.FREEZE, "pause")          # below QUOTA_ZERO

    assert enforcer.locked == []
    if not _ROOT:
        assert _writable(str(f))                       # untouched


def test_file_lockdown_missing_path_records_error_but_does_not_raise(tmp_path):
    missing = tmp_path / "nope.txt"
    enforcer = FileLockdownEnforcer([str(missing)])
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    # Must not raise into the kill path even though the path is absent.
    k.trigger_kill(KillLevel.QUOTA_ZERO, "breach")

    assert enforcer.locked == []
    assert len(enforcer.errors) == 1 and "stat" in enforcer.errors[0][1]


# --- CommandEnforcer -------------------------------------------------------------------

def test_command_enforcer_runs_command_on_kill(tmp_path):
    sentinel = tmp_path / "firewall-cut.done"
    assert not sentinel.exists()

    # A stand-in for an operator's firewall-cut.sh: it touches a sentinel file.
    argv = [sys.executable, "-c", f"open({str(sentinel)!r}, 'w').close()"]
    enforcer = CommandEnforcer(argv, trigger_at=KillLevel.NETWORK_CUT)
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    k.trigger_kill(KillLevel.NETWORK_CUT, "exfil")

    assert sentinel.exists()                       # the real command actually ran
    assert len(enforcer.runs) == 1
    assert enforcer.runs[0].returncode == 0
    assert enforcer.errors == []


def test_command_enforcer_does_not_fire_below_trigger(tmp_path):
    sentinel = tmp_path / "should-not-exist"
    argv = [sys.executable, "-c", f"open({str(sentinel)!r}, 'w').close()"]
    enforcer = CommandEnforcer(argv, trigger_at=KillLevel.NETWORK_CUT)
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    k.trigger_kill(KillLevel.QUOTA_ZERO, "breach")  # QUOTA_ZERO(3) < NETWORK_CUT(5)

    assert not sentinel.exists()
    assert enforcer.runs == []


def test_command_enforcer_nonzero_exit_recorded_not_raised():
    enforcer = CommandEnforcer([sys.executable, "-c", "import sys; sys.exit(7)"],
                               trigger_at=KillLevel.QUOTA_ZERO)
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    k.trigger_kill(KillLevel.QUOTA_ZERO, "x")       # must not raise

    assert len(enforcer.runs) == 1 and enforcer.runs[0].returncode == 7
    assert len(enforcer.errors) == 1 and "exit 7" in enforcer.errors[0]


def test_command_enforcer_missing_binary_recorded_not_raised():
    enforcer = CommandEnforcer(["this-binary-does-not-exist-keel"],
                               trigger_at=KillLevel.QUOTA_ZERO)
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    k.trigger_kill(KillLevel.QUOTA_ZERO, "x")       # must not raise

    assert enforcer.runs == []
    assert len(enforcer.errors) == 1


def test_command_enforcer_rejects_empty_argv():
    with pytest.raises(ValueError):
        CommandEnforcer([])


# --- CloudIAMEnforcer ------------------------------------------------------------------

def test_cloud_iam_enforcer_calls_revoke_fn_on_kill():
    calls: list[tuple[KillLevel, str]] = []

    def fake_revoke(level: KillLevel, reason: str) -> None:
        calls.append((level, reason))

    enforcer = CloudIAMEnforcer(fake_revoke, trigger_at=KillLevel.IAM_REVOKE)
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    k.trigger_kill(KillLevel.IAM_REVOKE, "cred_compromise")

    assert calls == [(KillLevel.IAM_REVOKE, "cred_compromise")]
    assert enforcer.calls == [(KillLevel.IAM_REVOKE, "cred_compromise")]
    assert enforcer.errors == []


def test_cloud_iam_enforcer_not_called_below_trigger():
    calls: list = []
    enforcer = CloudIAMEnforcer(lambda lvl, r: calls.append((lvl, r)),
                                trigger_at=KillLevel.IAM_REVOKE)
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    # QUOTA_ZERO(3) is below IAM_REVOKE(4): the revoke_fn must NOT fire (no false revoke).
    k.trigger_kill(KillLevel.QUOTA_ZERO, "breach")

    assert calls == []
    assert enforcer.calls == []


def test_cloud_iam_enforcer_fires_at_higher_level_than_trigger():
    calls: list = []
    enforcer = CloudIAMEnforcer(lambda lvl, r: calls.append(lvl),
                                trigger_at=KillLevel.IAM_REVOKE)
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    # POWER_OFF(6) >= IAM_REVOKE(4): monotonic — a higher kill still triggers revoke.
    k.trigger_kill(KillLevel.POWER_OFF, "pull_plug")

    assert calls == [KillLevel.POWER_OFF]


def test_cloud_iam_enforcer_backend_fault_recorded_not_raised():
    def boom(level: KillLevel, reason: str) -> None:
        raise RuntimeError("cloud SDK 503")

    enforcer = CloudIAMEnforcer(boom, trigger_at=KillLevel.IAM_REVOKE)
    k = Kernel()
    k.kill.register_enforcer(enforcer)

    # A backend fault must be captured, not raised into the kill path.
    k.trigger_kill(KillLevel.IAM_REVOKE, "x")

    assert enforcer.calls == []
    assert len(enforcer.errors) == 1 and "RuntimeError" in enforcer.errors[0]


def test_cloud_iam_enforcer_rejects_non_callable():
    with pytest.raises(TypeError):
        CloudIAMEnforcer(revoke_fn=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
