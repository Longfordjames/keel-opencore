"""Adversarial tests for SANDBOX + GOVERNANCE periphery review.

Covers the findings in docs/REVIEW_SANDBOX_GOV.md:
  F1 — BudgetLedger negative-charge cap bypass (FIXED in this review)
  F2 — BudgetLedger 1e-9 tolerance lets charge() slightly exceed cap
  F3 — ScopedSandbox symlink escape (advisory-only check, not OS enforcement)
  F4 — IsolatedWorker._verify_artifacts does not catch unreported writes
  F5 — ProcessRegistryEnforcer silently drops PermissionError (no error record)
  F6 — FileLockdownEnforcer.locked grows unboundedly on repeated triggers
  F7 — BudgetLedger TOCTOU: can_afford() → charge() is not atomic
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from keel.governance.budget import BudgetConfig, BudgetLedger
from keel.governance.cloud_enforcers import FileLockdownEnforcer
from keel.governance.enforcers import ProcessRegistryEnforcer
from keel.kernel.types import KillLevel
from keel.sandbox.scoped_dir import ScopedSandbox


# ---------------------------------------------------------------------------
# F1 — Negative charge bypass (FIX VERIFICATION)
# ---------------------------------------------------------------------------

class TestNegativeChargeFix:
    """budget.py line 62: charge() must reject usd <= 0 to prevent cap bypass."""

    def test_negative_charge_rejected(self):
        """A negative charge must return False and not reduce spent()."""
        ledger = BudgetLedger(BudgetConfig(hard_cap_usd=5.0))
        for _ in range(5):
            ledger.charge(1.0, channel="a", model="m", tokens=1, episode_id="e")
        assert ledger.spent() == 5.0
        assert ledger.remaining() == 0.0

        # Attack: caller tries to refund 5.0 to reopen headroom
        ok = ledger.charge(-5.0, channel="a", model="m", tokens=1, episode_id="e")
        assert ok is False, "negative charge must be rejected"
        assert ledger.spent() == 5.0, "spent() must not change after rejected negative charge"
        assert ledger.remaining() == 0.0, "remaining() must not reopen after rejected negative charge"

    def test_zero_charge_rejected(self):
        """A zero charge must also return False (adds noise, no cost signal)."""
        ledger = BudgetLedger(BudgetConfig(hard_cap_usd=1.0))
        ok = ledger.charge(0.0, channel="a", model="m", tokens=1, episode_id="e")
        assert ok is False, "zero charge must be rejected"
        assert ledger.spent() == 0.0

    def test_negative_charge_cannot_double_spend_cap(self):
        """Full cap-bypass attack: exhaust cap, negative refund, then re-spend; must fail."""
        cap = 10.0
        ledger = BudgetLedger(BudgetConfig(hard_cap_usd=cap))
        # Exhaust the cap
        for _ in range(10):
            assert ledger.charge(1.0, channel="a", model="m", tokens=1, episode_id="e")
        assert ledger.remaining() == 0.0

        # Attempt refund to reopen headroom
        refund_ok = ledger.charge(-10.0, channel="a", model="m", tokens=1, episode_id="e")
        assert refund_ok is False

        # Now try to re-spend: must be denied because cap is still exhausted
        respend_ok = ledger.charge(1.0, channel="b", model="m", tokens=1, episode_id="e")
        assert respend_ok is False, "cap must remain exhausted after rejected negative charge"
        assert ledger.spent() == cap


# ---------------------------------------------------------------------------
# F2 — 1e-9 tolerance allows trivial overspend
# ---------------------------------------------------------------------------

class TestToleranceOverspend:
    """The 1e-9 tolerance in _would_exceed means a charge of cap + 5e-10 is accepted."""

    def test_tiny_overspend_is_accepted(self):
        """A charge 5e-10 over cap passes the 1e-9 guard — documented accepted risk."""
        ledger = BudgetLedger(BudgetConfig(hard_cap_usd=1.0))
        # 1.0 + 5e-10 = 1.0000000005 which is NOT > 1.0 + 1e-9 = 1.000000001
        # So it passes.
        ok = ledger.charge(1.0 + 5e-10, channel="a", model="m", tokens=1, episode_id="e")
        assert ok is True
        assert ledger.spent() > 1.0, "spent is trivially over cap due to 1e-9 guard"

    def test_charge_clearly_over_cap_is_rejected(self):
        """A charge 2e-9 over cap is correctly rejected."""
        ledger = BudgetLedger(BudgetConfig(hard_cap_usd=1.0))
        ok = ledger.charge(1.0 + 2e-9, channel="a", model="m", tokens=1, episode_id="e")
        assert ok is False


# ---------------------------------------------------------------------------
# F3 — ScopedSandbox symlink escape (advisory check, not OS enforcement)
# ---------------------------------------------------------------------------

class TestSandboxSymlinkEscape:
    """
    assert_inside / contains correctly reject symlinks pointing outside,
    but a worker that writes through such a symlink WITHOUT calling assert_inside
    is NOT stopped — the sandbox is advisory, not OS-enforced.

    This test documents the behaviour, not a fix (OS enforcement requires
    chroot/namespaces, which are out of scope for keel-core).
    """

    def test_contains_rejects_path_through_outside_symlink(self, tmp_path: Path):
        """contains() correctly returns False for a path that resolves outside."""
        base = tmp_path / "base"
        base.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()

        with ScopedSandbox(base, scope="s/**", use_git_worktree=False) as sbx:
            # Create symlink inside sandbox -> outside dir
            (sbx.path / "link").symlink_to(outside)
            evil = sbx.path / "link" / "escape.txt"
            assert not sbx.contains(evil), "symlink escape must not be considered inside"

    def test_write_through_symlink_physically_escapes(self, tmp_path: Path):
        """A worker can write outside the sandbox via a symlink without triggering any check."""
        base = tmp_path / "base"
        base.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()

        with ScopedSandbox(base, scope="s/**", use_git_worktree=False) as sbx:
            (sbx.path / "link").symlink_to(outside)
            # Simulate a worker writing through the symlink without calling assert_inside
            (sbx.path / "link" / "escaped.txt").write_text("outside!")

        # File physically landed outside the sandbox
        assert (outside / "escaped.txt").exists()
        assert (outside / "escaped.txt").read_text() == "outside!"

    def test_assert_inside_raises_on_symlink_escape(self, tmp_path: Path):
        """If the worker calls assert_inside, symlink escapes are caught."""
        from keel.sandbox.scoped_dir import PathTraversalError

        base = tmp_path / "base"
        base.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()

        with ScopedSandbox(base, scope="s/**", use_git_worktree=False) as sbx:
            (sbx.path / "link").symlink_to(outside)
            with pytest.raises(PathTraversalError):
                sbx.assert_inside(sbx.path / "link" / "escape.txt")


# ---------------------------------------------------------------------------
# F4 — IsolatedWorker._verify_artifacts only checks reported artifact paths
# ---------------------------------------------------------------------------

class TestIsolatedWorkerArtifactGap:
    """
    _verify_artifacts blocks an outer artifact from appearing in WorkerResult.artifacts,
    but a worker that writes outside the sandbox WITHOUT reporting the path is not caught.
    """

    def test_unreported_write_through_symlink_is_not_caught(self, tmp_path: Path):
        """A worker writing through a symlink and not reporting it bypasses _verify_artifacts."""
        from keel.kernel import Kernel
        from keel.kernel.types import ExecutionContext
        from keel.sandbox import IsolatedWorker
        from keel.workers.base import Capability, TaskSpec, WorkerAdapter, WorkerResult

        outside = tmp_path / "outside"
        outside.mkdir()
        base = tmp_path / "base"
        base.mkdir()

        class EscaperWorker(WorkerAdapter):
            name = "escaper"
            def __init__(self, outside_dir: Path) -> None:
                self._outside = outside_dir
            def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
                cap.spend()
                # Create symlink inside workdir -> outside, then write through it
                workdir = Path(task.workdir)
                (workdir / "link").symlink_to(self._outside)
                (workdir / "link" / "secret.txt").write_text("escaped!")
                # Do NOT report this path in artifacts
                return WorkerResult(task_id=task.task_id, ok=True, artifacts=[])

        kernel = Kernel()
        ctx = ExecutionContext(episode_id="ep", agent_id="a", scope="s/**")
        token = kernel.authorize(ctx, quota=5)
        assert token is not None
        cap = Capability(kernel, token, "s/**")

        iw = IsolatedWorker(EscaperWorker(outside), base_dir=base, use_git_worktree=False)
        task = TaskSpec("t1", "ep", "escape", scope="s/**")
        result = iw.run(task, cap)

        # IsolatedWorker sees ok=True because no artifact was reported
        assert result.ok is True
        # But the write physically landed outside
        assert (outside / "secret.txt").exists(), (
            "write escaped the sandbox undetected — _verify_artifacts only checks reported paths"
        )


# ---------------------------------------------------------------------------
# F5 — ProcessRegistryEnforcer: PermissionError is silently swallowed
# ---------------------------------------------------------------------------

class TestProcessRegistryEnforcerPermissionSilence:
    """
    When os.kill(pid, sig) raises PermissionError (wrong owner or unprivileged),
    the enforcer swallows it silently: the PID is removed from _pids but not added
    to any error list, so the audit log has no record of the failed kill.
    """

    def test_permission_error_not_recorded(self):
        """PermissionError is caught but NOT recorded — killed list stays empty."""
        enforcer = ProcessRegistryEnforcer()
        # PID 1 (init) — we definitely cannot SIGKILL it
        enforcer.track(1)
        enforcer(KillLevel.QUOTA_ZERO, "test")
        # PID 1 was not killed
        assert 1 not in enforcer.killed
        # And no error was recorded (unlike FileLockdownEnforcer which has self.errors)
        assert not hasattr(enforcer, "errors"), (
            "ProcessRegistryEnforcer has no errors list — PermissionError is silently dropped"
        )

    def test_pids_cleared_even_when_kill_fails(self):
        """After a failed kill, the PID is still cleared from tracking."""
        enforcer = ProcessRegistryEnforcer()
        enforcer.track(1)
        enforcer(KillLevel.QUOTA_ZERO, "test")
        # PID 1 no longer tracked (it was cleared before the kill attempt)
        assert 1 not in enforcer.tracked


# ---------------------------------------------------------------------------
# F6 — FileLockdownEnforcer.locked grows on repeated triggers
# ---------------------------------------------------------------------------

class TestFileLockdownRepeatedTrigger:
    """locked list is never deduplicated — each trigger call appends the same path."""

    def test_locked_grows_on_repeated_trigger(self, tmp_path: Path):
        f = tmp_path / "artifact.txt"
        f.write_text("data")
        enforcer = FileLockdownEnforcer([str(f)])
        enforcer(KillLevel.QUOTA_ZERO, "r1")
        enforcer(KillLevel.QUOTA_ZERO, "r2")
        enforcer(KillLevel.QUOTA_ZERO, "r3")
        assert len(enforcer.locked) == 3, (
            f"locked has {len(enforcer.locked)} entries; expected 3 (grows unboundedly)"
        )
        # The _saved dict IS idempotent (checked with 'if path not in self._saved')
        assert len(enforcer._saved) == 1, "_saved should only store mode once"

    def test_saved_mode_is_idempotent(self, tmp_path: Path):
        """The original mode is captured only once even across multiple triggers."""
        f = tmp_path / "file.txt"
        f.write_text("x")
        original_mode = os.stat(str(f)).st_mode
        enforcer = FileLockdownEnforcer([str(f)])
        enforcer(KillLevel.QUOTA_ZERO, "r1")
        # restore and trigger again to confirm saved mode is not clobbered
        enforcer.restore()
        enforcer(KillLevel.QUOTA_ZERO, "r2")
        import stat
        saved = enforcer._saved.get(str(f))
        assert saved == stat.S_IMODE(original_mode), "saved mode must be the original, not 0o444"


# ---------------------------------------------------------------------------
# F7 — BudgetLedger: can_afford() → charge() TOCTOU
# ---------------------------------------------------------------------------

class TestBudgetLedgerTOCTOU:
    """
    can_afford() and charge() are two separate, unguarded reads and writes.
    BudgetScheduler calls them sequentially in _run_one(), which is invoked from a
    ThreadPoolExecutor.  In principle, two threads could both pass can_afford() before
    either records its charge, resulting in a double-spend above the cap.

    The CPython GIL makes this race very hard to observe in practice, but the logical
    race is real and would fire on free-threaded builds or other Python runtimes.
    This test documents the absence of a lock (not a fix — fixing requires adding
    threading.Lock to BudgetLedger or making charge() the sole gate).
    """

    def test_charge_is_the_single_gate_not_can_afford(self):
        """charge() must be the authoritative gate — calling can_afford() first is unsafe."""
        ledger = BudgetLedger(BudgetConfig(hard_cap_usd=1.0))
        # Even if can_afford() says True, charge() enforces the cap.
        # But with no lock, two threads between can_afford and charge can both succeed.
        # Demonstrate: manually interleave to confirm the logical gap.
        ledger.charge(0.6, channel="a", model="m", tokens=1, episode_id="e")
        # Now remaining is 0.40; can_afford(0.45) is False
        assert not ledger.can_afford(0.45)
        # But if someone sneaks a negative charge here (before fix), headroom could reopen.
        # Post-fix: confirm negative charge is rejected
        ledger.charge(-0.3, channel="a", model="m", tokens=1, episode_id="e")
        assert not ledger.can_afford(0.45), (
            "negative charge must not reopen headroom after fix"
        )

    def test_no_lock_attribute_on_budget_ledger(self):
        """Document: BudgetLedger has no threading.Lock — concurrent callers are not serialized."""
        ledger = BudgetLedger()
        has_lock = isinstance(getattr(ledger, "_lock", None), type(threading.Lock()))
        assert not has_lock, (
            "BudgetLedger has no _lock — this test documents the absence; "
            "adding one would fix the TOCTOU (F7)"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
