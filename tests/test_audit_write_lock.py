"""Regression: CONCURRENT writers to the same --audit must fail closed, not silently FORK.

keel_bugs.log ops #2, MULTI-PROCESS arm (probe-confirmed 2026-07-16). iter-#252 closed the
SEQUENTIAL reuse fork (a 2nd run over a file a PRIOR, already-exited run left). This narrows the
CONCURRENT arm for cooperating writers on a local POSIX filesystem (BEST-EFFORT, NOT an absolute
close — see the kernel LIMITS: NFS/no-flock/external-sidecar-removal each leave it open): two LIVE
``keel run --audit X`` (or two live in-process ``Kernel``s on the same path) each build a FRESH
``AuditChain`` (tail = 64 zeros) and, because the exists-check → first-append window is not atomic
across processes, BOTH pass the ``'error'`` reconcile while the file is still empty and BOTH append
``prev_hash=0`` records → an interleaved on-disk FORK that later reads as ``verify()==False`` —
indistinguishable from a real tamper attack.

FIX: an advisory ``flock`` on a per-path ``<audit>.lock`` sidecar, taken at construction and held for
the kernel's life; a second LIVE writer is refused fail-closed with ``AuditWriteLockError``. Released
promptly by ``close()`` / ``with`` (or by deferred cyclic GC — the kill-enforcer cycle blocks prompt
refcount GC — and ALWAYS on process death, since flock leaves no stale lock). ADVISORY +
POSIX-only (needs ``fcntl``): serializes cooperating keel writers, degrades to an unenforced contract
where flock is unavailable. These tests pin the POSIX flock arms — the same-path in-process refusal,
the lock lifecycle, and the cross-process no-fork invariant. The BEST-EFFORT degrade arms (no fcntl /
unsupported FS / un-creatable sidecar) and the path-alias (symlink/hardlink) limit are DISCLOSED in
``_acquire_audit_write_lock`` rather than pinned here (they intentionally do not fail the run).
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import pytest

import keel.kernel.kernel as _kmod
from keel.kernel.audit import AuditChain
from keel.kernel.kernel import (
    AuditChainExistsError,
    AuditPathError,
    AuditWriteLockError,
    Kernel,
)

# The lock is a POSIX flock feature; on a platform without fcntl there is nothing to assert.
pytestmark = pytest.mark.skipif(_kmod.fcntl is None, reason="advisory audit lock needs POSIX fcntl")


def _record(kernel: Kernel, tag: str, n: int = 3) -> None:
    for i in range(n):
        kernel.record(episode_id=f"ep-{tag}", actor="C", action=f"{tag}_{i}", payload={"i": i})


# --- in-process: a second LIVE kernel on the same path is refused fail-closed --------------------

def test_second_live_kernel_same_path_refused(tmp_path: Path):
    """While k1 is LIVE (holding the lock), a second Kernel on the same path raises
    AuditWriteLockError — NOT a silent fork. k1 stays the sole writer; its chain still verifies."""
    audit = tmp_path / "a.jsonl"
    k1 = Kernel(audit_path=audit)
    _record(k1, "one")
    before = audit.read_bytes()

    with pytest.raises(AuditWriteLockError) as ei:
        Kernel(audit_path=audit)  # k1 still alive -> flock denies the 2nd writer
    assert "one writer per audit path" in str(ei.value)

    # The refused kernel wrote nothing; k1's chain is intact and verifies (no fork).
    assert audit.read_bytes() == before
    assert AuditChain(audit).load() is True
    k1.close()


def test_lock_released_by_close_allows_sequential_reuse(tmp_path: Path):
    """close() releases the lock, so a later (sequential) run can reopen the path to extend it."""
    audit = tmp_path / "a.jsonl"
    k1 = Kernel(audit_path=audit)
    _record(k1, "one", n=3)
    k1.close()  # prior run finished -> lock released

    k2 = Kernel(audit_path=audit, on_existing_audit="continue")
    _record(k2, "two", n=2)
    k2.close()

    chain = AuditChain(audit)
    assert chain.load() is True and len(chain) == 5  # extended cleanly, no fork


def test_lock_released_by_context_manager(tmp_path: Path):
    """`with Kernel(...)` releases the lock on exit, freeing the path for the next run."""
    audit = tmp_path / "a.jsonl"
    with Kernel(audit_path=audit) as k1:
        _record(k1, "one", n=2)
    with Kernel(audit_path=audit, on_existing_audit="continue") as k2:
        _record(k2, "two", n=1)
    chain = AuditChain(audit)
    assert chain.load() is True and len(chain) == 3


def test_refused_error_reconcile_releases_its_lock(tmp_path: Path):
    """An 'error' refusal (non-empty sequential reuse) must RELEASE the lock it acquired at
    construction, so a later in-process 'continue' is not blocked by a leaked lock."""
    audit = tmp_path / "a.jsonl"
    k1 = Kernel(audit_path=audit)
    _record(k1, "one", n=3)
    k1.close()

    with pytest.raises(AuditChainExistsError):
        Kernel(audit_path=audit)  # 'error' refuses the non-empty reuse (AFTER taking + releasing lock)

    # If the refused construction had leaked its lock, this 'continue' would raise AuditWriteLockError.
    k2 = Kernel(audit_path=audit, on_existing_audit="continue")
    _record(k2, "two", n=1)
    k2.close()
    assert AuditChain(audit).load() is True


def test_no_audit_path_holds_no_lock_and_close_is_idempotent(tmp_path: Path):
    """A Kernel with no audit_path takes no lock; close() is a safe idempotent no-op."""
    k = Kernel()
    assert k._audit_lock_file is None
    k.close()
    k.close()  # idempotent, no raise


def test_lock_is_on_sidecar_not_the_audit_file(tmp_path: Path):
    """The lock is taken on a <audit>.lock SIDECAR so the audit file's own create/size semantics —
    which the reconcile st_size gate + the verify empty-chain guard depend on — are untouched."""
    audit = tmp_path / "a.jsonl"
    k = Kernel(audit_path=audit)
    assert (tmp_path / "a.jsonl.lock").exists(), "sidecar lock file should be created for coordination"
    _record(k, "one", n=1)
    assert audit.exists()
    k.close()


def test_both_refusals_share_the_audit_path_error_base():
    """AuditWriteLockError (concurrent) and AuditChainExistsError (stale reuse) share a base so the
    CLI catches both uniformly and fails closed with exit 2."""
    assert issubclass(AuditWriteLockError, AuditPathError)
    assert issubclass(AuditChainExistsError, AuditPathError)


def test_construction_failure_after_cycle_releases_lock(tmp_path: Path, monkeypatch):
    """A construction failure AFTER the audit write lock is acquired must RELEASE the lock
    STRUCTURALLY — even once the kill-enforcer reference cycle has formed (which defers refcount
    __del__). We inject a failure at KillSwitch.register_reset (runs AFTER register_enforcer builds
    the self<->kill cycle) and, with cyclic GC DISABLED so __del__ cannot mask a leak, assert a later
    same-path construction is NOT falsely refused.

    This pins the reconcile-ONLY wrapper's blind spot: only the reconcile block released the lock, so
    a raise in the post-reconcile wiring (after the cycle) leaked it and a retry raised
    AuditWriteLockError with no live writer — until cyclic GC. The guard now wraps the WHOLE
    post-acquire construction, making lock-safety structural rather than an accident of statement
    order. (xAI-Grok verify leg, 2026-07-16; grounded against kernel.py __init__ ordering.)"""
    import gc

    audit = tmp_path / "a.jsonl"

    def _boom(self, *a, **k):  # register_reset is the last call in __init__ that could raise
        raise RuntimeError("injected post-cycle construction failure")

    monkeypatch.setattr(_kmod.KillSwitch, "register_reset", _boom)

    gc_was_enabled = gc.isenabled()
    gc.disable()  # the ONLY thing that may release the lock now is the explicit except handler
    try:
        with pytest.raises(RuntimeError, match="post-cycle"):
            Kernel(audit_path=audit)  # fails at register_reset — AFTER the self<->kill cycle formed
        # If that failed construction had LEAKED its lock (cycle defers __del__, GC off), this raises
        # AuditWriteLockError with no live writer. It must not — the except handler released it.
        monkeypatch.undo()  # restore register_reset so the retry constructs fully
        k2 = Kernel(audit_path=audit)  # fresh path -> reconcile proceeds; the lock must be free
        _record(k2, "ok", n=1)
        k2.close()
        assert AuditChain(audit).load() is True
    finally:
        if gc_was_enabled:
            gc.enable()


# --- cross-process: the real footgun, end-to-end ------------------------------------------------

def _mp_worker(path: str, barrier_start, barrier_hold, q) -> None:
    """Child process: race to construct a writer on the shared path, then append 4 records.

    Two barriers make the flock the DETERMINISTIC refusal path (not the sequential st_size reconcile):
    ``barrier_start`` releases both children to construct near-simultaneously; the WINNER then holds
    its lock at ``barrier_hold`` until the LOSER has already ATTEMPTED (and failed) construction — so
    the loser hits the LIVE flock (which is checked before st_size), guaranteeing AuditWriteLockError."""
    barrier_start.wait(timeout=30)
    try:
        k = Kernel(audit_path=path)
    except AuditPathError as e:
        barrier_hold.wait(timeout=30)  # unblock the winner (which is holding its lock at barrier_hold)
        q.put(("refused", type(e).__name__))
        return
    try:
        for i in range(4):
            k.record(episode_id="ep", actor="C", action=f"w{i}")
        barrier_hold.wait(timeout=30)  # stay LIVE (lock held) until the loser has attempted construction
        q.put(("wrote", None))
    finally:
        k.close()


def test_concurrent_processes_one_writer_no_fork(tmp_path: Path):
    """Two processes racing on the same --audit: exactly one writes; the other is refused by the LIVE
    flock (AuditWriteLockError, forced deterministic via the hold barrier — the winner keeps its lock
    until the loser has tried). The on-disk chain VERIFIES: no interleaved prev_hash=0 fork.

    That the flock is what closes this is not asserted by narrative — the same concurrent-construction
    scenario with the lock DISABLED (the positive control below) deterministically forks (records>4 /
    verified=False; the pre-fix probe observed 8 = two writers x 4 records)."""
    audit = tmp_path / "shared.jsonl"
    ctx = mp.get_context("fork")
    barrier_start = ctx.Barrier(2)
    barrier_hold = ctx.Barrier(2)
    q = ctx.Queue()
    procs = [ctx.Process(target=_mp_worker, args=(str(audit), barrier_start, barrier_hold, q))
             for _ in range(2)]
    for p in procs:
        p.start()
    outcomes = [q.get(timeout=30) for _ in range(2)]  # drain BEFORE join (avoid a full-pipe deadlock)
    for p in procs:
        p.join(timeout=30)
        assert not p.is_alive()

    # Exactly one wrote; the other was refused specifically by the flock (proves it fired, not the
    # sequential reconcile) — see the two-barrier handshake in _mp_worker.
    assert ("wrote", None) in outcomes, f"expected exactly one writer, got {outcomes}"
    assert ("refused", "AuditWriteLockError") in outcomes, f"expected a LIVE-flock refusal, got {outcomes}"
    chain = AuditChain(audit)
    assert chain.load() is True, "surviving on-disk chain must verify — no interleaved fork"
    assert len(chain) == 4, "only the single winning writer's records are on disk"


# --- positive control: DISABLE the lock and confirm the fork actually reproduces -----------------

def _mp_worker_nolock(path: str, b_start, b_constructed, q) -> None:
    """Child with the advisory lock DISABLED (``fcntl=None`` — the disclosed BEST-EFFORT degrade
    path, which is exactly the PRE-FIX code behaviour). ``b_constructed`` makes the fork
    DETERMINISTIC: both children construct (both pass the ``'error'`` reconcile while the file is
    still empty — there is no lock to refuse the 2nd) and only THEN does either append, so the two
    writers race from a shared empty base and BOTH start ``prev_hash=0``."""
    import keel.kernel.kernel as _k
    _k.fcntl = None  # simulate non-POSIX / no-flock: acquisition is a no-op (contract unenforced)
    b_start.wait(timeout=30)
    try:
        k = _k.Kernel(audit_path=path)
    except AuditPathError as e:
        # Defensive / should-not-fire: with the lock DISABLED and b_constructed placed AFTER
        # construction, both children pass the 'error' reconcile while the file is still empty (nothing
        # has appended yet), so neither is refused. If it ever DID fire, still ENTER b_constructed (so
        # the sibling isn't stranded and the main process still drains 2 queue items) before reporting —
        # the test then fails on its "both wrote" count assertion, cleanly, rather than hanging.
        try:
            b_constructed.wait(timeout=30)
        except Exception:
            pass
        q.put(("refused", type(e).__name__))
        return
    b_constructed.wait(timeout=30)  # BOTH past reconcile on an empty file before anyone appends
    for i in range(4):
        k.record(episode_id="ep", actor="C", action=f"w{i}")
    k.close()
    q.put(("wrote", None))


def test_disabled_flock_reproduces_the_fork_positive_control(tmp_path: Path):
    """POSITIVE CONTROL — proves the advisory flock is the LOAD-BEARING mechanism (not some incidental
    serialization) AND honestly pins the disclosed BEST-EFFORT degrade limit: with ``fcntl`` DISABLED
    in each child (== non-POSIX / no-flock / the pre-fix code), the same concurrent-construction
    scenario that ``test_concurrent_processes_one_writer_no_fork`` shows CLEAN instead deterministically
    FORKS — both writers append from a shared empty base (records > 4) and the on-disk chain no longer
    verifies (two ``prev_hash=0`` starts). The LOAD-BEARING difference vs the clean-race test is whether
    the lock is active — each test's barrier handshake differs only to make its OWN outcome
    deterministic (there, force the loser onto the live flock; here, force both past the reconcile while
    empty). So this grounds the pre-fix fork as an executable assertion rather than narrative — the
    probe observed records=8 (two writers x 4), and the test pins the robust invariant (records>4,
    verified=False; not exactly 8, to stay robust to append interleaving) — and pins that the
    multi-process arm STAYS OPEN wherever flock is unavailable (the fix is a mitigation, not an
    absolute close)."""
    audit = tmp_path / "shared.jsonl"
    ctx = mp.get_context("fork")
    b_start = ctx.Barrier(2)
    b_constructed = ctx.Barrier(2)
    q = ctx.Queue()
    procs = [ctx.Process(target=_mp_worker_nolock, args=(str(audit), b_start, b_constructed, q))
             for _ in range(2)]
    for p in procs:
        p.start()
    outcomes = [q.get(timeout=30) for _ in range(2)]
    for p in procs:
        p.join(timeout=30)
        assert not p.is_alive()

    # Both constructed on the empty file (no lock refused the 2nd) and both wrote -> interleaved fork.
    assert outcomes.count(("wrote", None)) == 2, f"both writers should proceed with the lock off, got {outcomes}"
    on_disk = audit.read_text().splitlines()
    assert len(on_disk) > 4, f"disabled-lock race must fork (>4 records on disk), got {len(on_disk)}"
    assert AuditChain(audit).load() is False, "the forked chain must NOT verify — this is the bug the lock fixes"
