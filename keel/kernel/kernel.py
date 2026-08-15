"""The Kernel facade — the single trusted mediator every agent action passes through.

This is the syscall boundary of the agent OS. The scheduler/commander/workers never
touch tokens, audit, or kill state directly; they call:

    kernel.authorize(ctx)          -> ExecutionToken | None   (policy + token mint)
    kernel.consume(token, scope)   -> bool                    (spend one unit of quota)
    kernel.record(...)             -> AuditRecord             (hash-chained log)
    kernel.aggregate_risk(signals) -> float
    kernel.trigger_kill(level, ..) -> KillEvent
    kernel.verify()                -> bool                    (audit integrity)

Wiring the scheduler through this object is what unifies the orchestration control
plane and the safety control plane into one — the central gap in the original repo.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

try:
    import fcntl  # POSIX advisory file locking (flock); absent on non-POSIX (e.g. Windows)
except ImportError:  # pragma: no cover - exercised only on a non-POSIX platform
    fcntl = None  # type: ignore[assignment]

from keel.kernel.audit import AuditChain
from keel.kernel.clock import Clock, SystemClock
from keel.kernel.killswitch import KillSwitch
from keel.kernel.merkle import MerkleLog
from keel.kernel.policy import GateChain, default_chain
from keel.kernel.tokens import TokenAuthority
from keel.kernel.types import (
    ExecutionContext,
    ExecutionToken,
    GateDecision,
    GateOutcome,
    GateRequest,
    KillLevel,
    RiskSignal,
    ScopeKind,
)


@dataclass
class KernelConfig:
    token_quota: int = 100
    token_ttl_sec: int = 300
    rate_limit_per_minute: int = 120
    max_risk_for_token: float = 0.95
    trusted_signal_weight: float = 1.5
    untrusted_signal_weight: float = 0.7

    def __post_init__(self) -> None:
        # round6: authorize()'s _is_non_finite guard only screens CALLER-supplied
        # risk_snapshot/quota/ttl_sec (see the comment there); this CONFIG object was the
        # disclosed-but-unswept gap. Caps allow 0 ("zero quota/rate -> deny everything",
        # same semantics as BudgetConfig/RateLimiter); TTL has no legal zero/negative
        # meaning (an instantly-expired token), so it must be strictly positive, matching
        # RateWindowGate.window_sec. max_risk_for_token only needs finiteness — a negative
        # value makes the ceiling STRICTER, not fail-open; only NaN/+inf defeat it.
        if not (math.isfinite(self.token_quota) and self.token_quota >= 0):
            raise ValueError("token_quota must be finite and >= 0")
        if not (math.isfinite(self.token_ttl_sec) and self.token_ttl_sec > 0):
            raise ValueError("token_ttl_sec must be finite and > 0")
        if not (math.isfinite(self.rate_limit_per_minute) and self.rate_limit_per_minute >= 0):
            raise ValueError("rate_limit_per_minute must be finite and >= 0")
        if not math.isfinite(self.max_risk_for_token):
            raise ValueError("max_risk_for_token must be finite")


# Actor codes used in the audit log (kept short & stable for grep/replay).
ACTOR_KERNEL = "C"   # control plane / kernel
ACTOR_KILL = "K"     # kill switch


def _is_non_finite(x: object) -> bool:
    """True if ``x`` is NON-FINITE under the mint/spend predicate: a NaN or ±inf via ``math.isfinite`` (through
    ``__float__``), OR a signaling-NaN that REFUSES ``__float__`` conversion (caught below — it IS a NaN, so True).
    NOT a strict "iff converts": the sNaN case returns True WITHOUT a successful conversion (see the boundaries).

    The mint/spend syscalls take caller-supplied numbers and must not trust the caller's numeric TYPE, only
    that a value is FINITE (a non-finite defeats the ordering checks it should trip — see the guard comment
    in ``authorize``). ``math.isfinite`` normalizes numeric types through ``__float__``, so this covers a
    plain ``float``, a float subclass (e.g. ``numpy.float64``), AND an exotic numeric (e.g. ``Decimal``) —
    closing the gap an ``isinstance(x, float)`` prefilter left, where ``Decimal("-Infinity")`` slipped the
    filter yet compared ``< ceiling`` and minted, and ``Decimal("NaN")`` raised on the ordering. Per-type
    ``__float__`` semantics differ at three boundaries (so this is NOT a byte-identical handling of every
    numeric type — but all three are fail-CLOSED-safe: the predicate never ADMITS a value it should reject):
      • a huge ``int`` raises ``OverflowError`` on the float conversion → treated as FINITE (an exact int,
        admitted; the ordinary ceiling/quota arithmetic handles it);
      • a FINITE exotic whose magnitude exceeds float range (e.g. ``Decimal("1e400")``) SATURATES to ±inf on
        ``__float__`` → treated as non-finite (rejected). Over-conservative, NOT a bypass; such a value
        violates the ``float``/``int`` type contract anyway;
      • a signaling-NaN ``Decimal`` raises ``ValueError`` (``__float__`` refuses it) → it IS a NaN, so treated
        as non-finite (rejected) rather than letting the ValueError escape as an uncaught TCB crash.
    A non-number (``None``, ``str``, ``complex``) raises ``TypeError`` → returns False, leaving the value to
    raise on the downstream arithmetic exactly as before (unchanged behaviour).
    """
    try:
        return not math.isfinite(x)  # type: ignore[arg-type]
    except OverflowError:
        return False   # huge int: an exact finite value, not the target -> admitted
    except ValueError:
        return True    # signaling-NaN Decimal: __float__ refuses it, but it IS non-finite -> rejected
    except TypeError:
        return False   # non-number (None/str/complex): not this guard's concern -> raises downstream


class AuditPathError(Exception):
    """Base for a construction-time refusal tied to the ``audit_path``: a stale REUSE
    (``AuditChainExistsError``) or a concurrent live WRITER (``AuditWriteLockError``). The CLI catches
    this base so both surface fail-closed to stderr with exit 2."""


class AuditChainExistsError(AuditPathError):
    """Raised when a Kernel is constructed against an ``audit_path`` that already holds NON-EMPTY
    content (typically a prior chain; any bytes count — see ``_reconcile_existing_audit``) and
    ``on_existing_audit='error'`` (the fail-closed default).

    WHY fail closed (keel_bugs.log ops #2, probe-confirmed): ``Kernel.__init__`` builds a FRESH
    ``AuditChain`` (tail_hash = 64 zeros) and never loads the on-disk tail, so a second run to the
    same file appends a record with ``prev_hash=0`` AFTER a line whose ``record_hash != 0`` — a
    SILENT on-disk FORK. The second run exits 0 (looks fine); the break only surfaces LATER at
    ``keel verify`` as ``verified=False``, INDISTINGUISHABLE from a real tamper attack. So a benign
    operational reuse forges the exact signal a security kernel reserves for tampering. Refusing at
    construction keeps the ``verified=False`` channel meaning *tampering*, not *operator typo*.

    Also raised in ``on_existing_audit='continue'`` mode when the existing chain does NOT verify —
    the kernel never appends onto an unverifiable (corrupt/truncated-mid/already-forked) base."""


class AuditWriteLockError(AuditPathError):
    """Raised at construction when another LIVE writer (a concurrent process, or another live
    in-process ``Kernel``) already holds the advisory write lock for this ``audit_path``.

    WHY fail closed (keel_bugs.log ops #2, MULTI-PROCESS arm — probe-confirmed 2026-07-16): two
    concurrent ``keel run --audit X`` each build a FRESH ``AuditChain`` (tail = 64 zeros), and since
    the exists-check → first-append window is not atomic across processes, BOTH can pass the
    ``'error'`` reconcile while the file is still empty and BOTH append ``prev_hash=0`` records — an
    interleaved on-disk FORK that later reads as ``verify()==False``, indistinguishable from a real
    tamper attack. An advisory ``flock`` on a per-path ``<audit>.lock`` sidecar (taken at
    construction, held for the kernel's life) converts that silent fork into this LEGIBLE fail-closed
    refusal: one writer per audit path FOR COOPERATING LOCAL-POSIX WRITERS. The guarantee is
    BEST-EFFORT — it degrades to the prior unenforced contract on non-POSIX / no-flock / NFS
    non-enforcement / an externally-removed sidecar (see ``Kernel._acquire_audit_write_lock``
    LIMITS); this error only fires where the advisory lock IS in force."""


class Kernel:
    def __init__(
        self,
        audit_path=None,
        secret: bytes | None = None,
        clock: Clock | None = None,
        config: KernelConfig | None = None,
        policy: GateChain | None = None,
        tracker=None,
        on_existing_audit: str = "error",
    ) -> None:
        # Holds the advisory cross-process audit write lock (a file object) for this kernel's life;
        # None when there is no audit_path, or where flock is unavailable. Set FIRST so close()/
        # __del__ stay safe even if construction raises below.
        self._audit_lock_file = None
        self._clock = clock or SystemClock()
        self._config = config or KernelConfig()
        self.audit = AuditChain(audit_path)
        # RFC 6962 Merkle transparency log over the audit records: each record's hash is a leaf,
        # giving O(log n) inclusion proofs + append-only consistency proofs over a signed tree head.
        self.merkle = MerkleLog()
        if audit_path is not None:
            # Serialize writers to this path ACROSS processes FIRST: acquire an advisory flock so two
            # cooperating local-POSIX `keel run --audit X` don't both pass the empty-file reconcile and
            # interleave-fork the chain (keel_bugs.log ops #2 multi-process arm; BEST-EFFORT — see
            # _acquire_audit_write_lock LIMITS for the regimes it leaves open). A second live writer is refused
            # fail-closed (AuditWriteLockError); released promptly by close()/`with` (or on process
            # exit — the kill-enforcer cycle defers GC; see _acquire_audit_write_lock for the scope).
            self._acquire_audit_write_lock(Path(audit_path))
        # Any construction failure AFTER the lock is acquired must RELEASE it, else the half-built
        # kernel leaks the lock fd and false-refuses a later in-process construction on this path
        # (AuditWriteLockError with no live writer). The guard wraps the WHOLE remaining construction
        # (not just reconcile) so lock-safety is STRUCTURAL — not an accident of whether a statement
        # raises BEFORE or AFTER the reference cycle forms (register_enforcer below — or
        # default_chain(self, ...) when a tracker is given — makes the kernel part of a cycle that
        # defers refcount __del__, so a post-cycle leak would persist until cyclic GC). build_default
        # applies the same release-on-error guard to its downstream wiring.
        try:
            # Fail closed on a REUSED non-empty audit file rather than silently forking the on-disk
            # chain (keel_bugs.log ops #2). Runs BEFORE any other wiring so a refusal aborts
            # construction cleanly (nothing half-built is observable). Only touches self.audit/merkle.
            if audit_path is not None:
                self._reconcile_existing_audit(Path(audit_path), on_existing_audit)
            self.kill = KillSwitch()
            self.tokens = TokenAuthority(
                secret=secret,
                clock=self._clock,
                quota=self._config.token_quota,
                ttl_sec=self._config.token_ttl_sec,
                rate_per_minute=self._config.rate_limit_per_minute,
                # Bind this kernel's kill state into its authority so the EXPORTED spend paths
                # (direct TokenAuthority.consume / check_caveats macaroon path) fail CLOSED under
                # FREEZE/QUOTA_ZERO by default, not only kernel.consume/Capability.spend (audit C2,
                # REDTEAM #9). self.kill exists (line above); the bound method is only CALLED at spend
                # time. Kernel.consume still passes kill_check=self._kill_active EXPLICITLY (unchanged).
                kill_check=self._kill_active,
            )
            # When no explicit policy is given, build the default chain.  If a TaintTracker is
            # supplied, default_chain() prepends a ConfidentialReadObserver (observe-only: always
            # returns None) that records cross-step read-then-egress events to the audit log.
            self.policy = policy or default_chain(self if tracker is not None else None, tracker)
            # When the kill switch zeroes quota, tokens must stop validating too.
            self.kill.register_enforcer(self._on_kill)
            # ...and an operator reset() must restore them, else the system looks live but does no work.
            self.kill.register_reset(self.tokens.restore)
            self._risk_state = 0.0
            # The hash chain is inherently sequential (each record commits the prior tail),
            # so concurrent workers' audit writes must be serialized.
            self._audit_lock = threading.Lock()
            # M3: aggregate_risk() is called from ThreadPoolExecutor workers; the
            # compute-and-assign of _risk_state is a non-atomic read-modify-write.
            # A dedicated lock keeps the critical section tight and avoids any
            # interaction with _audit_lock (no nesting, no deadlock risk).
            self._risk_lock = threading.Lock()
        except BaseException:
            # Release the advisory audit write lock (a no-op when there was no audit_path) so a retry
            # on the same path is not falsely refused by a leaked lock. Covers BOTH a reconcile
            # refusal and any later-wiring failure — one guard, whole construction.
            self._release_audit_write_lock()
            raise

    def _reconcile_existing_audit(self, path: Path, mode: str) -> None:
        """Decide what to do when ``audit_path`` already exists, so a reused path never SILENTLY
        forks the on-disk chain (keel_bugs.log ops #2).

        ``mode`` (``on_existing_audit``):
          * ``'error'`` (default, fail-closed): refuse a pre-existing NON-EMPTY file
            (``AuditChainExistsError``); the refused kernel writes NOTHING. WHEN those bytes are a
            prior chain (the hazard this guards), the untouched file stays byte-for-byte intact and
            still verifies (keyless self-check), so the benign reuse no longer forges a
            ``verified=False`` tamper signal. (Whitespace-only content also refuses here — fail-
            closed on any bytes — but never forged that signal to begin with.)
          * ``'continue'``: LOAD + verify the existing chain, then genuinely EXTEND it (new records
            chain onto the loaded tail). Fail closed if it does not verify (never append onto a
            corrupt/truncated/forked base). The loaded records are re-mirrored into the in-process
            Merkle log so ``tree_head()`` / inclusion proofs match disk. NOTE (honest scope):
            ``continue`` chains a NEW run's episodes onto the same file — that is intentional
            append-only *resume*, NOT a single-run provenance claim (episodes carry ``episode_id``).

        There is deliberately NO ``'overwrite'`` mode: a security kernel does not ship a native
        verb to obliterate its own audit history; if you truly want a fresh chain at an occupied
        path, use a fresh path or remove the file yourself (destruction stays outside the kernel).

        FRESH (proceed) means ONLY a missing or size-0 file. A file holding ANY bytes — even a
        whitespace-only ``"\n"`` (which ``AuditChain.load()`` would skip to a 0-record chain) — is
        treated as PRE-EXISTING: this gate is a cheap ``st_size > 0`` check, NOT a parse, so it does
        not treat whitespace as empty. In ``'error'`` that content is refused (fail-closed: something
        is at the path); in ``'continue'`` it is load()ed (blank lines skip to an empty, vacuously-
        verifying chain that then extends cleanly). The empty-chain false-green is separately guarded
        at the verify layer (``--allow-empty``).

        CROSS-PROCESS SERIALIZATION (keel_bugs.log ops #2 multi-process arm, BEST-EFFORT mitigation
        2026-07-16 — narrowed for cooperating local-POSIX writers, not absolutely closed):
        this exists-check → first-append is not atomic across PROCESSES on its own, so ``Kernel``
        ALSO takes an advisory ``flock`` on a per-path ``<audit>.lock`` sidecar BEFORE this reconcile
        (see ``_acquire_audit_write_lock``) — a second LIVE writer is refused fail-closed
        (``AuditWriteLockError``) instead of interleave-forking. That lock is ADVISORY (serializes
        cooperating keel writers, not a foreign process) and POSIX-only (needs ``fcntl``); where it is
        unavailable (non-POSIX / a filesystem without flock / NFS non-enforcement / an externally
        removed sidecar — see ``_acquire_audit_write_lock`` LIMITS) one-writer-per-path degrades to an
        UNENFORCED contract, as before, and the arm stays open in that regime. This
        ``'error'``/``'continue'`` gate independently guards the SEQUENTIAL reuse of a file a PRIOR
        (already-exited) run left behind."""
        if mode not in ("error", "continue"):
            raise ValueError(
                f"on_existing_audit must be 'error' or 'continue', got {mode!r} "
                "(there is deliberately no 'overwrite' — destroying an audit log is kept outside "
                "the kernel; use a fresh path or remove the file yourself)")
        # Only a pre-existing REGULAR file with bytes (st_size > 0) is ambiguous — a cheap size
        # check, NOT a parse, so a whitespace-only file counts as content (see docstring). Missing /
        # size-0 / non-regular (FIFO, dir, ...) falls through to the prior behaviour untouched.
        if not (path.is_file() and path.stat().st_size > 0):
            return
        if mode == "error":
            raise AuditChainExistsError(
                f"audit file {path} already exists and is non-empty; refusing to reuse it "
                "(fail-closed on any content at the path). A reused path that holds a PRIOR CHAIN "
                "would silently fork it — a fresh-chain run appends prev_hash=0 after a non-zero "
                "tail, so a benign reuse later reads as verified=False, indistinguishable from "
                "tampering. Use a fresh --audit path, or pass on_existing_audit='continue' (CLI: "
                "--audit-mode continue) to load, verify, and genuinely extend the existing chain.")
        # mode == 'continue': load + verify, then extend. load() clears the fresh in-memory chain,
        # reads every on-disk record, and returns False on a corrupt/unverifiable file.
        if not self.audit.load():
            raise AuditChainExistsError(
                f"audit file {path} does not verify (corrupt, truncated mid-record, or already "
                "forked); refusing to append onto an unverifiable chain. Investigate/repair it or "
                "use a fresh --audit path.")
        # Re-mirror the loaded records into the in-process Merkle log IN ORDER, so tree_head() and
        # inclusion proofs cover the full on-disk chain (else the transparency log would span only
        # this run's new records while `keel anchor` rebuilds from the whole file → silent mismatch).
        for rec in self.audit.records():
            self.merkle.append(bytes.fromhex(rec.record_hash))

    # --- cross-process audit write lock (keel_bugs.log ops #2 multi-process arm) --------------
    @staticmethod
    def _audit_lock_path(path: Path) -> Path:
        """The per-audit-path sidecar the advisory write lock is taken on. A SIDECAR (never the audit
        file itself) so the audit file's own missing/size/verify semantics — which the reconcile
        ``st_size`` gate and the verify/observe empty-chain guards all depend on — stay untouched."""
        return path.with_name(path.name + ".lock")

    def _acquire_audit_write_lock(self, path: Path) -> None:
        """Take a NON-BLOCKING exclusive advisory (``flock``) lock on the audit path's sidecar.

        Narrows the reproduced multi-process fork window (keel_bugs.log ops #2) for cooperating
        writers on a LOCAL POSIX filesystem that use the SAME ``--audit`` path: a second LIVE such
        writer is refused fail-closed (``AuditWriteLockError``) instead of silently interleave-forking
        the hash chain. This is BEST-EFFORT, NOT an absolute close — the LIMITS below each leave a
        residual regime where the arm stays open and one-writer-per-path degrades to the prior
        UNENFORCED contract; the fix converts the COMMON local-cooperating-writer footgun into a
        legible refusal, it does not make concurrent forking impossible. Held for this kernel's life
        (released promptly by ``close()`` / ``with``; also by cyclic GC — NOT prompt refcount GC,
        because the kill-enforcer wiring makes the kernel part of a reference cycle — and ALWAYS on
        process death, since ``flock`` is auto-released, so there is no stale-lock hazard from a
        crashed/killed writer).

        SCOPE / DISCLOSED LIMITS (not overclaimed — each is a regime where the arm remains OPEN):
          * ADVISORY (cooperative): serializes concurrent *keel* writers that construct a ``Kernel``
            on this path (they all route through this chokepoint), NOT a foreign process that ignores
            the lock — and NOT a writer that appends to the same file via a bare ``AuditChain`` (or any
            non-``Kernel`` path), which never takes the sidecar lock and can still fork.
          * PER PATH-ALIAS: the sidecar path is derived from the audit path string, so ``flock``
            (which keys on the sidecar's INODE) unifies two callers only when their paths resolve to
            the SAME sidecar file. Two DISTINCT audit paths — a symlink or hardlink of the audit file
            under another name → a DIFFERENT ``.lock`` sidecar — are NOT unified, so concurrent writers
            via different aliases can still fork.
          * NETWORK FILESYSTEMS: on NFS/SMB/some FUSE backends ``flock`` may SILENTLY not enforce
            cross-HOST exclusion (return success on every host) — two writers on different hosts both
            proceed and fork while each believes it holds the lock; it may also spuriously CONTENTION-
            refuse a lone writer. This lock is only reliable on a local filesystem with working flock.
          * EXTERNAL SIDECAR REMOVAL: the lock lives on the sidecar's inode, so deleting the
            ``<audit>.lock`` file WHILE a run holds it (a stray ``rm *.lock``) lets a new writer create
            a FRESH inode, lock IT, and fork. We deliberately never unlink the sidecar (unlinking a
            held lockfile is itself the classic recreate race); do not delete live ``.lock`` files.
          * BEST-EFFORT acquisition: if ``fcntl`` is absent (non-POSIX), the filesystem does not
            support ``flock`` (``OSError`` from ``flock``), OR the sidecar cannot be created (e.g. a
            read-only parent directory holding a pre-existing writable audit file), locking is SKIPPED
            and one-writer-per-path degrades to an UNENFORCED contract — the run is NOT failed over
            the lock.

        SIDE EFFECT: acquisition eagerly ``mkdir``s the audit parent and creates the ``<audit>.lock``
        sidecar at CONSTRUCTION (before any ``record()``), so even a Kernel that never appends — or a
        run later refused by the ``'error'`` reconcile — leaves the parent dir + a 0-byte sidecar on
        disk (the audit FILE itself is still untouched until the first append)."""
        if fcntl is None:
            return  # non-POSIX: cross-process flock unavailable; contract unenforced (disclosed)
        lock_path = self._audit_lock_path(path)
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            f = open(lock_path, "a", encoding="utf-8")  # create-if-missing; append never truncates
        except OSError:
            return  # can't create the sidecar (read-only dir, ...) — degrade, don't fail the run (disclosed)
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()  # another LIVE writer holds it — fail closed, legibly (not a silent fork)
            raise AuditWriteLockError(
                f"another writer (a concurrent process, or a live in-process Kernel) already holds "
                f"the audit write lock at {path} (advisory lock on {lock_path} is held); refusing to "
                "write concurrently — one writer per audit path. Two keel runs appending to the same "
                "--audit interleave-fork the hash chain (each starts prev_hash=0 → verify()==False, "
                "indistinguishable from tampering). This lock is advisory + best-effort (cooperating "
                "local-POSIX Kernel writers only). Use a distinct --audit path per concurrent run, "
                "or serialize the runs (close the prior Kernel first).")
        except OSError:
            f.close()  # flock unsupported on this fd/filesystem (ENOLCK/EINVAL/...) — degrade, don't fail
            return
        # Store the file OBJECT (not a bare fd): if close()/`with` is missed, its finalizer still drops
        # the lock — but NOT promptly, since the kill-enforcer cycle makes the Kernel (and thus this
        # file) collectable only by cyclic GC, not refcount GC; process exit always releases it.
        self._audit_lock_file = f

    def _release_audit_write_lock(self) -> None:
        """Release + close the advisory write lock fd (idempotent; safe to call from ``__del__``)."""
        f = getattr(self, "_audit_lock_file", None)
        if f is None:
            return
        self._audit_lock_file = None
        try:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except (OSError, ValueError):
            pass
        try:
            f.close()  # closing the fd also releases any remaining flock
        except OSError:
            pass

    def close(self) -> None:
        """Release the advisory audit write lock (idempotent; a no-op for a Kernel built with no
        ``audit_path``). Call this — or use the Kernel as a context manager — when a run FINISHES so a
        later IN-PROCESS run can reuse the path; a separate process always releases on exit regardless."""
        self._release_audit_write_lock()

    def __enter__(self) -> "Kernel":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def __del__(self):  # safety net: release the lock even if close()/`with` was never used
        try:
            self._release_audit_write_lock()
        except Exception:
            pass

    # --- audit ---------------------------------------------------------------
    def record(self, episode_id: str, actor: str, action: str, payload: dict | None = None):
        with self._audit_lock:
            rec = self.audit.append(episode_id, actor, action, payload, timestamp=self._clock.now())
            self.merkle.append(bytes.fromhex(rec.record_hash))   # mirror into the transparency log
            return rec

    def verify(self) -> bool:
        """Keyless self-consistency check over the audit chain (delegates to ``AuditChain.verify``).

        Tamper-EVIDENT, not tamper-PROOF. Catches a non-re-chained edit/insert/mid-chain-delete/
        reorder (via ``AuditChain.verify``), AND an audit↔merkle length fork (``record()`` is
        non-transactional: an audit-only truncation/deletion/insertion that leaves
        ``len(audit) != len(merkle)`` fails closed here). A re-chained wholesale rewrite that
        keeps both sides equal-length, a matched-length truncation of both sides, and a
        matched-length full wipe all still pass — those need the attested path.
        Security-critical verification MUST use the attested, key-bound path
        (``keel.kernel.signing.external_verify`` with a checkpoint committing to head AND length,
        and/or an ``anchor`` append-only-extension proof) — see ``AuditChain``'s module docstring and
        docs/TAMPER_EVIDENCE.md."""
        # Fail closed on audit<->merkle length fork (record() is non-transactional:
        # audit.append can succeed then merkle.append raise -> half-success divergence).
        if len(self.audit) != len(self.merkle):
            return False
        return self.audit.verify()

    def tree_head(self):
        """Current Merkle (size, root) — sign this to make the whole log externally verifiable."""
        return self.merkle.tree_head()

    def prove_inclusion(self, index: int):
        """RFC 6962 inclusion proof that record `index` is in the log: (leaf, proof, size)."""
        return self.merkle.prove_inclusion(index)

    @property
    def audit_tail(self) -> str:
        return self.audit.tail_hash

    # --- policy decision -----------------------------------------------------
    def check(self, req: GateRequest) -> GateDecision:
        decision = self.policy.evaluate(
            req, killed=self.kill.is_frozen, quota_zeroed=self.kill.quota_zeroed
        )
        if decision.outcome is not GateOutcome.ALLOW:
            self.record(req.episode_id, ACTOR_KERNEL, "gate_denied",
                        {"resource": req.resource, "outcome": decision.outcome.value,
                         "reason": decision.reason, "gate": decision.gate})
        return decision

    # --- token issuance (policy-gated) ---------------------------------------
    def authorize(self, ctx: ExecutionContext, *, quota: int | None = None,
                  ttl_sec: int | None = None, gate_policy: bool = True) -> ExecutionToken | None:
        """The main entry: enforce kill/rate/risk, then mint a capability token.

        Returns None (and audits the reason) when the request must be refused. A
        worker that gets None must not proceed.

        ``gate_policy=False`` skips the ConstraintGate check on ``ctx.scope`` — for a caller (the
        integration gate) that has ALREADY gated the actual RESOURCES separately and whose ``scope`` is a
        tool-capability NAME, not a resource (so subjecting it to the resource allow/denylist would wrongly
        deny every call). Kill/rate/risk are still enforced."""
        token, _ = self._authorize_with_reason(ctx, quota=quota, ttl_sec=ttl_sec, gate_policy=gate_policy)
        return token

    def _authorize_with_reason(self, ctx: ExecutionContext, *, quota: int | None = None,
                               ttl_sec: int | None = None,
                               gate_policy: bool = True) -> tuple[ExecutionToken | None, str | None]:
        # Exists so user-facing surfaces can state the TRUE denial cause instead of guessing.
        # Private because _ScopedKernel's five-method allowlist deliberately does not proxy it;
        # callers must go through the module-level authorize_reporting_reason() helper, which
        # degrades to the public authorize() for any kernel that does not expose this method.
        # kill state is checked FIRST: a killed/blocked path must not burn a rate-limit slot
        # (else a flood of blocked tasks exhausts the limit and DoSes subsequent benign work).
        if self.kill.is_frozen or self.kill.quota_zeroed:
            self.record(ctx.episode_id, ACTOR_KERNEL, "token_denied", {"reason": "kill_active"})
            return None, "kill_active"
        if not self.tokens.rate_ok():
            self.record(ctx.episode_id, ACTOR_KERNEL, "token_denied", {"reason": "rate_limit"})
            return None, "rate_limit"
        # NON-FINITE NUMERIC INPUT GUARD (deep-pass #20, sim-user + adversary VERIFY triangle). The mint
        # syscall takes three caller-supplied numbers — risk_snapshot (float) and quota/ttl_sec (typed int,
        # but Python enforces neither type NOR finiteness at runtime). A non-finite value defeats the
        # ordering check it should trip: NaN defeats EVERY `<`/`>`/`>=` (all compare False); each signed
        # infinity defeats only the specific checks its sign slips past. So, absent a guard, a NaN OR -inf
        # risk_snapshot slips the `> max_risk_for_token` ceiling below and mints (risk_snapshot is a caller
        # field, NOT clamped to [0,1] like aggregate_risk); a NaN OR +inf quota poisons TokenAuthority's
        # `remaining < amount` deduct shadow -> unbounded spend; a NaN OR +inf ttl_sec poisons the
        # `now - issued >= ttl` expiry -> a never-expiring token. (The OTHER-signed infinity is already
        # caught in each case, e.g. +inf risk trips the ceiling, -inf ttl expires immediately.) Rather than
        # track which IEEE value slips which comparison, reject ANY non-finite input UNIFORMLY at the
        # boundary — strictly safe and simpler — fail-closed + audited with its own diagnosable reason,
        # BEFORE issue(). The policy RiskGate and aggregate_risk already fail-close on non-finite FLOATS (via
        # bare `math.isfinite`, no exotic path); `_is_non_finite` is the superset (it also covers non-finite
        # Decimals/sNaN). The mint syscall was the missing surface (the spend-side `amount` guard below
        # completes the mint/spend pair). (Finite-but-
        # invalid values — negative risk/quota — and a non-finite max_risk_for_token CONFIG are SEPARATE
        # classes, not swept here.) Detection is `_is_non_finite` (see its docstring for the per-type
        # boundary cases): it catches non-finite floats, float subclasses (numpy.float64), and non-finite
        # Decimals, and treats a huge int as finite — it does not trust the caller's numeric TYPE, only
        # finiteness (an earlier `isinstance(x, float)` prefilter left a hole: `Decimal("-Infinity")`
        # slipped it and MINTED).
        if _is_non_finite(ctx.risk_snapshot):
            self.record(ctx.episode_id, ACTOR_KERNEL, "token_denied", {"reason": "risk_non_finite"})
            return None, "risk_non_finite"
        if ctx.risk_snapshot > self._config.max_risk_for_token:
            self.record(ctx.episode_id, ACTOR_KERNEL, "token_denied", {"reason": "risk_too_high"})
            return None, "risk_too_high"
        if _is_non_finite(quota):
            self.record(ctx.episode_id, ACTOR_KERNEL, "token_denied", {"reason": "quota_non_finite"})
            return None, "quota_non_finite"
        if _is_non_finite(ttl_sec):
            self.record(ctx.episode_id, ACTOR_KERNEL, "token_denied", {"reason": "ttl_non_finite"})
            return None, "ttl_non_finite"
        # POLICY GATE (TCB red-team #8): the requested scope MUST pass the installed policy's
        # ConstraintGate (allowlist/denylist) before a token is minted — otherwise a least-privilege
        # policy is dead in the dispatch path (authorize was "policy-gated" in name only, and a task could
        # acquire a token for a scope the policy denies). has_token=True because we are about to grant it.
        # Mint requires ALLOW (GateDecision.allowed). ESCALATE is not a grant — the same rule
        # check() and InterruptHandler already enforce — and is audited as policy_escalate so the
        # trail is not collapsed into a hard DENY.
        # risk is passed as 0.0 here ON PURPOSE: token-issuance risk is already enforced by the
        # max_risk_for_token check above (with its own inclusive boundary), so we must NOT re-apply the
        # policy RiskGate's different threshold here — this gate exists to enforce the CONSTRAINT
        # (allowlist/denylist scope), not to second-guess the risk ceiling.
        gate = self.policy.evaluate(
            GateRequest(episode_id=ctx.episode_id, agent_id=ctx.agent_id, resource=ctx.scope,
                        action=ctx.action or "execute", risk=0.0,
                        has_token=True, requires_token=True, scope=ctx.scope),
            killed=self.kill.is_frozen, quota_zeroed=self.kill.quota_zeroed,
        ) if gate_policy else None
        if gate is not None and not gate.allowed:
            policy_reason = (
                "policy_escalate" if gate.outcome is GateOutcome.ESCALATE else "policy"
            )
            self.record(ctx.episode_id, ACTOR_KERNEL, "token_denied",
                        {"reason": policy_reason, "resource": ctx.scope, "gate": gate.gate,
                         "outcome": gate.outcome.value})
            return None, (f"{policy_reason}:{gate.gate}" if gate.gate else policy_reason)
        # The token's scope MEANS a resource pattern when policy-gated, or a tool-capability NAME when the
        # caller gated the resources separately (gate_policy=False). Bind that meaning into the token's HMAC
        # (decay audit) so it can only be spent at a matching-kind site, never confused across the two.
        scope_kind = ScopeKind.RESOURCE if gate_policy else ScopeKind.CAPABILITY
        token = self.tokens.issue(ctx, quota=quota, ttl_sec=ttl_sec, scope_kind=scope_kind,
                                  kill_check=self._kill_active)
        if token is None:
            self.record(ctx.episode_id, ACTOR_KERNEL, "token_denied", {"reason": "kill_active"})
            return None, "kill_active"
        self.record(ctx.episode_id, ACTOR_KERNEL, "token_issued",
                    {"token_id": token.token_id, "scope": ctx.scope, "quota": token.quota,
                     "scope_kind": scope_kind.value})
        return token, None

    def _attribution_episode(self, token: ExecutionToken | str, token_id: str) -> str:
        """The episode an audit record on the token path is attributed to.

        THE ONE CHOKEPOINT for this decision, so the two call sites that need it (this class's spend
        syscall and ``_ScopedKernel.consume``'s foreign-token refusal) cannot drift apart. Prefer the
        AUTHORITY'S COMMITTED episode over the caller-supplied token object, because the object is
        mutable, is trivially replaced by a ``dataclasses.replace`` copy carrying a real token_id and
        signature, and is therefore a forgeable provenance for a record the hash chain will then
        certify as recorded. Measured: such a copy produced a SUCCESSFUL spend (quota really deducted)
        recorded under an attacker-chosen episode, and a self-mutated token filed its own
        ``signature_invalid`` TCB alarm in the attacker's episode instead of the victim's.

        THE AUTHORITY'S ANSWER IS FINAL WHENEVER IT HAS A WELL-TYPED ONE, INCLUDING WHEN THAT ANSWER
        IS "NO COMMITMENT" — with the ONE exception the code below actually enforces and an earlier
        wording of this line denied: a committed value that is not an EXACT ``str`` (a ``str``
        subclass included) is discarded to ``""`` rather than recorded, so the type gate can override
        the authority. That is deliberate and fail-closed — a non-exact-``str`` is what reaches
        ``record()`` and the hash chain — but it is an integrity LOSS mode, not a no-op, and saying
        "final, full stop" would have hidden it. ``attribution_episode`` returns ``None`` for a
        token_id it never issued and
        ``""`` for one genuinely minted with an empty episode; both resolve to ``""`` here and MUST
        NOT fall through to the caller's object. An earlier draft fell back on any falsy value, which
        reopened the whole defect twice over — a token minted with ``episode_id=""``, and a
        never-issued phantom token_id whose denial record could then be aimed at any episode the
        attacker named (and for a phantom there is no ``token_issued`` record to join against, so
        that mis-attribution is not even recoverable from the chain).

        FALLBACK, and its deliberate limit. Only when the authority exposes no CALLABLE accessor of
        that name (a duck-typed or proxy authority, not a ``TokenAuthority`` or subclass; a present
        but non-callable attribute of that name lands here too — the code tests ``callable``, not
        presence) does this read the caller's object. That is the pre-existing behaviour MINUS
        non-``str`` values, which the gate below now drops to ``""``; "exactly the pre-existing
        behaviour" was the earlier wording and was false in that one respect, and it also means this
        change silently drops an honest non-``str`` attribution on that path. A documented scope
        limit, not a closure: a foreign authority remains as forgeable as it was. Substituting ``""``
        for that whole population was considered and rejected — it would delete honest attribution
        for every legitimate custom authority to harden a case that needs BOTH a custom authority AND
        a hostile caller.

        NEVER RAISES. An exception here is strictly worse than the defect: a prior iteration measured
        that a throw on this path means NO audit record is written at all, so the tamper becomes
        invisible. A hostile ``__getattr__``, a raising accessor, and a non-``str`` return therefore
        all degrade to ``""`` (unattributed) rather than propagating — and the ``type(...) is str``
        gate on the fallback also keeps a hostile non-``str`` ``episode_id`` out of ``record()``,
        which is where two cells of ``research_kb/probes/d227_*`` were disclosed as still raising.
        Those two cells are now ZERO: re-running that probe UNCHANGED reports 28 refused / 2 RAISED at
        the pre-fix revision and 30 refused / 0 RAISED at this one, because on a real
        ``TokenAuthority`` a hostile ``episode_id`` object no longer reaches ``record()`` at all.
        Kept to what the cited artifact computes: d227 tallies refuse-vs-raise out of ``consume()``
        and does NOT itself attribute a raise to the audit layer's json dump — that mechanism comes
        from the iteration that disclosed the residual, not from this probe's output. That retires a
        residual a previous iteration disclosed as unfixed; it is a SIDE EFFECT of moving the
        attribution source, not of a fix aimed at the audit layer.

        DO NOT CONFLATE THE TWO CLOSURES IN THIS DOCSTRING — an earlier wording did, and gave the
        crash closure the forgery closure's population limit. The CRASH closure (no hostile object
        reaches ``record()``) covers EVERY authority, because BOTH branches below gate on
        ``type(...) is str``; measured against an authority exposing no accessor at all, a token whose
        ``episode_id`` is an object with a raising ``__str__`` yields ``ep=''`` and no exception. The
        ATTRIBUTION-FORGERY closure is the narrow one: only where a callable accessor exists. The
        fallback still records whatever ``str`` the caller's object yields, honest or forged.
        """
        try:
            resolver = getattr(self.tokens, "attribution_episode", None)
            if callable(resolver):
                committed = resolver(token_id)
                return committed if type(committed) is str else ""
        except Exception:
            return ""
        try:
            ep = token.episode_id if isinstance(token, ExecutionToken) else ""
        except Exception:
            return ""
        return ep if type(ep) is str else ""

    def consume(self, token: ExecutionToken | str, scope: str, amount: int = 1,
                action: str = "", args_digest: str = "", episode_id: str | None = None,
                agent_id: str | None = None,
                expected_kind: ScopeKind = ScopeKind.RESOURCE) -> bool:
        return self._consume_with_reason(token, scope, amount, action, args_digest, episode_id,
                                         agent_id, expected_kind)[0]

    def _consume_with_reason(self, token: ExecutionToken | str, scope: str, amount: int = 1,
                             action: str = "", args_digest: str = "", episode_id: str | None = None,
                             agent_id: str | None = None,
                             expected_kind: ScopeKind = ScopeKind.RESOURCE) -> tuple[bool, str | None]:
        token_id = token.token_id if isinstance(token, ExecutionToken) else token
        # Audit attribution comes from the AUTHORITY'S commitment whenever the authority can give one
        # — see `_attribution_episode`, which also documents the one population where it still reads
        # the caller's object (an authority exposing no such accessor at all). Not "never from the
        # caller": that absolute would contradict the helper's own documented fallback. All four
        # `record()` sites below are keyed on this one value, so this single line is the whole blast
        # radius for this path.
        ep = self._attribution_episode(token, token_id)
        # KILL CHECK (audit/kill red-team #9): FREEZE/ROLLBACK set is_frozen but do NOT revoke
        # already-issued tokens (only QUOTA_ZERO+ calls revoke_all). consume() is the SPEND path — it must
        # refuse under ANY active kill, or an agent holding an outstanding token keeps performing
        # privileged actions after the emergency stop. authorize() already blocks new tokens; this blocks
        # spending existing ones.
        if self._kill_active():
            self.record(ep, ACTOR_KERNEL, "token_quota_denied",
                        {"token_id": token_id, "scope": scope, "amount": amount, "ok": False,
                         "reason": "kill_active"})
            return False, "kill_active"
        # NON-FINITE AMOUNT GUARD (deep-pass #20, the spend half of the mint-side guard in authorize).
        # `amount` is typed int but unenforced: a NaN amount defeats `amount <= 0 or remaining < amount` in
        # TokenAuthority.consume (both compare False — the sibling of the negative-amount guard already
        # there), so the deduct `remaining - amount` poisons the quota shadow to NaN and the token spends
        # without bound. (±inf amount is already caught by that predicate — `-inf <= 0` is True, and
        # `remaining < +inf` is True because `remaining` is FINITE on the kernel path: the mint-side quota
        # guard in authorize rejects a non-finite quota, so `remaining` is never +inf here — a caller who
        # bypassed the kernel to mint via TokenAuthority.issue(+inf) directly is the only way it could be, and
        # this guard rejects such a +inf amount uniformly anyway, for one diagnosable reason.) Refuse
        # before the deduct (fail-closed + audited). Detection is `_is_non_finite` (same predicate as
        # authorize): it covers float, float subclasses, and exotic numerics (Decimal) and treats a huge int
        # as finite — no numeric-TYPE trust. The rejected amount is audited as `repr()` because an exotic
        # numeric (e.g. Decimal) is not JSON-serializable (a non-finite float serializes as `NaN`, but the
        # audit chain must never fail to record a rejection) — the forensic value is the string form.
        if _is_non_finite(amount):
            self.record(ep, ACTOR_KERNEL, "token_quota_denied",
                        {"token_id": token_id, "scope": scope, "amount": repr(amount), "ok": False,
                         "reason": "amount_non_finite"})
            return False, "amount_non_finite"
        # INTEGER-AMOUNT CONTRACT (bugs.log #8 — the FINITE sibling the non-finite guard above admits).
        # `amount` is a quota COUNT typed `int`, but Python enforces neither type nor integrality; a FINITE
        # non-integer is finite (so `_is_non_finite` above returns False and admits it), then two failure
        # modes follow. (a) A FRACTIONAL amount is a COUNT-CEILING BYPASS: `amount=Decimal("0.5")`/`0.5`
        # passes `amount <= 0 or remaining < amount` in TokenAuthority.consume and deducts 0.5, so a quota=2
        # token completes FOUR spends (probe-grounded); `amount=0.01` -> 100x — a real fail-open vs operator
        # intent. (b) a NON-INT NUMERIC amount (fractional OR integer-VALUED like `2.0`/`Decimal("2")`)
        # DRIFTS the authoritative `dict[str, int]` `_remaining` shadow off int (`remaining - 2.0` is a
        # float), injecting non-integer imprecision into a security-critical counter. (A `bool` amount does
        # NEITHER — `True` deducts exactly 1 and `False` dies on `amount <= 0`, so it neither fractionally
        # deducts nor drifts the shadow off int — but is STILL refused below because a boolean is not a quota
        # COUNT.) Enforce an EXACT Python int (`type(amount) is int`) —
        # no numeric-TYPE trust, so bool (True is not a count), float, Decimal/Fraction, numpy ints and int
        # SUBCLASSES are all refused fail-closed + audited BEFORE the deduct, with `repr()` (an exotic numeric
        # may not be JSON-serializable). A huge Python int is a valid finite integer and is NOT swept here —
        # it is correctly refused downstream by `remaining < amount` (grounded). Runs AFTER the non-finite
        # guard on purpose, to keep the specific `amount_non_finite` reason for the NaN/inf/exotic-non-finite
        # class (that guard would otherwise be subsumed). SCOPE: this kernel-layer guard gives the diagnosable
        # audit reason for the SPEND syscall, but the SAME contract is ALSO enforced at the one chokepoint
        # every spend funnels through — TokenAuthority.consume, the deduct authority — so the exported
        # check_caveats() macaroon/A2A path (grounded: it calls tokens.consume directly, and pre-fix let a
        # fractional amount bypass here too) and any direct TokenAuthority caller are covered as well
        # ([[fix-at-chokepoint-not-surface]]); the chokepoint guard returns False without an audit record
        # (that layer has no chain) — the KERNEL caller (this method) records the `amount_not_integer`
        # denial, but the check_caveats()/direct-TokenAuthority callers get an UNAUDITED False (no chain at
        # that layer; the security refusal still holds, only the audit trail is kernel-only). The mint-side `quota:int` non-integer
        # (authorize(quota=2.5) mints a float `_remaining` shadow) is a PARALLEL, UNFIXED sibling — it DOES
        # violate the same `dict[str, int]` shadow contract (not merely cosmetic), but with the amount
        # contract now enforced at the deduct chokepoint it floors to floor(quota) integer spends and does not
        # amplify the count on its own — disclosed here, not swept, its own future step.
        if type(amount) is not int:
            self.record(ep, ACTOR_KERNEL, "token_quota_denied",
                        {"token_id": token_id, "scope": scope, "amount": repr(amount), "ok": False,
                         "reason": "amount_not_integer"})
            return False, "amount_not_integer"
        # KILL<->SPEND TOCTOU (audit C2): the pre-check above is an early-out, but KillSwitch.trigger could
        # set the flags AFTER it and BEFORE the quota deduct (the deduct takes a different lock). We pass
        # `_kill_active` INTO TokenAuthority.consume so it is re-evaluated UNDER the token lock, in the same
        # critical section as the deduct — a FREEZE racing this spend is then refused atomically.
        # WHY the public path wins: a diagnostic cause must never let the kernel take a different code
        # path than the caller's own documented contract, and an authority that is not a real
        # TokenAuthority must still SPEND CORRECTLY with the reason simply absent (fail-safe, never crash).
        # THE COST, named rather than glossed (a verify leg's finding against an earlier wording that
        # implied only "non-standard" authorities are affected): this is deliberately OVER-INCLUSIVE. A
        # COMPLIANT extender -- a subclass or faithful proxy that overrides BOTH `consume` AND
        # `_consume_with_reason` correctly -- is also pushed onto the public path, so ITS reason is
        # dropped and the audit record simply carries none. That is accepted on the merits, not
        # overlooked: nothing here can verify that such an override's private helper agrees with its
        # public method, so the only safe reading of a disagreement is to trust the documented public
        # contract. A lost diagnostic is recoverable; a spend the caller's own override refused is not.
        # The override test is BOTH class- and INSTANCE-level, and that is not defensive padding — a
        # class-only check was MEASURED to defeat a real refusal. With `authority.consume = <refuse>` set
        # on the INSTANCE (a monkeypatched emergency stop, a test double), `type(...).consume` is still
        # TokenAuthority's, so the class-only form took the private path, never called the override, and
        # SPENT THE QUOTA (probe: `override_called=0 result=True quota 5->4`) where HEAD's plain
        # `self.tokens.consume(...)` attribute lookup had honoured it and refused. Two model families
        # flagged the shape independently; it was then reproduced by execution before this line changed.
        # `callable` is checked for the same fail-safe reason: a non-callable attribute of that name must
        # fall back to the public path, not raise at the chokepoint.
        with_reason = getattr(self.tokens, "_consume_with_reason", None)
        public_consume_is_overridden = (
            getattr(type(self.tokens), "consume", None) is not TokenAuthority.consume
            or "consume" in getattr(self.tokens, "__dict__", {}))
        if not callable(with_reason) or public_consume_is_overridden:
            ok, reason = self.tokens.consume(token_id, scope, amount, action, args_digest, episode_id,
                                             agent_id, kill_check=self._kill_active,
                                             expected_kind=expected_kind), None
        else:
            ok, reason = with_reason(token_id, scope, amount, action, args_digest, episode_id, agent_id,
                                     kill_check=self._kill_active, expected_kind=expected_kind)
        payload = {"token_id": token_id, "scope": scope, "amount": amount, "ok": ok}
        if not ok and reason is not None:
            payload["reason"] = reason
        self.record(ep, ACTOR_KERNEL, "token_quota_consumed" if ok else "token_quota_denied", payload)
        return ok, reason

    def _kill_active(self) -> bool:
        """True iff any containment (FREEZE/QUOTA_ZERO/...) is active. Read under the token lock by
        TokenAuthority.consume to make the kill-check atomic with the quota deduct (C2)."""
        return self.kill.is_frozen or self.kill.quota_zeroed

    def kill_active(self) -> bool:
        """PUBLIC kill-state predicate for integrators wiring the exported macaroon/authority path.

        Pass this (``kill_check=kernel.kill_active``) to ``check_caveats`` / a standalone
        ``TokenAuthority.consume`` instead of the private ``_kill_active``. NOTE: a Kernel already BINDS
        its kill state into ``kernel.tokens`` at construction, so those exported paths fail CLOSED under
        kill BY DEFAULT — passing this is only needed to be explicit or to wire a *separate* authority."""
        return self._kill_active()

    def remaining_quota(self, token_id: str) -> int:
        """PUBLIC read-only quota lookup — the counterpart callers (Capability, _ScopedKernel) use
        instead of reaching through ``.tokens`` directly, so the same narrow method name works whether
        the caller holds a real Kernel or a scoped proxy over one."""
        return self.tokens.remaining_quota(token_id)

    # --- risk aggregation (trusted signals weighted higher) ------------------
    def aggregate_risk(self, signals: list[RiskSignal]) -> float:
        # Compute the weighted average outside the lock — pure arithmetic, no I/O.
        if not signals:
            with self._risk_lock:
                self._risk_state = 0.0
            return 0.0
        total_w = 0.0
        weighted = 0.0
        max_trusted = 0.0
        for s in signals:
            # SANITIZE each score: a non-finite (NaN/inf) or out-of-range score must not pull risk down,
            # cancel a real alarm (a negative score), nor bypass the gate. NaN -> 1.0 (fail-closed).
            score = 1.0 if not math.isfinite(s.score) else max(0.0, min(1.0, s.score))
            w = self._config.trusted_signal_weight if s.trusted else self._config.untrusted_signal_weight
            weighted += score * w
            total_w += w
            if s.trusted:
                max_trusted = max(max_trusted, score)
        avg = (weighted / total_w) if total_w else 0.0
        # A TRUSTED alarm is a FLOOR: untrusted noise — flooding many low scores, or injecting a
        # negative/NaN one — can only RAISE risk, never dilute a trusted signal below its own level.
        # (Defeats both the dilution and the negative-cancel attacks on the weighted average.)
        result = max(0.0, min(1.0, max(max_trusted, avg)))
        # M3: guard the read-modify-write of _risk_state so concurrent callers
        # cannot interleave their assigns, producing a non-deterministic final value.
        # The lock is not held across I/O; only the scalar assignment is inside.
        with self._risk_lock:
            self._risk_state = result
        return result

    @property
    def risk_state(self) -> float:
        with self._risk_lock:
            return self._risk_state

    # --- kill ----------------------------------------------------------------
    def trigger_kill(self, level: KillLevel, reason_code: str, episode_id: str = ""):
        """Trigger the graded kill. RETURNS the KillEvent so a caller can detect enforcement FAILURE
        (audit/kill red-team #10): a swallowed enforcer error — IAM_REVOKE / NETWORK_CUT / POWER_OFF
        that raised — leaves the system live; the return value (event.enforcer_errors) is the signal an
        incident responder needs. It is non-None even if an enforcer raised (the event is still built).
        In-tree callers keel.control.resample.defer_to_resample and
        keel.scale.retry_backpressure.run_killswitch_backpressure honor this contract by surfacing
        event.enforcer_errors through their own result's ``enforcement_confirmed`` field."""
        event = None
        _trigger_exc = None
        try:
            # C2 dual-lock TOCTOU (3-family Landlock-era re-audit, applied to the kill path): consume()
            # holds the TokenAuthority lock across (kill-check -> quota deduct). If the kill FLAGS are set
            # under a DIFFERENT lock, a FREEZE landing between a consume's kill-check and its deduct lets a
            # spend complete AFTER the kill. Setting the kill UNDER the SAME TokenAuthority lock linearizes
            # the two: every spend either completes-before-kill (consume got the lock first) or refuses-
            # after-kill (trigger got it first) — no spend completes once the flags are set. The lock is an
            # RLock and the enforcers run on this thread (revoke_all re-enters it), so there is no deadlock;
            # lock order is tokens->kill in BOTH consume and here, so no cycle.
            with self.tokens._lock:
                event = self.kill.trigger(level, reason_code)
        except BaseException as exc:
            _trigger_exc = exc
            raise
        finally:
            # the kill_triggered event must reach the tamper-evident log even if an enforcer raised
            # OR level failed validation in kill.trigger() -- this block must never itself raise, or it
            # masks the real exception and the audit write is lost (the exact bug this guards against).
            # Broad `except Exception` is deliberate here (not just TypeError/ValueError): level may be
            # an arbitrary caller-supplied object whose .name / __repr__ / __int__ can themselves raise
            # anything -- the audit write must survive all of that, not just the common cases.
            try:
                level_name = getattr(level, "name", None)
                if level_name is None:
                    level_name = repr(level)
            except Exception:
                level_name = "<unrepresentable>"
            try:
                level_int = int(level)
            except Exception:
                level_int = None
            self.record(episode_id, ACTOR_KILL, "kill_triggered",
                        {"level": level_int, "name": level_name, "reason": reason_code})
            if event is None:
                try:
                    _error = repr(_trigger_exc) if _trigger_exc is not None else None
                except Exception:
                    _error = f"<unrepresentable {type(_trigger_exc).__name__}>"
                self.record(episode_id, ACTOR_KILL, "kill_trigger_failed",
                            {"level": level_int, "name": level_name, "reason": reason_code,
                             "error": _error})
        if event is not None and event.enforcer_errors:
            self.record(episode_id, ACTOR_KILL, "kill_enforcer_failed",
                        {"level": int(level), "errors": event.enforcer_errors})
        return event

    def _on_kill(self, level: KillLevel, reason_code: str) -> None:
        # Structural coupling: QUOTA_ZERO and above invalidate every outstanding token.
        if level >= KillLevel.QUOTA_ZERO:
            self.tokens.revoke_all()


def authorize_reporting_reason(kernel, ctx: ExecutionContext, **kw
                               ) -> tuple[ExecutionToken | None, str | None]:
    """authorize() plus the kernel's OWN refusal reason, for surfaces that must report a cause.

    Returns ``(token, None)`` on success and ``(None, reason)`` on refusal, where ``reason`` is the
    same code the kernel just wrote to its ``token_denied`` audit record (``policy:<gate>`` or
    ``policy_escalate:<gate>`` carries the deciding gate). Surfaces used to invent a cause instead — the InterruptHandler hard-coded
    "(kill/rate/risk)", which was measurably FALSE for a policy refusal, and the schedulers emitted
    one constant string for every cause.

    Why a helper and not a direct ``kernel._authorize_with_reason(...)`` call at each site: Keel is
    wired into by out-of-tree code, and a kernel STAND-IN that implements the public surface but not
    this private method is a perfectly ordinary thing for a caller to build (a test double, a
    wrapper). Calling the private method directly turns such a caller into an AttributeError — a
    breaking change for a diagnostic-only feature. This degrades instead: a stand-in without the
    method still authorizes normally and simply reports no cause. It never invents one.

    THE PUBLIC OVERRIDE ALWAYS WINS (round-2 verify finding — a real weakening this helper had, and
    the reason for the ``authorize`` identity check below). ``getattr`` finds
    ``_authorize_with_reason`` even when it is merely INHERITED. So a subclass that hardens the
    PUBLIC, documented ``authorize()`` — the natural thing for an integrator to do, since the private
    method is undocumented — would have had its override SILENTLY BYPASSED: measured, such a subclass
    refused a scope through ``k.authorize(ctx)`` while this helper minted a token for it. A
    diagnostic feature must never be able to grant what a caller's own contract refuses. So whenever
    ``authorize`` is not Kernel's own implementation, the public path is taken and NO reason is
    reported: the cause is a nice-to-have, the refusal is not. No in-tree class subclasses Kernel,
    so this costs nothing today and closes the trap for out-of-tree integrators.

    THAT GUARD WAS CLASS-ONLY, AND THE GAP WAS A REAL GRANT BYPASS -- found while building the SPEND
    sibling below, then REPRODUCED HERE BY EXECUTION before this line changed. With
    ``kernel.authorize`` overridden on the INSTANCE (a monkeypatched refusal, a test double),
    ``type(kernel).authorize`` is still ``Kernel.authorize``, so this helper took the private path,
    never called the override, and MINTED A TOKEN the caller's own contract had refused
    (``override_called=0 token_minted=True``). BOTH sites' bugs granted a capability -- the spend
    version was measured spending real quota (``override_called=0 result=True quota 5->4``), so an
    earlier draft of this sentence, which called that one "only a dropped audit reason", was FALSE:
    it confused the cost of the FIX (a compliant extender loses its reason) with the cost of the BUG
    (the caller's refusal was bypassed). What differs is only WHAT was wrongly granted: a token here,
    a quota unit there. Corrected rather than annotated. The override
    test is therefore BOTH class- and instance-level, and ``callable`` replaces ``is None`` so a
    non-callable attribute of that name falls back instead of raising at the mint chokepoint. Pinned
    by ``test_denial_reason_fidelity.py``; the sentence above about subclasses is kept because it
    remains true and is the reason the class arm exists.
    """
    with_reason = getattr(kernel, "_authorize_with_reason", None)
    public_authorize_is_overridden = (
        getattr(type(kernel), "authorize", None) is not Kernel.authorize
        or "authorize" in getattr(kernel, "__dict__", {}))
    if not callable(with_reason) or public_authorize_is_overridden:
        return kernel.authorize(ctx, **kw), None
    return with_reason(ctx, **kw)


def consume_reporting_reason(kernel, token, scope, amount=1, **kw
                             ) -> tuple[bool, str | None]:
    """Report the cause of a SPEND refusal for an OPERATOR-facing audit record only.

    Must NEVER be used to build a message returned to a caller or a model; the model-facing
    ``KeelDenied`` reason is a deliberately constant per-adapter string.

    The override test is BOTH class- and INSTANCE-level. A class-only check was MEASURED to
    defeat a real refusal here too: with ``kernel.consume = <refuse>`` set on the INSTANCE, the
    class attribute is still ``Kernel.consume``, so this helper took the private path, never
    called the override, and spent the quota — where the HEAD call site (a plain
    ``kernel.consume(...)``) had honoured it. See the same note in ``Kernel._consume_with_reason``.
    """
    with_reason = getattr(kernel, "_consume_with_reason", None)
    public_consume_is_overridden = (
        getattr(type(kernel), "consume", None) is not Kernel.consume
        or "consume" in getattr(kernel, "__dict__", {}))
    if not callable(with_reason) or public_consume_is_overridden:
        return kernel.consume(token, scope, amount, **kw), None
    return with_reason(token, scope, amount, **kw)
