"""AgentMemory — an append-only, kernel-audited cross-task context store.

Workers and the commander need a place to stash facts that outlive a single task
(decisions made, files produced, intermediate findings) so later tasks in the same — or
a later — episode can build on them. That store must not become a second, drift-prone
source of truth that diverges from what the kernel actually saw happen. So every write
here is *mirrored into the kernel's hash-chained audit log* (actor "M", action
"memory_write"): the audit chain remains the canonical record, and the memory is just a
fast, queryable projection of it.

Design properties:
  - append-only: ``put``/``append_event`` only add; nothing is mutated or deleted. The
    key/value view exposes the latest value for a key, but the full write history is
    retained as events for replay.
  - kernel-audited: when a kernel is supplied, every write calls
    ``kernel.record(episode_id, "M", "memory_write", {...})``, so the write is committed
    to the tamper-evident chain and ``kernel.verify()`` continues to hold.
  - optionally persisted: with a ``path`` the store appends each write as a JSONL line and
    can ``load`` it back, independent of (and complementary to) the kernel's own audit file.
    A store bound to a non-empty file refuses writes until ``load`` is called (see
    ``UnloadedPersistenceError``), so an unloaded reopen cannot silently restart ``seq`` at 0.
    Persistence is corruption-resilient (NOT full crash durability — there is no ``fsync``, so
    it is not power-loss durable): a write serializes and validates its key BEFORE mutating any
    in-memory state, so a write that fails before it is persisted changes neither the store nor
    its file (a rarer partial disk write can still leave a torn tail on the file, which ``load``
    then recovers the prefix up to — dropping the torn tail and everything after it); and
    ``load`` recovers the intact append-only prefix and flags ``load_error`` instead of raising
    when a line is torn, undecodable, corrupt, or wrong-shaped for a ``MemoryEvent`` (here
    "wrong-shaped" = a truthy non-dict ``payload``, the one shape this store's own writes never
    produce; see ``load``) (soft-failing like the kernel audit chain's ``load``, which also
    recovers rather than raising — though this store localizes a PARSE/SHAPE failure to a line
    (``unreadable_line_N``), falling back to a coarse whole-file ``unreadable`` only for an
    open/decode error it cannot localize, whereas the audit chain flags the whole file coarsely;
    and this store signals only via the opt-in ``load_error`` attribute whereas the audit chain
    also RETURNS ``False``).
    The torn tail is flagged, NOT repaired on disk: a store re-loaded from a torn file keeps the
    torn bytes, so a later ``put`` appends AFTER them and a subsequent ``load`` stops at that line
    again (see ``test_persist_after_torn_tail_is_not_auto_repaired``) — repair by re-persisting to
    a fresh path.

Pure stdlib: no third-party imports.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from keel.kernel.kernel import Kernel

# Actor + action codes used when mirroring writes into the kernel audit chain.
ACTOR_MEMORY = "M"
ACTION_MEMORY_WRITE = "memory_write"

# Event kinds the store distinguishes internally. A ``put`` is recorded as a "kv" event
# (so the full history of a key is replayable); ``append_event`` records its own kind.
_KIND_KV = "kv"


class UnloadedPersistenceError(RuntimeError):
    """Raised when a write is attempted on a store bound to a NON-EMPTY persistence file that
    has not been :meth:`load`ed. Writing then would restart ``seq`` at 0 and append
    duplicate/overlapping seqs to the file (silent corruption the kv last-wins view hides).
    Call ``.load()`` first (to append after existing history) or use a fresh path."""


@dataclass
class MemoryEvent:
    """One append-only entry in the memory log.

    ``kind`` is ``"kv"`` for key/value writes (``key`` set) or a caller-supplied label
    for free-form events (``key`` is ``None``). ``seq`` is a monotonically increasing
    index assigned at append time.
    """

    seq: int
    episode_id: str
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "episode_id": self.episode_id,
            "kind": self.kind,
            "payload": self.payload,
            "key": self.key,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryEvent":
        return cls(
            seq=int(data["seq"]),
            episode_id=data.get("episode_id", ""),
            kind=data.get("kind", _KIND_KV),
            payload=data.get("payload", {}) or {},
            key=data.get("key"),
        )


class AgentMemory:
    """Append-only key/value + event store, mirrored into the kernel audit chain.

    Parameters
    ----------
    kernel:
        Optional :class:`keel.kernel.kernel.Kernel`. When given, every write is mirrored
        into its audit chain via ``kernel.record(episode_id, "M", "memory_write", ...)``.
    path:
        Optional JSONL file. When given, every write is appended as one line and
        :meth:`load` can rebuild the store from it.
    """

    def __init__(self, kernel: "Kernel | None" = None, path: Path | str | None = None) -> None:
        self._kernel = kernel
        self.path = Path(path) if path is not None else None
        self._kv: dict[str, Any] = {}
        self._events: list[MemoryEvent] = []
        self._seq = 0
        # False until :meth:`load` reconciles this store with an EXISTING on-disk file. A no-op
        # load of a MISSING/None path leaves it False, so history that later appears at a path that
        # was ABSENT at load-time is still guarded (the grounded [0,1,0] TOCTOU). `_write` refuses
        # to write to a NON-EMPTY persistence file on an unloaded, still-empty store (that would
        # restart seq at 0 -> duplicate seqs). See load() for the residual (existing-empty-file
        # load, cross-process writers) this intra-process guard does NOT cover.
        self._loaded = False
        # Set by :meth:`load` to a short reason string when the JSONL file could not be read
        # in full (a crash-torn trailing line or a corrupt line); ``None`` after a clean load.
        # The recovered prefix is still loaded — this only flags that later events were dropped.
        self.load_error: str | None = None
        # put/append_event may be called from concurrent workers; keep the log coherent.
        self._lock = threading.Lock()

    # --- writes --------------------------------------------------------------
    def put(self, episode_id: str, key: str, value: Any) -> MemoryEvent:
        """Store ``value`` under ``key`` (latest write wins for :meth:`get`).

        The write is appended to the event log, mirrored into the kernel audit chain, and
        persisted if a path was configured. Returns the recorded :class:`MemoryEvent`.
        """
        return self._write(episode_id, _KIND_KV, {"key": key, "value": value}, key=key)

    def append_event(self, episode_id: str, kind: str, payload: dict[str, Any] | None = None) -> MemoryEvent:
        """Append a free-form event of ``kind`` (does not touch the key/value view)."""
        return self._write(episode_id, kind, dict(payload or {}), key=None)

    def _write(self, episode_id: str, kind: str, payload: dict[str, Any], *, key: str | None) -> MemoryEvent:
        with self._lock:
            # Fail closed: refuse the FIRST write of an unloaded store bound to a non-empty file.
            # Writing here would stamp seq=0 over existing on-disk seqs, appending a duplicate/
            # overlapping seq that a later load() cannot detect (and the kv last-wins view hides).
            # Escape hatch is the sanctioned one: call .load() first (sets _loaded), or use a fresh
            # path. Raised BEFORE any persist/mutation, so nothing is written or corrupted.
            if (
                self.path is not None
                and not self._loaded
                and not self._events
                and self.path.exists()
                and self.path.stat().st_size > 0
            ):
                raise UnloadedPersistenceError(
                    f"AgentMemory: refusing to write to non-empty persistence file {self.path} "
                    f"that has not been loaded — call .load() first (to append after existing "
                    f"history) or use a fresh path; writing now would restart seq at 0 and create "
                    f"duplicate/overlapping seqs on disk."
                )
            event = MemoryEvent(
                seq=self._seq,
                episode_id=episode_id,
                kind=kind,
                payload=payload,
                key=key,
            )
            # Validate the one in-memory op that can fail for a public-API write — an unhashable
            # kv key — BEFORE touching disk, so a bad key raises here with nothing persisted and
            # nothing mutated. (``payload`` is always a dict here: ``put`` and ``append_event`` both
            # construct it, so the ``_kv[key] = payload.get(...)`` below cannot fail on shape; a
            # direct ``_write`` call with a non-dict payload is out of the public contract.)
            if kind == _KIND_KV and key is not None:
                hash(key)  # raises TypeError for an unhashable key, before any side effect
            # Persist to disk FIRST, before mutating in-memory state: a serialization or bad-key
            # failure then raises before any state changes, so the store and its file do not
            # diverge (previously the event was appended and _seq bumped BEFORE _persist, so a
            # failed persist left the in-memory store one event ahead of the file). This covers
            # PRE-write failures only — it is not power-loss durability (no fsync), and a write
            # that fails PART-way through (e.g. ENOSPC mid-``f.write``) can still leave a torn
            # suffix on disk, which load() then recovers the prefix up to (see :meth:`load`).
            if self.path is not None:
                self._persist(event)
            self._seq += 1
            self._events.append(event)
            if kind == _KIND_KV and key is not None:
                self._kv[key] = payload.get("value")
        # Mirror into the kernel's tamper-evident chain. Done outside the local lock so a
        # slow audit write doesn't serialize all memory writers; the kernel serializes its
        # own chain internally.
        if self._kernel is not None:
            self._kernel.record(
                episode_id,
                ACTOR_MEMORY,
                ACTION_MEMORY_WRITE,
                {"seq": event.seq, "kind": kind, "key": key},
            )
        return event

    # --- reads ---------------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        """Return the latest value stored under ``key``, or ``default`` if absent."""
        with self._lock:
            return self._kv.get(key, default)

    def events(self, kind: str | None = None) -> list[MemoryEvent]:
        """Return the append-only event log (optionally filtered by ``kind``), in order."""
        with self._lock:
            if kind is None:
                return list(self._events)
            return [e for e in self._events if e.kind == kind]

    def snapshot(self) -> dict[str, Any]:
        """Return a plain-dict snapshot of the store (key/value view + event count)."""
        with self._lock:
            return {
                "kv": dict(self._kv),
                "events": [e.to_dict() for e in self._events],
                "count": len(self._events),
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)

    # --- persistence ---------------------------------------------------------
    def _persist(self, event: MemoryEvent) -> None:
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event.to_dict(), ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def load(self) -> "AgentMemory":
        """Rebuild the in-memory state from the JSONL file (if any). Returns self.

        Loading replays the persisted events: it does NOT re-mirror them into the kernel
        (they were already audited when first written), so ``load`` is idempotent and
        leaves an attached kernel's audit chain untouched.

        Corruption resilience: a persisted store can end up with an unreadable line — most
        commonly a trailing line torn by a crash mid-write (the file is append-only), but also,
        since this store holds only an in-process lock and NOT a cross-process file lock, a line
        corrupted by a second writer process or an external edit. Rather than raise — which would
        let one bad line make the whole store unloadable — ``load`` replays complete, well-formed
        lines and STOPS at the first line it cannot parse, decode, or shape into a MemoryEvent
        (the shape check enforces the one invariant this store's writes always hold — a dict
        ``payload`` — for EVERY kind, not just kv; it is not full per-field schema validation),
        dropping that line and everything after it. ``self.load_error`` is set to a short reason
        (``"unreadable_line_N"`` for a line it can localize, or ``"unreadable"`` for an open/decode
        failure it cannot) and is ``None`` on a clean load, so a caller can tell "recovered a
        truncated prefix" from "read the whole file". ``load_error`` is an OPT-IN signal: ``load``
        always returns ``self`` (it never raises on corruption and never returns a status), so a
        caller that does not read ``load_error`` proceeds silently on the truncated prefix — this
        differs from ``AuditChain.load()``, which returns ``False`` on a corrupt chain. Stopping at the first UNPARSEABLE NON-EMPTY
        line (rather than skipping it and continuing) is deliberate: for an append-only log a
        mid-file parse failure means real corruption, and silently stitching across the hole could
        surface an inconsistent state. (Blank / whitespace-only lines are the one exception — they
        are skipped, not treated as corruption, matching the JSONL trailing-newline convention.)
        Events after the corruption are dropped from this in-memory projection; whether the kernel
        audit chain still records a dropped write depends on the corruption source, because
        ``_write`` mirrors to the kernel only AFTER the disk persist succeeds (and ``load`` never
        re-mirrors on replay). A middle line corrupted by a LATER external edit was fully written
        AND mirrored when first written, so a kernel attached at that time retains it (seq/kind/key,
        not the value) even though ``load`` now drops it; but a crash-TORN trailing line died
        mid-persist, BEFORE the kernel mirror, so that write was never mirrored either — it is
        absent from both this projection and the kernel. Conversely, an event whose line reaches
        disk in full but whose kernel mirror never runs — a crash after a successful persist but
        before the post-lock ``kernel.record`` mirror, or a late ``_persist`` error that still left
        a complete line — is re-projected by a later ``load`` yet ABSENT from the kernel audit chain
        (``load`` never re-mirrors), so disk and the audit chain are NOT a two-phase-atomic commit.
        This is corruption resilience, not power-loss durability (no fsync).
        """
        if self.path is None or not self.path.exists():
            # No file to read: a true no-op. Do NOT set ``_loaded`` here — the store has NOT
            # reconciled with any on-disk history, so if the file later appears non-empty (a second
            # writer / a concurrent instance on the same path) the ``_write`` guard MUST still fire.
            # Setting ``_loaded`` on this no-op path would be a TOCTOU that would let an unloaded
            # reopen restart seq at 0 once the file appeared (probe-reproduced hazard: on-disk
            # seqs [0,1,0] observed when the store writes a path it never reconciled with). This
            # ordering was chosen during this change's own drafting, never a committed regression.
            # Leave ``load_error`` as-is rather than clearing it here — clearing before the read even
            # begins would let a re-``load`` of an instance whose file has since disappeared falsely
            # reset a prior "truncated prefix" flag to ``None`` while the stale prefix is still
            # resident in memory (a fresh instance already has ``load_error is None`` from
            # ``__init__``, so this stays correct for that path).
            return self
        with self._lock:
            self.load_error = None  # reset only once a real read of an existing file begins
            self._kv.clear()
            self._events.clear()
            self._seq = 0
            try:
                # Match the audit chain's load: errors="surrogatepass" tolerates lone surrogate
                # code points that strict utf-8 would reject. A line torn mid-UTF-8-character by a
                # crash still raises UnicodeDecodeError during iteration — the OUTER except below is
                # what recovers that (flagging "unreadable"); the inner except handles a line that
                # decodes but will not parse or shape into an event.
                with self.path.open(encoding="utf-8", errors="surrogatepass") as f:
                    for lineno, line in enumerate(f, start=1):
                        if not line.strip():
                            continue
                        try:
                            event = MemoryEvent.from_dict(json.loads(line))
                            # Validate the one MemoryEvent-shape invariant this store's own writes
                            # always satisfy: payload is ALWAYS a dict (put/append_event both
                            # construct one), so a truthy non-dict payload on disk is corruption.
                            # Reject it HERE for EVERY kind — not just kv — so a non-kv event with
                            # e.g. payload="nope" is dropped and flagged at load, rather than loaded
                            # CLEAN (load_error None) with a malformed non-dict payload silently in
                            # the projection. (This store never calls ``.get`` on a non-kv payload,
                            # so without this guard the corruption would enter the projection
                            # undetected, not raise in-store — the guard is what surfaces it.)
                            # (from_dict coerces a MISSING or falsy payload to {}, so this trips only
                            # on a truthy non-dict; it is a payload-shape check, NOT full schema
                            # validation of every field.)
                            if not isinstance(event.payload, dict):
                                raise TypeError("payload is not a dict")
                            kv: tuple[str, Any] | None = None
                            if event.kind == _KIND_KV and event.key is not None:
                                # Resolve the kv side-effect (an unhashable key raises here) BEFORE
                                # mutating, so a bad line is dropped cleanly rather than half-applied.
                                kv = (event.key, event.payload.get("value"))
                                hash(kv[0])
                        except Exception:  # noqa: BLE001 - any failure parsing/shaping ONE line
                            # means that line is unusable (JSONDecodeError, a wrong shape, an
                            # out-of-range seq -> OverflowError [an ArithmeticError, NOT in a narrow
                            # parse-error tuple], an unhashable key, ...): drop it and stop. The
                            # catch is intentionally BROAD — from_dict can raise beyond a narrow
                            # tuple, so a narrow guard would let a novel malformed-line error escape
                            # and brick the load (the very failure this recovers from). The trade:
                            # a transient system error mid-parse would also stop here, which is
                            # fail-SAFE (the recovered prefix is kept and load_error is set). A
                            # systematic parse bug would fail every line, including the well-formed
                            # ones the clean-load test asserts load cleanly.
                            self.load_error = f"unreadable_line_{lineno}"
                            break
                        self._events.append(event)
                        self._seq = max(self._seq, event.seq + 1)
                        if kv is not None:
                            self._kv[kv[0]] = kv[1]
            except (OSError, UnicodeDecodeError):
                # open() failed, or a read / UTF-8 decode errored during iteration: keep whatever
                # prefix was recovered and flag it, rather than raising (soft-failing like the audit
                # chain's load, which also recovers rather than raising).
                if self.load_error is None:
                    self.load_error = "unreadable"
            # Mark loaded ONLY now — inside the lock, AFTER the replay reconciled ``_seq`` with
            # whatever the file held (a clean history, a soft-failed recovered prefix, or nothing
            # for a 0-byte/blank-only file). Set here (not at the top) so a no-op load of a MISSING
            # path never marks the store loaded — that closes the grounded [0,1,0] TOCTOU where the
            # file appears AFTER an unloaded reopen. Set under the lock so a concurrent first ``put``
            # on this instance either fires the guard (not yet reconciled) or writes from the
            # reconciled ``_seq``. NOT closed (out of sim4#5 scope; would need per-write re-stat, and
            # collides with the recover-and-continue contract for an all-corrupt file): loading an
            # EXISTING empty/blank/all-corrupt file stamps _loaded True with no real history, so a
            # SEPARATE writer that fills it afterwards is then unguarded; and no INTER-process lock
            # covers a file created between this guard's stat() and the append.
            self._loaded = True
        return self
