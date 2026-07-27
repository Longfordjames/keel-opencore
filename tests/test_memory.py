"""AgentMemory tests — the cross-task context store and its kernel-audit mirroring.

These assert the store's read/write contract, that every write is committed to the
kernel's tamper-evident chain (and that the chain still verifies), that the event log
accumulates, that JSONL persistence round-trips, and that missing-key reads fall back to
the supplied default.
"""

from __future__ import annotations

from pathlib import Path

import json

import pytest

from keel.kernel import Kernel
from keel.memory import ACTION_MEMORY_WRITE, ACTOR_MEMORY, AgentMemory, UnloadedPersistenceError


def test_put_get_round_trip():
    mem = AgentMemory()
    mem.put("ep-1", "owner", "task-a")
    mem.put("ep-1", "count", 7)
    assert mem.get("owner") == "task-a"
    assert mem.get("count") == 7


def test_put_latest_write_wins():
    mem = AgentMemory()
    mem.put("ep-1", "k", "first")
    mem.put("ep-1", "k", "second")
    assert mem.get("k") == "second"
    # but both writes are retained in the append-only log
    kv_events = mem.events(kind="kv")
    assert [e.payload["value"] for e in kv_events] == ["first", "second"]


def test_missing_key_returns_default():
    mem = AgentMemory()
    assert mem.get("nope") is None
    assert mem.get("nope", default="fallback") == "fallback"
    mem.put("ep-1", "present", 1)
    assert mem.get("absent", default=-1) == -1


def test_writes_mirrored_into_kernel_audit_chain():
    kernel = Kernel()
    before = len(kernel.audit)
    mem = AgentMemory(kernel=kernel)

    mem.put("ep-1", "decision", "ship")
    mem.append_event("ep-1", "note", {"text": "looks good"})

    # exactly two new audit records, both authored by the memory actor.
    records = kernel.audit.records()
    new = records[before:]
    assert len(new) == 2
    assert all(r.actor == ACTOR_MEMORY for r in new)
    assert all(r.action == ACTION_MEMORY_WRITE for r in new)
    # the audited payload carries the seq/kind/key of the write.
    assert new[0].payload["kind"] == "kv"
    assert new[0].payload["key"] == "decision"
    assert new[1].payload["kind"] == "note"
    assert new[1].payload["key"] is None

    # mirroring must not break tamper-evidence.
    assert kernel.verify() is True


def test_no_kernel_writes_are_still_stored():
    # a kernel is optional; without one, writes still land in the store.
    mem = AgentMemory()
    mem.put("ep-1", "k", "v")
    mem.append_event("ep-1", "evt", {"a": 1})
    assert mem.get("k") == "v"
    assert len(mem.events()) == 2


def test_append_event_accumulates_and_does_not_touch_kv():
    mem = AgentMemory()
    mem.append_event("ep-1", "started", {"task": "a"})
    mem.append_event("ep-1", "progress", {"pct": 50})
    mem.append_event("ep-2", "started", {"task": "b"})

    all_events = mem.events()
    assert len(all_events) == 3
    # ordered, with monotonic seq
    assert [e.seq for e in all_events] == [0, 1, 2]
    assert [e.kind for e in all_events] == ["started", "progress", "started"]
    # filtering by kind works
    assert len(mem.events(kind="started")) == 2
    # free-form events do not populate the key/value view
    assert mem.get("task") is None


def test_snapshot_reflects_state():
    mem = AgentMemory()
    mem.put("ep-1", "a", 1)
    mem.append_event("ep-1", "evt", {"x": 9})
    snap = mem.snapshot()
    assert snap["kv"] == {"a": 1}
    assert snap["count"] == 2
    assert len(snap["events"]) == 2
    # snapshot is a copy: mutating it must not affect the store
    snap["kv"]["a"] = 999
    assert mem.get("a") == 1


def test_persistence_round_trip(tmp_path: Path):
    path = tmp_path / "memory.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep-1", "owner", "task-a")
    mem.put("ep-1", "count", 3)
    mem.append_event("ep-1", "note", {"text": "hi"})
    assert path.exists()

    # a fresh store backed by the same file rebuilds identical state via load().
    restored = AgentMemory(path=path).load()
    assert restored.get("owner") == "task-a"
    assert restored.get("count") == 3
    assert len(restored.events()) == 3
    assert restored.snapshot()["kv"] == {"owner": "task-a", "count": 3}

    # seq continues monotonically after a load (no collision with restored events).
    nxt = restored.put("ep-1", "extra", True)
    assert nxt.seq == 3


def test_persistence_plus_kernel_keeps_chain_verified(tmp_path: Path):
    path = tmp_path / "memory.jsonl"
    kernel = Kernel()
    mem = AgentMemory(kernel=kernel, path=path)
    mem.put("ep-1", "k", "v")
    mem.append_event("ep-1", "evt", {"n": 1})

    assert kernel.verify() is True

    # load() replays from disk without re-mirroring into the kernel (idempotent).
    audit_len = len(kernel.audit)
    restored = AgentMemory(kernel=kernel, path=path).load()
    assert restored.get("k") == "v"
    assert len(kernel.audit) == audit_len   # load did not append audit records
    assert kernel.verify() is True


def test_load_with_no_file_is_noop(tmp_path: Path):
    path = tmp_path / "absent.jsonl"
    mem = AgentMemory(path=path).load()
    assert len(mem.events()) == 0
    assert mem.get("anything") is None
    assert mem.load_error is None


# --- crash / corruption tolerance (deep-pass #23 hardening) ------------------------------
# A persisted store can pick up an unreadable line — most often a trailing line torn by a crash
# mid-write (the file is append-only), but also a corrupt / undecodable / wrong-shaped line.
# load() must recover the intact prefix and flag load_error rather than let one bad line make the
# whole store unloadable. On the PRE-fix code load() parsed each line unguarded (and iterated a
# strict-utf-8 file), so a torn ASCII line, a torn UTF-8 line, a non-dict payload, an unhashable
# key, or an unreadable path each raised and bricked the store; the tests below pin every path.
# Each test below fails on the pre-fix code — its assert flagged "# distinguishing" is the one that
# flips (verified: these 14 tests all fail pre-fix). The extra disk-state asserts within them (e.g.
# `count("\n") == 1`) are invariant pins that also hold pre-fix; they are regression fences, not
# the distinguishing signal.

def test_load_recovers_prefix_after_torn_trailing_line(tmp_path: Path):
    path = tmp_path / "torn.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "a", "v1")
    mem.put("ep", "b", "v2")
    mem.put("ep", "c", "v3")
    # simulate a crash mid-persist: an unterminated final JSON line, no newline.
    with path.open("a", encoding="utf-8") as f:
        f.write('{"seq": 3, "episode_id": "ep", "kind": "kv", "payl')

    restored = AgentMemory(path=path).load()   # distinguishing: pre-fix this raised JSONDecodeError
    # the three complete writes are fully recovered...
    assert restored.get("a") == "v1"
    assert restored.get("b") == "v2"
    assert restored.get("c") == "v3"
    assert len(restored.events()) == 3
    # ...and the torn tail is flagged (1-indexed line 4) so a caller can tell it was truncated.
    assert restored.load_error == "unreadable_line_4"
    # the recovered store is usable IN MEMORY and seq continues past the recovered prefix. (This
    # is NOT full durability: the torn tail is flagged, not truncated on disk, so a re-persist
    # appends after it — see test_persist_after_torn_tail_is_not_auto_repaired for that boundary.)
    assert restored.put("ep", "d", "v4").seq == 3


def test_persist_after_torn_tail_is_not_auto_repaired(tmp_path: Path):
    """Honest boundary of torn-tail recovery: load FLAGS the tail but does NOT truncate it on
    disk, so a write persisted to the same file glues onto the torn bytes and a subsequent load
    stops there again — the post-recovery write is dropped on reload. This is a KNOWN limitation
    (corruption resilience, not durable auto-repair); pinned here so it is disclosed, not hidden,
    and so a future auto-repair HARDEN has a red-to-green target. Repair = re-persist to a fresh
    path.
    """
    path = tmp_path / "torn2.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "a", "v1")
    with path.open("a", encoding="utf-8") as f:
        f.write('{"seq": 1, "episode_id": "ep", "kind": "kv", "payl')   # torn tail, no newline

    restored = AgentMemory(path=path).load()
    assert restored.load_error == "unreadable_line_2"
    restored.put("ep", "b", "v2")              # persists AFTER the torn tail (append mode)
    assert restored.get("b") == "v2"           # present in memory...

    reloaded = AgentMemory(path=path).load()   # ...but a reload still stops at the torn line 2
    assert reloaded.get("a") == "v1"
    assert reloaded.get("b") is None           # the post-recovery write did NOT survive on disk
    assert reloaded.load_error == "unreadable_line_2"


def test_load_stops_at_corrupt_middle_line(tmp_path: Path):
    path = tmp_path / "midcorrupt.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "a", "v1")
    mem.put("ep", "b", "v2")
    mem.put("ep", "c", "v3")
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1] = '{"seq": 1, BROKEN'                       # corrupt the middle line
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    restored = AgentMemory(path=path).load()   # distinguishing: pre-fix this raised JSONDecodeError
    # recover only the prefix BEFORE the corruption; do NOT stitch across the hole.
    assert restored.get("a") == "v1"
    assert restored.get("b") is None
    assert restored.get("c") is None
    assert len(restored.events()) == 1
    assert restored.load_error == "unreadable_line_2"


def test_load_stops_at_wrong_shaped_line(tmp_path: Path):
    path = tmp_path / "wrongshape.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "a", "v1")
    with path.open("a", encoding="utf-8") as f:
        f.write("[1, 2, 3]\n")                            # valid JSON, but not a MemoryEvent dict

    restored = AgentMemory(path=path).load()   # distinguishing: pre-fix from_dict raised on a list
    assert restored.get("a") == "v1"
    assert len(restored.events()) == 1
    assert restored.load_error == "unreadable_line_2"


def test_write_with_unserializable_value_leaves_memory_and_disk_consistent(tmp_path: Path):
    """A PRE-persist failure (json.dumps raises before the append) must not leave the in-memory
    store one event ahead of its file. NOTE this is scoped to pre-persist consistency (memory+disk
    stay in lock-step), NOT full write atomicity: a mid-write ENOSPC tear is a separate,
    load-recovered case (not covered here), and the kernel mirror is not part of this guarantee."""
    path = tmp_path / "atomic.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "good", "v1")

    with pytest.raises(TypeError):                         # a bare object() is not JSON-serializable
        mem.put("ep", "bad", object())

    # distinguishing: pre-fix the event was appended + _seq bumped BEFORE the failing persist, so
    # the in-memory store held 2 events while the file held 1 (a silent memory/disk tear). Post-fix
    # nothing is mutated on failure — memory and disk stay in lock-step.
    assert len(mem.events()) == 1
    assert mem.get("bad") is None
    assert path.read_text(encoding="utf-8").count("\n") == 1   # only the one good line on disk
    # the store is undamaged and keeps working; a fresh load round-trips cleanly.
    mem.put("ep", "after", "v2")
    reloaded = AgentMemory(path=path).load()
    assert reloaded.get("good") == "v1"
    assert reloaded.get("after") == "v2"
    assert reloaded.load_error is None


def test_clean_load_sets_no_load_error(tmp_path: Path):
    """A well-formed file must load fully with load_error None (guards a false-positive flag)."""
    path = tmp_path / "clean.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "owner", "task-a")
    mem.append_event("ep", "note", {"text": "hi"})

    restored = AgentMemory(path=path).load()
    assert restored.get("owner") == "task-a"
    assert len(restored.events()) == 2
    assert restored.load_error is None


def test_load_recovers_prefix_after_torn_utf8_char(tmp_path: Path):
    """A crash that tears the last line mid-UTF-8-character must not brick load().

    Values persist with ensure_ascii=False, so a non-ASCII value is stored as raw multibyte
    UTF-8; a crash can tear the tail mid-character. Pre-fix, the strict-utf-8 file iterator
    raised UnicodeDecodeError OUTSIDE the parse guard and bricked the whole store.
    """
    path = tmp_path / "utf8.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "a", "v1")
    mem.put("ep", "b", "值二")                      # non-ASCII value -> raw multibyte UTF-8 on disk
    with path.open("ab") as f:                       # append raw truncated UTF-8 bytes (torn 3-byte char)
        f.write(b'{"seq": 2, "kind":"kv","key":"c","payload":{"value":"\xe5\x80')

    restored = AgentMemory(path=path).load()   # distinguishing: pre-fix iteration raised UnicodeDecodeError
    assert restored.get("a") == "v1"
    assert restored.get("b") == "值二"
    assert restored.get("c") is None
    # This specific tear (a truncated multibyte sequence at EOF) DETERMINISTICALLY raises
    # UnicodeDecodeError in the file iterator, which the OUTER except catches -> the coarse
    # whole-file "unreadable" flag. (A torn ASCII byte that still decodes but won't parse would
    # instead take the inner "unreadable_line_N" path; those cases are covered by the other
    # torn-line tests above.)
    assert restored.load_error == "unreadable"


def test_load_stops_at_non_dict_payload(tmp_path: Path):
    """A well-formed JSON line whose ``payload`` is not a dict must be dropped, not raise.

    from_dict keeps a truthy non-dict payload as-is, so event.payload.get(...) used to raise
    AttributeError OUTSIDE the parse guard and brick the store.
    """
    path = tmp_path / "badpayload.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "a", "v1")
    with path.open("a", encoding="utf-8") as f:
        f.write('{"seq":1,"episode_id":"ep","kind":"kv","key":"b","payload":"nope"}\n')

    restored = AgentMemory(path=path).load()   # distinguishing: pre-fix raised AttributeError on payload.get
    assert restored.get("a") == "v1"
    assert restored.get("b") is None
    assert restored.load_error == "unreadable_line_2"


def test_write_with_unhashable_key_leaves_memory_and_disk_consistent(tmp_path: Path):
    """An unhashable kv key must fail the write cleanly (PRE-persist): the hash guard raises
    before any disk or in-memory mutation, so no phantom line is persisted and memory+disk stay in
    lock-step. (Scoped to pre-persist consistency, not full write atomicity. Post-fix, load would
    also soft-drop + flag such a line rather than brick — the write-side guard makes that moot.)"""
    path = tmp_path / "unhashable.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "good", "v1")

    with pytest.raises(TypeError):
        mem.put("ep", ["bad_key"], "val")            # a list is not a valid (hashable) key

    # distinguishing: the hash(key) guard raises BEFORE _persist and before any in-memory
    # mutation, so _events stays at 1 and the file stays at one line. Without the guard (in this
    # persist-first _write) the unhashable key would fail only at the _kv[key] assignment — after
    # the line was persisted AND the event appended — so both the file and _events would run one
    # ahead (a phantom event with no _kv entry). Both asserts below pin that pre-persist consistency.
    assert len(mem.events()) == 1
    assert path.read_text(encoding="utf-8").count("\n") == 1
    reloaded = AgentMemory(path=path).load()
    assert reloaded.get("good") == "v1"
    assert reloaded.load_error is None


def test_load_recovers_when_path_is_unreadable(tmp_path: Path):
    """An OSError from open() (here: the path is a directory) must be flagged, not raised."""
    path = tmp_path / "is_a_dir.jsonl"
    path.mkdir()

    restored = AgentMemory(path=path).load()   # distinguishing: pre-fix open() raised IsADirectoryError
    assert len(restored.events()) == 0
    assert restored.load_error == "unreadable"


def test_load_stops_at_out_of_range_seq(tmp_path: Path):
    """A line whose ``seq`` is out of integer range must be dropped, not raise OverflowError.

    Python's json accepts ``Infinity``; ``int(float('inf'))`` raises OverflowError, which is an
    ArithmeticError — NOT a ValueError — so a narrow parse-guard would let it escape. The line
    catch is broad (any per-line failure drops the line) so this is recovered, not a brick.
    """
    path = tmp_path / "infseq.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "a", "v1")
    with path.open("a", encoding="utf-8") as f:
        f.write('{"seq": Infinity, "episode_id":"ep", "kind":"kv", "key":"b", "payload":{"value":1}}\n')

    restored = AgentMemory(path=path).load()   # distinguishing: an OverflowError would escape a ValueError-only guard
    assert restored.get("a") == "v1"
    assert restored.get("b") is None
    assert restored.load_error == "unreadable_line_2"


def test_load_stops_at_non_kv_non_dict_payload(tmp_path: Path):
    """A NON-kv event whose ``payload`` is a truthy non-dict must be dropped + flagged at load,
    not loaded clean.

    put/append_event ALWAYS construct a dict payload, so a truthy non-dict payload on disk is
    corruption. The kv+key path already trips on ``payload.get(...)`` (see
    test_load_stops_at_non_dict_payload), but a non-kv event (kind != "kv") never touches the kv
    side-effect, so without the load-time ``isinstance(payload, dict)`` guard it would load CLEAN
    (``load_error is None``) with the malformed payload silently in the projection (this store never
    calls ``.get`` on a non-kv payload, so the corruption would go undetected rather than raise
    in-store). This pins that the guard surfaces it up front, for a non-kv kind too.
    """
    path = tmp_path / "nonkvpayload.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "a", "v1")
    with path.open("a", encoding="utf-8") as f:
        # a well-formed JSON line, valid MemoryEvent fields, kind="note" (non-kv), payload a string
        f.write('{"seq":1,"episode_id":"ep","kind":"note","payload":"nope"}\n')

    restored = AgentMemory(path=path).load()   # distinguishing: pre-guard this loaded CLEAN (load_error None)
    assert restored.get("a") == "v1"
    assert len(restored.events()) == 1                 # the corrupt non-kv line is NOT projected
    assert restored.load_error == "unreadable_line_2"  # ...and it is flagged, not silently accepted


def test_load_stops_at_unhashable_key(tmp_path: Path):
    """A kv line whose ``key`` is unhashable (a list) must be dropped + flagged at load, not raise.

    This pins the LOAD-side ``hash(kv[0])`` guard specifically (the write-side guard in _write is a
    separate path — test_write_with_unhashable_key_leaves_memory_and_disk_consistent). Without this test a regression that
    dropped ``hash(kv[0])`` from load() while keeping the write-side guard would stay green, yet a
    file carrying an unhashable-key line could again half-apply / brick on reload.
    """
    path = tmp_path / "unhashload.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "a", "v1")
    with path.open("a", encoding="utf-8") as f:
        # valid JSON + dict payload, but key is a list -> hash(kv[0]) raises TypeError at load
        f.write('{"seq":1,"episode_id":"ep","kind":"kv","key":[1,2],"payload":{"value":9}}\n')

    restored = AgentMemory(path=path).load()   # distinguishing: an unguarded load would raise/half-apply on hash([1,2])
    assert restored.get("a") == "v1"
    assert len(restored.events()) == 1
    assert restored.load_error == "unreadable_line_2"


def test_reload_after_file_removed_does_not_false_clear_load_error(tmp_path: Path):
    """A re-``load()`` of an instance whose file has since disappeared must NOT falsely reset a
    prior "truncated prefix" ``load_error`` to ``None`` while the stale prefix is still in memory.

    Regression pin for the load_error-reset-outside-the-lock bug: ``load`` used to set
    ``self.load_error = None`` BEFORE the ``path.exists()`` early-return, so a re-load after the
    file was removed cleared the flag yet kept the stale (truncated) events — ``load_error is None``
    then lied that the whole file had been read. The reset now happens only once a real read of an
    existing file begins.
    """
    path = tmp_path / "vanish.jsonl"
    mem = AgentMemory(path=path)
    mem.put("ep", "a", "v1")
    with path.open("a", encoding="utf-8") as f:
        f.write('{"seq":1,"kind":"kv","key":"b","payl')   # torn tail

    restored = AgentMemory(path=path).load()
    assert restored.load_error == "unreadable_line_2"      # truncated prefix flagged
    assert len(restored.events()) == 1

    path.unlink()                                          # file disappears out from under it
    restored.load()                                        # re-load: a no-op on the missing path
    # the flag is NOT falsely cleared, and the stale prefix is untouched (so load_error still
    # honestly matches the resident state, rather than claiming a clean full read of a gone file).
    assert restored.load_error == "unreadable_line_2"
    assert len(restored.events()) == 1

    # ...while a FRESH instance loading a never-existent path is still a clean no-op (load_error None).
    fresh = AgentMemory(path=tmp_path / "never.jsonl").load()
    assert fresh.load_error is None
    assert len(fresh.events()) == 0


def test_put_without_load_on_nonempty_file_is_refused(tmp_path):
    """Regression (sim4#5): put() WITHOUT .load() on a non-empty persistence file used to restart
    seq at 0 and silently append a duplicate/overlapping seq ([0,1,2,0]). It must now fail closed
    with UnloadedPersistenceError, leaving the file uncorrupted; .load() first is the sanctioned
    way to append.

    DISCRIMINATION (re-grounded at the iter-#338 adopt-gate, which CORRECTS this docstring's earlier
    claim "(Pre-fix this test FAILS: the put appends seq 0 instead of raising)"): run against
    pre-guard HEAD, this test never reaches that behavioural assertion — the module-level
    ``from keel.memory import ... UnloadedPersistenceError`` raises ImportError, so the battery fails
    at COLLECTION instead. The behavioural claim was therefore grounded SEPARATELY, by a probe that
    imported the pre-guard module directly; it OBSERVED the unloaded put returning seq=0 and on-disk
    seqs ``[0, 1, 2, 0]`` (a duplicate). Both statements are true, but only the probe is evidence
    that the guard changes BEHAVIOUR rather than merely adding a name."""
    path = tmp_path / "mem.jsonl"
    m1 = AgentMemory(path=path)
    m1.put("ep", "a", 1)
    m1.put("ep", "b", 2)
    m1.put("ep", "c", 3)
    on_disk = [json.loads(l)["seq"] for l in path.read_text().splitlines() if l.strip()]
    assert on_disk == [0, 1, 2]
    # NEW store on the SAME non-empty file, no load -> refuse (nothing appended, nothing corrupted)
    m2 = AgentMemory(path=path)
    with pytest.raises(UnloadedPersistenceError):
        m2.put("ep", "d", 4)
    after = [json.loads(l)["seq"] for l in path.read_text().splitlines() if l.strip()]
    assert after == [0, 1, 2]
    # Sanctioned path: load first, then put appends monotonically with unique seqs.
    m3 = AgentMemory(path=path).load()
    assert m3.put("ep", "d", 4).seq == 3
    seqs = [e.seq for e in m3.events()]
    assert seqs == [0, 1, 2, 3]
    assert len(set(seqs)) == len(seqs)


def test_put_on_fresh_or_empty_path_is_allowed(tmp_path):
    """The guard must NOT fire for the legitimate fresh/empty-file or in-memory case.

    SCOPE WARNING: do NOT read the 0-byte sub-case below as "this path is safe". Allowing it is what
    leaves the residual corruption vector that ``load()``'s own comment discloses and that
    :func:`test_empty_file_then_external_writer_still_corrupts_KNOWN_RESIDUAL` pins. The guard keys on
    "the file has bytes I did not write", so a 0-byte file is indistinguishable from a fresh one."""
    path = tmp_path / "fresh.jsonl"
    m = AgentMemory(path=path)  # file does not exist yet
    assert m.put("ep", "a", 1).seq == 0
    assert m.put("ep", "b", 2).seq == 1  # file now non-empty, but this store authored it -> ok
    mem = AgentMemory()  # no path -> never guards
    assert mem.put("ep", "a", 1).seq == 0
    # A pre-existing but EMPTY (0-byte) file: st_size == 0, so the guard's `st_size > 0` conjunct
    # keeps it from firing — there is no on-disk history to clobber. (Regression for that conjunct,
    # previously unexercised: a guard keyed on bare `path.exists()` would WRONGLY refuse here.)
    empty = tmp_path / "empty.jsonl"
    empty.touch()
    assert empty.stat().st_size == 0
    me = AgentMemory(path=empty)
    assert me.put("ep", "a", 1).seq == 0


def test_load_on_missing_path_then_external_history_is_refused(tmp_path):
    """Regression (hardening of sim4#5): a ``load()`` no-op on a path that does NOT yet exist must
    NOT mark the store reconciled — otherwise a file later populated by a second writer is written
    by a store that never replayed it, restarting seq at 0 -> ``[0,1,0]`` corruption. ``load()``
    marks the store loaded ONLY after reconciling with an EXISTING file, so an unloaded reopen whose
    history appears afterwards is still refused.

    PROVENANCE (corrected at the iter-#338 adopt-gate): this docstring previously said load() "used
    to set _loaded=True permanently (it stamped the flag BEFORE the exists-check)". That is NOT true
    of any committed code — pre-guard HEAD has no ``_loaded`` attribute at all
    (``hasattr(AgentMemory(), "_loaded")`` is False there, probe-verified). The flag-before-the-check
    ordering existed only in an intermediate DRAFT of this same uncommitted guard, caught before it
    was ever committed. Stating it as history would send a future reader looking through git for a
    regression that never shipped.

    DISCRIMINATION: as with the sibling test above, against pre-guard HEAD this battery fails at
    COLLECTION (ImportError on ``UnloadedPersistenceError``), not on the behavioural assertion. The
    behaviour was grounded by a direct probe on the pre-guard module, which OBSERVED ``a.put``
    returning seq=0 and on-disk seqs ``[0, 1, 0]``."""
    path = tmp_path / "mem.jsonl"
    a = AgentMemory(path=path)
    a.load()  # no-op: file absent -> store must stay UNLOADED (not reconciled with any history)
    # A second writer populates the file after A's no-op load.
    b = AgentMemory(path=path)
    b.put("ep", "a", 1)
    b.put("ep", "b", 2)
    assert [e.seq for e in b.events()] == [0, 1]
    # A now writes: the file is non-empty and A never reconciled with it -> refuse, no corruption.
    with pytest.raises(UnloadedPersistenceError):
        a.put("ep", "c", 3)
    on_disk = [json.loads(l)["seq"] for l in path.read_text().splitlines() if l.strip()]
    assert on_disk == [0, 1]  # uncorrupted: no duplicate seq appended
    # Sanctioned recovery: A reconciles via load(), then appends monotonically with unique seqs.
    a.load()
    assert a.put("ep", "c", 3).seq == 2
    seqs = [e.seq for e in a.events()]
    assert seqs == [0, 1, 2]
    assert len(set(seqs)) == len(seqs)


def test_empty_file_then_external_writer_still_corrupts_KNOWN_RESIDUAL(tmp_path):
    """PINS A KNOWN, DISCLOSED RESIDUAL — this asserts corruption that the guard does NOT prevent.
    It is a documentation lock, NOT an endorsement of the behaviour.

    ``load()``'s own comment already discloses this limitation in prose ("loading an EXISTING
    empty/blank/all-corrupt file stamps _loaded True with no real history, so a SEPARATE writer that
    fills it afterwards is then unguarded"). Prose drifts; iter-#338's adopt-gate reproduced the hole
    live (an external xAI reviewer independently derived the same sequence) and pins it here so the
    disclosure cannot silently decay into a false "seq duplication is closed" claim.

    Sequence: an EXISTING 0-byte file is ``load()``ed (the replay finds nothing, but the file exists,
    so the store is marked reconciled) -> a SECOND store writes real history -> the first store's next
    ``put`` bypasses the guard (it believes it is reconciled) and restarts seq at 0, appending a
    duplicate.

    IF THIS TEST FAILS with UnloadedPersistenceError, that is GOOD NEWS: someone closed the residual.
    Do not "repair" this test — delete it and update ``load()``'s disclosure + the SCOPE WARNING on
    :func:`test_put_on_fresh_or_empty_path_is_allowed` to match."""
    path = tmp_path / "mem.jsonl"
    path.touch()
    assert path.stat().st_size == 0
    a = AgentMemory(path=path)
    a.load()  # file EXISTS (0 bytes) -> replay finds nothing, yet the store is marked reconciled
    b = AgentMemory(path=path)
    b.put("ep", "a", 1)
    b.put("ep", "b", 2)
    ev = a.put("ep", "c", 3)  # NOT refused: `a` believes it reconciled with this path
    on_disk = [json.loads(l)["seq"] for l in path.read_text().splitlines() if l.strip()]
    assert ev.seq == 0, "residual changed shape — re-derive it before editing this pin"
    assert on_disk == [0, 1, 0], f"residual changed shape: {on_disk}"
    assert len(on_disk) != len(set(on_disk)), "duplicate seq is the corruption being pinned"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
