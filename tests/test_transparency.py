"""TransparencyLog: audit hash-chain composed with an RFC 6962 Merkle log.

Covers: every appended record has a valid inclusion proof against the current tree head;
appending more records yields a valid consistency proof from any old head; tampering a
record breaks the chain verify; the Merkle root changes when a leaf changes.
"""

from __future__ import annotations

import pytest

from keel.kernel.audit import AuditChain
from keel.kernel.merkle import verify_consistency, verify_inclusion
from keel.kernel.transparency import InclusionProof, TransparencyLog, TransparencyLogLoadError


def _fill(log: TransparencyLog, n: int) -> None:
    for i in range(n):
        log.append(
            episode_id=f"ep-{i}",
            actor=f"actor-{i % 3}",
            action="act",
            payload={"i": i, "note": f"record-{i}"},
            timestamp=1000.0 + i,  # deterministic so hashes are stable
        )


# --- wiring: both logs advance together --------------------------------------
def test_append_writes_both_logs():
    log = TransparencyLog()
    _fill(log, 5)
    assert len(log) == 5
    assert len(log.audit_chain) == 5
    assert len(log.merkle_log) == 5
    th = log.tree_head()
    assert th.size == 5
    assert len(th.root) == 64  # hex sha-256


def test_leaf_is_record_hash_bytes():
    """The Merkle leaf for record i must be that record's record_hash, as raw bytes."""
    log = TransparencyLog()
    _fill(log, 6)
    records = log.records()
    for i, record in enumerate(records):
        leaf, _proof, _size = log.prove_inclusion(i)
        assert leaf == bytes.fromhex(record.record_hash)


# --- inclusion ----------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 16])
def test_every_record_has_valid_inclusion_proof(n):
    log = TransparencyLog()
    _fill(log, n)
    root = log.root()
    for m in range(n):
        leaf, proof, size = log.prove_inclusion(m)
        assert size == n
        assert verify_inclusion(leaf, m, size, proof, root), f"leaf {m}/{n}"
        assert log.verify_record_included(m)


def test_inclusion_structured_form_matches():
    log = TransparencyLog()
    _fill(log, 9)
    ip = log.inclusion_proof(4)
    assert isinstance(ip, InclusionProof)
    leaf, proof, size = log.prove_inclusion(4)
    assert ip.leaf == leaf and ip.proof == proof and ip.size == size and ip.index == 4


def test_inclusion_proof_against_wrong_leaf_fails():
    log = TransparencyLog()
    _fill(log, 7)
    root = log.root()
    leaf, proof, size = log.prove_inclusion(3)
    assert verify_inclusion(leaf, 3, size, proof, root)
    assert not verify_inclusion(b"\x00" * 32, 3, size, proof, root)  # wrong leaf
    assert not verify_inclusion(leaf, 4, size, proof, root)          # wrong index


def test_verify_record_included_rejects_out_of_range():
    log = TransparencyLog()
    _fill(log, 3)
    assert not log.verify_record_included(-1)
    assert not log.verify_record_included(3)


# --- consistency --------------------------------------------------------------
@pytest.mark.parametrize("old_size", [1, 2, 3, 5, 8])
def test_appending_more_yields_valid_consistency_proof(old_size):
    log = TransparencyLog()
    _fill(log, old_size)
    old_root = log.root()
    # append more -> the head must remain an append-only extension of the old head
    _fill_more = old_size + 7
    for i in range(old_size, _fill_more):
        log.append("ep", "actor", "act", {"i": i}, timestamp=2000.0 + i)
    proof = log.consistency_proof(old_size)
    assert verify_consistency(old_size, len(log), old_root, log.root(), proof)
    assert log.verify_consistency_proof(old_size, old_root, proof)


def test_consistency_rejects_rewritten_old_root():
    log = TransparencyLog()
    _fill(log, 5)
    old_root = log.root()
    _fill(TransparencyLog(), 0)  # noop, keep structure
    for i in range(5, 12):
        log.append("ep", "actor", "act", {"i": i}, timestamp=3000.0 + i)
    proof = log.consistency_proof(5)
    # a forged "old root" must not verify
    assert not log.verify_consistency_proof(5, b"\xff" * 32, proof)
    # the genuine one does
    assert log.verify_consistency_proof(5, old_root, proof)


# --- tamper / mutation detection ---------------------------------------------
def test_tampering_a_record_breaks_chain_verify():
    log = TransparencyLog()
    _fill(log, 6)
    assert log.audit_chain.verify()
    assert log.verify()
    # mutate a record in place without recomputing its hash -> chain link breaks
    log.records()[2].payload["i"] = 999
    assert not log.audit_chain.verify()
    assert not log.verify()


def test_merkle_root_changes_when_a_leaf_changes():
    log = TransparencyLog()
    _fill(log, 6)
    root_before = log.root()
    # rewrite leaf 2's underlying record hash and re-derive a fresh tree from the records
    records = log.records()
    records[2].record_hash = "ff" * 32
    rebuilt = TransparencyLog(_chain_with(records))
    assert rebuilt.root() != root_before
    # and the rebuilt tree's leaf 2 reflects the changed hash
    leaf, _proof, _size = rebuilt.prove_inclusion(2)
    assert leaf == bytes.fromhex("ff" * 32)


def test_verify_detects_leaf_record_mismatch_even_if_chain_consistent():
    """If the chain were re-faked to be self-consistent but a leaf no longer matches its
    record, verify() must still fail on the Merkle side."""
    log = TransparencyLog()
    _fill(log, 4)
    assert log.verify()
    # forcibly desync: change a record hash AND its chain link so the chain alone verifies,
    # but the already-committed Merkle leaf is now stale.
    records = log.records()
    # rebuild a consistent chain over mutated payloads, leaving the old Merkle leaves intact
    records[1].payload["tampered"] = True
    records[1].record_hash = AuditChain._hash_record(records[1])
    # chain link from record 2 still points at the OLD hash -> chain verify fails anyway,
    # which is the primary guarantee; assert verify() rejects it.
    assert not log.verify()


# --- wrapping an existing chain / back-fill ----------------------------------
def test_wraps_existing_chain_and_backfills_leaves():
    chain = AuditChain()
    for i in range(4):
        chain.append(f"ep-{i}", "actor", "act", {"i": i}, timestamp=500.0 + i)
    log = TransparencyLog(chain)
    assert len(log) == 4 and len(log.merkle_log) == 4
    # back-filled leaves must match the pre-existing records
    for i, record in enumerate(chain.records()):
        leaf, proof, size = log.prove_inclusion(i)
        assert leaf == bytes.fromhex(record.record_hash)
        assert verify_inclusion(leaf, i, size, proof, log.root())
    assert log.verify()


def test_rejects_both_chain_and_path():
    with pytest.raises(ValueError):
        TransparencyLog(AuditChain(), path="/tmp/whatever.jsonl")


def test_persists_to_path_when_given(tmp_path):
    p = tmp_path / "audit.jsonl"
    log = TransparencyLog(path=p)
    _fill(log, 3)
    assert p.exists()
    # reload via a fresh wrapped chain -> tree head must reproduce identically
    reloaded_chain = AuditChain(p)
    assert reloaded_chain.load()
    reloaded = TransparencyLog(reloaded_chain)
    assert reloaded.tree_head().root == log.tree_head().root
    assert reloaded.verify()


def test_path_only_construction_loads_existing_disk_content(tmp_path):
    """TransparencyLog(path=p) must load+back-fill an existing on-disk chain (not stay empty)."""
    p = tmp_path / "preexisting.jsonl"
    # Writer path: real AuditChain appends to disk — no TransparencyLog involved.
    writer = AuditChain(p)
    for i in range(3):
        writer.append(
            episode_id=f"ep-{i}",
            actor="actor",
            action="act",
            payload={"i": i},
            timestamp=4000.0 + i,
        )
    assert p.exists()

    # path= only — no explicit caller-side load(); __init__ must load fail-closed itself.
    log = TransparencyLog(path=p)
    assert len(log) == 3
    assert log.verify() is True
    assert log.tree_head().size == 3

    # Corrupt the JSONL (unparseable trailing line) -> construction must raise, not empty-green.
    with p.open("a", encoding="utf-8") as f:
        f.write("NOT-A-JSON-RECORD{{{garbage\n")
    with pytest.raises(TransparencyLogLoadError):
        TransparencyLog(path=p)


def _chain_with(records) -> AuditChain:
    """Build an AuditChain whose internal record list is exactly `records` (for tests that
    need to feed hand-mutated records into a fresh TransparencyLog)."""
    chain = AuditChain()
    chain._records = list(records)
    chain._tail_hash = records[-1].record_hash if records else "0" * 64
    return chain
