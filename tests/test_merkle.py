"""RFC 6962 Merkle transparency-log tests: inclusion + consistency proofs + tamper detection."""

from __future__ import annotations

import pytest

from keel.kernel.merkle import (
    MerkleLog,
    consistency_proof,
    inclusion_proof,
    merkle_tree_hash,
    verify_consistency,
    verify_inclusion,
)


def _leaves(n):
    return [f"record-{i}".encode() for i in range(n)]


def test_empty_and_single():
    import hashlib
    assert merkle_tree_hash([]) == hashlib.sha256(b"").digest()
    one = _leaves(1)
    assert merkle_tree_hash(one) == hashlib.sha256(b"\x00" + one[0]).digest()


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 13])
def test_inclusion_proof_every_leaf_verifies(n):
    leaves = _leaves(n)
    root = merkle_tree_hash(leaves)
    for m in range(n):
        proof = inclusion_proof(m, leaves)
        assert verify_inclusion(leaves[m], m, n, proof, root), f"leaf {m}/{n}"


def test_inclusion_wrong_leaf_fails():
    leaves = _leaves(6)
    root = merkle_tree_hash(leaves)
    proof = inclusion_proof(2, leaves)
    assert verify_inclusion(leaves[2], 2, 6, proof, root)
    assert not verify_inclusion(b"forged", 2, 6, proof, root)        # wrong data
    assert not verify_inclusion(leaves[2], 3, 6, proof, root)         # wrong index


@pytest.mark.parametrize("n", [2, 3, 4, 5, 7, 8, 13])
def test_consistency_proof_all_prefixes(n):
    leaves = _leaves(n)
    second_root = merkle_tree_hash(leaves)
    for m in range(1, n + 1):
        first_root = merkle_tree_hash(leaves[:m])
        proof = consistency_proof(m, leaves)
        assert verify_consistency(m, n, first_root, second_root, proof), f"{m}->{n}"


def test_consistency_detects_rewritten_history():
    leaves = _leaves(8)
    second_root = merkle_tree_hash(leaves)
    first_root = merkle_tree_hash(leaves[:5])
    proof = consistency_proof(5, leaves)
    assert verify_consistency(5, 8, first_root, second_root, proof)
    # a forged "old root" (history rewrite) must not verify as consistent
    forged_first = merkle_tree_hash(_leaves(5)[:4] + [b"tampered"])
    assert not verify_consistency(5, 8, forged_first, second_root, proof)


def test_merkle_log_wrapper():
    log = MerkleLog()
    for i in range(10):
        log.append_str(f"audit-{i}")
    assert len(log) == 10
    th = log.tree_head()
    assert th.size == 10 and len(th.root) == 64
    # external-verifier path
    leaf, proof, size = log.prove_inclusion(6)
    assert verify_inclusion(leaf, 6, size, proof, log.root())


def test_appending_extends_consistently():
    log = MerkleLog()
    for i in range(5):
        log.append_str(f"a{i}")
    old_root = log.root()
    old_size = len(log)
    for i in range(5, 9):
        log.append_str(f"a{i}")
    proof = log.consistency_proof(old_size)
    assert verify_consistency(old_size, len(log), old_root, log.root(), proof)
