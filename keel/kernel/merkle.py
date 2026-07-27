"""RFC 6962-style Merkle transparency log over the audit records.

The hash chain (audit.py) proves *sequential* integrity: edit any record in place (without
re-chaining) and keyless verify() fails (a tail-truncation / full deletion / re-hash pass — audit.py).
A Merkle log adds the two properties a real transparency log needs:

  - **inclusion proof**: prove a specific record is in the log, in O(log n), without revealing
    the whole log (an auditor can check one action against a published tree head).
  - **consistency proof**: prove the log only ever *appended* — that a newer tree head is a
    superset of an older one, so history was never rewritten.

A **signed tree head** (root, size) committed by an out-of-process key (keel.kernel.signing /
keel.pro Ed25519) then makes the whole log externally verifiable. Pure stdlib (hashlib), so this
lives in keel-core. Algorithms follow RFC 6962 §2.1 (domain-separated leaf 0x00 / node 0x01).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


def _sha(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def leaf_hash(data: bytes) -> bytes:
    return _sha(b"\x00" + data)


def node_hash(left: bytes, right: bytes) -> bytes:
    return _sha(b"\x01" + left + right)


def _k(n: int) -> int:
    """Largest power of two strictly less than n (n >= 2)."""
    k = 1
    while k * 2 < n:
        k *= 2
    return k


def merkle_tree_hash(leaves: list[bytes]) -> bytes:
    """RFC 6962 MTH over a list of leaf *inputs* (bytes)."""
    n = len(leaves)
    if n == 0:
        return _sha(b"")
    if n == 1:
        return leaf_hash(leaves[0])
    k = _k(n)
    return node_hash(merkle_tree_hash(leaves[:k]), merkle_tree_hash(leaves[k:]))


def inclusion_proof(m: int, leaves: list[bytes]) -> list[bytes]:
    """Audit path for the leaf at index m in a tree of len(leaves) leaves (RFC 6962 PATH)."""
    n = len(leaves)
    if not 0 <= m < n:
        raise IndexError(f"leaf index {m} out of range for {n} leaves")
    if n == 1:
        return []
    k = _k(n)
    if m < k:
        return inclusion_proof(m, leaves[:k]) + [merkle_tree_hash(leaves[k:])]
    return inclusion_proof(m - k, leaves[k:]) + [merkle_tree_hash(leaves[:k])]


def _inclusion_proof_size(m: int, n: int) -> int:
    """The EXACT number of nodes on the RFC-6962 audit path for leaf m in a tree of n leaves."""
    if not 0 <= m < n:
        return -1
    if n == 1:
        return 0
    k = _k(n)
    return 1 + (_inclusion_proof_size(m, k) if m < k else _inclusion_proof_size(m - k, n - k))


def verify_inclusion(leaf_data: bytes, m: int, n: int, proof: list[bytes], root: bytes) -> bool:
    """Recompute the root from leaf m (RFC 6962 §2.1.1) and compare.

    The proof length is BOUND to (m, n): a proof of any other length is rejected up front (audit/kill
    red-team #5). Without this, a short/over-long proof that happens to recompute to the same root could
    validate a leaf at a forged position or claimed tree size. The CALLER must still pass the (n, root)
    from the SIGNED tree head, never attacker-supplied values, so a size-1 claim cannot reuse a larger
    tree's signed root."""
    if not 0 <= m < n:
        return False
    if len(proof) != _inclusion_proof_size(m, n):
        return False
    fn, sn = m, n - 1
    r = leaf_hash(leaf_data)
    for p in proof:
        if fn == sn or (fn % 2 == 1):
            r = node_hash(p, r)
            if fn % 2 == 0:
                while fn != 0 and fn % 2 == 0:
                    fn >>= 1
                    sn >>= 1
        else:
            r = node_hash(r, p)
        fn >>= 1
        sn >>= 1
    return fn == 0 and r == root


def consistency_proof(m: int, leaves: list[bytes]) -> list[bytes]:
    """Prove the size-n tree is consistent with its size-m prefix (RFC 6962 PROOF)."""
    n = len(leaves)
    if m == 0 or m > n:
        raise ValueError("require 0 < m <= n")
    if m == n:
        return []
    return _subproof(m, leaves, True)


def _subproof(m: int, leaves: list[bytes], b: bool) -> list[bytes]:
    n = len(leaves)
    if m == n:
        return [] if b else [merkle_tree_hash(leaves)]
    k = _k(n)
    if m <= k:
        return _subproof(m, leaves[:k], b) + [merkle_tree_hash(leaves[k:])]
    return _subproof(m - k, leaves[k:], False) + [merkle_tree_hash(leaves[:k])]


def verify_consistency(m: int, n: int, first_root: bytes, second_root: bytes,
                       proof: list[bytes]) -> bool:
    """RFC 6962 §2.1.2 consistency verification."""
    if m > n:
        return False
    if m == n:
        return first_root == second_root and proof == []
    if m == 0:
        # an empty tree is vacuously a prefix of any tree — but a WELL-FORMED m=0 claim must carry
        # the canonical empty-tree root, else it is malformed (don't accept an arbitrary first_root).
        return first_root == merkle_tree_hash([])
    p = list(proof)
    # if m is an exact power of two the first node is the old root (implicit), RFC prepends it
    if m & (m - 1) == 0:
        p = [first_root] + p
    if not p:
        return False
    fn, sn = m - 1, n - 1
    while fn % 2 == 1:
        fn >>= 1
        sn >>= 1
    fr = sr = p[0]
    for c in p[1:]:
        if sn == 0:
            return False
        if fn % 2 == 1 or fn == sn:
            fr = node_hash(c, fr)
            sr = node_hash(c, sr)
            if fn % 2 == 0:
                while fn != 0 and fn % 2 == 0:
                    fn >>= 1
                    sn >>= 1
        else:
            sr = node_hash(sr, c)
        fn >>= 1
        sn >>= 1
    return fn == 0 and fr == first_root and sr == second_root


@dataclass
class TreeHead:
    size: int
    root: str          # hex

    def to_dict(self) -> dict:
        return {"size": self.size, "root": self.root}


class MerkleLog:
    """Append-only Merkle log. Leaves are the bytes you append (e.g. an audit record's hash)."""

    def __init__(self) -> None:
        self._leaves: list[bytes] = []

    def append(self, data: bytes) -> int:
        self._leaves.append(data)
        return len(self._leaves) - 1

    def append_str(self, s: str) -> int:
        return self.append(s.encode("utf-8"))

    def __len__(self) -> int:
        return len(self._leaves)

    def root(self) -> bytes:
        return merkle_tree_hash(self._leaves)

    def tree_head(self) -> TreeHead:
        return TreeHead(size=len(self._leaves), root=self.root().hex())

    def inclusion_proof(self, m: int) -> list[bytes]:
        return inclusion_proof(m, self._leaves)

    def consistency_proof(self, m: int) -> list[bytes]:
        return consistency_proof(m, self._leaves)

    def prove_inclusion(self, m: int) -> tuple[bytes, list[bytes], int]:
        """Convenience: (leaf_data, proof, size) for an external verifier."""
        return self._leaves[m], self.inclusion_proof(m), len(self._leaves)
