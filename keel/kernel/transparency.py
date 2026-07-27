"""Transparency log: an audit hash-chain + a Merkle log, composed.

WHY THIS EXISTS
---------------
``keel.kernel.audit.AuditChain`` gives *sequential* integrity: every record commits to the
previous record's hash, so a non-re-chained in-place edit, insert, mid-chain delete, or
reorder breaks keyless ``verify()`` (a tail-truncation / full deletion / re-hashed rewrite
still pass — see ``audit``'s HONEST GUARANTEE). What it cannot give cheaply is the two proofs
an external auditor of a *transparency* log expects:

  * **inclusion proof** — "record X really is in the log", in O(log n), against a small
    published tree head, without handing over the whole log.
  * **consistency proof** — "the newer log is an append-only extension of the older one",
    so a published head can never be silently rewritten.

``keel.kernel.merkle.MerkleLog`` (RFC 6962) provides exactly those. This module *wraps*
(does NOT modify) an ``AuditChain`` and feeds each appended record's hash into a
``MerkleLog`` as a leaf, so a single ``append`` maintains BOTH structures atomically:

    leaf_bytes == bytes.fromhex(audit_record.record_hash)

The audit chain remains the canonical, persistable store; the Merkle tree is a derived
commitment over the same record hashes. Pure stdlib — lives in keel-core.

TRUST NOTE
----------
This composes two *integrity* primitives. To make the tree head externally attestable
(non-repudiable), sign ``tree_head()`` out-of-process — see ``keel.kernel.signing`` for the
detached-checkpoint pattern. That orthogonal step is intentionally left to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from keel.kernel.audit import AuditChain
from keel.kernel.merkle import (
    MerkleLog,
    TreeHead,
    verify_consistency,
    verify_inclusion,
)
from keel.kernel.types import AuditRecord

__all__ = [
    "InclusionProof",
    "TransparencyLog",
    "TransparencyLogLoadError",
]


class TransparencyLogLoadError(Exception):
    """Raised when ``TransparencyLog(path=...)`` cannot fail-closed-load the on-disk chain.

    ``AuditChain.load()`` returns False (not an exception) for an unreadable JSONL or a
    parsed-but-inconsistent hash chain; this wrapper turns that into a hard refusal so a
    caller never gets a silently-empty / partially-loaded ``TransparencyLog`` that would
    ``verify()`` trivially True. The message includes ``AuditChain.load_error``
    (``"unreadable"`` / ``"chain_inconsistent"``) so the failure mode is diagnosable.
    """


def _leaf_bytes(record: AuditRecord) -> bytes:
    """The Merkle leaf input for an audit record: its record_hash as raw bytes.

    ``AuditChain`` stores ``record_hash`` as a 64-char hex digest; the Merkle layer hashes
    raw bytes, so we decode the hex once here. Decoding (rather than feeding the hex string)
    keeps the leaf a faithful 32-byte commitment to the record and makes the leaf<->record
    correspondence unambiguous for an external verifier.
    """
    return bytes.fromhex(record.record_hash)


@dataclass(frozen=True)
class InclusionProof:
    """An auditor-checkable proof that one record sits at ``index`` in a tree of ``size``.

    ``leaf`` is the raw leaf bytes (the record's ``record_hash`` decoded). ``proof`` is the
    RFC 6962 audit path (sibling hashes). ``size`` is the tree size the proof is against;
    the matching root is ``TransparencyLog.tree_head()`` at that size.
    """

    leaf: bytes
    proof: list[bytes]
    index: int
    size: int


class TransparencyLog:
    """An ``AuditChain`` and a ``MerkleLog`` advanced in lock-step.

    The audit chain is wrapped, never modified: ``append`` delegates to it and then mirrors
    the resulting record hash into the Merkle log. A caller may also supply an existing
    chain (e.g. one bound to a JSONL path) to wrap; in that case any records already present
    are back-filled as leaves so the tree reflects the full history.
    """

    def __init__(
        self,
        audit_chain: AuditChain | None = None,
        *,
        path: Path | str | None = None,
    ) -> None:
        if audit_chain is not None and path is not None:
            raise ValueError("pass either an audit_chain or a path, not both")
        self._audit = audit_chain if audit_chain is not None else AuditChain(path)
        # AuditChain.__init__ does NOT read disk — only an explicit .load() does. When the
        # caller handed us path= and we constructed the chain ourselves, we MUST load here
        # (and fail closed on False) so back-fill below sees the real on-disk history; else
        # TransparencyLog(path=existing.jsonl) would wrap an empty chain, len==0, and
        # verify() would trivially pass over a truncated/forged file. Do NOT call .load()
        # on a caller-supplied audit_chain: the caller owns load timing, and an in-memory
        # chain (e.g. tests assigning _records) must not be clobbered by whatever sits at
        # chain.path.
        if audit_chain is None and path is not None:
            if not self._audit.load():
                reason = self._audit.load_error or "unknown"
                raise TransparencyLogLoadError(
                    f"audit file {path} failed to load ({reason}); refusing to construct "
                    "TransparencyLog over an unreadable or inconsistent chain"
                )
        self._merkle = MerkleLog()
        # Back-fill leaves for any records the wrapped chain already holds, preserving order.
        for record in self._audit.records():
            self._merkle.append(_leaf_bytes(record))

    # --- accessors -----------------------------------------------------------
    @property
    def audit_chain(self) -> AuditChain:
        """The wrapped (unmodified) audit chain — canonical, persistable record store."""
        return self._audit

    @property
    def merkle_log(self) -> MerkleLog:
        """The derived Merkle commitment over the record hashes."""
        return self._merkle

    def __len__(self) -> int:
        return len(self._audit)

    def records(self) -> list[AuditRecord]:
        return self._audit.records()

    # --- writing -------------------------------------------------------------
    def append(
        self,
        episode_id: str,
        actor: str,
        action: str,
        payload: dict[str, Any] | None = None,
        timestamp: float | None = None,
    ) -> AuditRecord:
        """Append to BOTH logs atomically.

        Writes the record to the audit chain first (which computes ``record_hash``), then
        appends that hash as the next Merkle leaf. The two stay index-aligned: audit record
        i corresponds to Merkle leaf i.
        """
        record = self._audit.append(episode_id, actor, action, payload, timestamp)
        leaf_index = self._merkle.append(_leaf_bytes(record))
        # Invariant: the chain and tree advance together, one leaf per record.
        assert leaf_index == len(self._audit) - 1
        return record

    # --- tree head -----------------------------------------------------------
    def tree_head(self) -> TreeHead:
        """Current signed-tree-head input: ``TreeHead(size, root_hex)`` over all records."""
        return self._merkle.tree_head()

    def root(self) -> bytes:
        """Raw current Merkle root (over every record hash to date)."""
        return self._merkle.root()

    # --- inclusion -----------------------------------------------------------
    def prove_inclusion(self, index: int) -> tuple[bytes, list[bytes], int]:
        """``(leaf, proof, size)`` for the record at ``index`` — matches MerkleLog's shape.

        ``leaf`` is the raw leaf bytes, ``proof`` the RFC 6962 audit path, ``size`` the
        current tree size. Verify against ``tree_head().root`` with ``verify_inclusion`` or,
        more conveniently, with :meth:`verify_record_included`.
        """
        return self._merkle.prove_inclusion(index)

    def inclusion_proof(self, index: int) -> InclusionProof:
        """Structured form of :meth:`prove_inclusion`."""
        leaf, proof, size = self._merkle.prove_inclusion(index)
        return InclusionProof(leaf=leaf, proof=proof, index=index, size=size)

    def verify_record_included(self, index: int) -> bool:
        """True iff the record at ``index`` has a valid inclusion proof to the current head.

        Independently recomputes the root from the leaf + audit path (it does not just trust
        the stored root), so a tampered leaf or a wrong index is rejected.
        """
        if not 0 <= index < len(self._merkle):
            return False
        leaf, proof, size = self._merkle.prove_inclusion(index)
        return verify_inclusion(leaf, index, size, proof, self._merkle.root())

    # --- consistency ---------------------------------------------------------
    def consistency_proof(self, old_size: int) -> list[bytes]:
        """RFC 6962 proof that the current tree is an append-only extension of ``old_size``.

        ``old_size`` must satisfy ``0 < old_size <= len(self)``. Verify with
        :meth:`verify_consistency_proof` (or ``merkle.verify_consistency``) against the old
        root and the current root.
        """
        return self._merkle.consistency_proof(old_size)

    def verify_consistency_proof(
        self, old_size: int, old_root: bytes, proof: list[bytes]
    ) -> bool:
        """True iff ``proof`` shows the current head is consistent with ``(old_size, old_root)``."""
        return verify_consistency(
            old_size, len(self._merkle), old_root, self._merkle.root(), proof
        )

    # --- whole-log verification ---------------------------------------------
    def verify(self) -> bool:
        """True iff the wrapped audit chain is internally consistent AND its records still
        match the Merkle leaves.

        Two independent conditions:
          1. ``AuditChain.verify()`` — the hash chain's links are intact (no in-place edit);
          2. every record's current hash equals the leaf the tree committed to, and the
             leaf count matches the record count.

        Editing any record changes its ``record_hash``: condition (1) catches it on the
        chain side, and condition (2) catches the now-stale Merkle leaf, so the root moves.
        """
        if not self._audit.verify():
            return False
        records = self._audit.records()
        if len(records) != len(self._merkle):
            return False
        for i, record in enumerate(records):
            leaf, _, _ = self._merkle.prove_inclusion(i)
            if leaf != _leaf_bytes(record):
                return False
        return True
