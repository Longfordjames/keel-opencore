"""Detached checkpoint signatures over the audit chain.

WHY THIS EXISTS
---------------
``AuditChain.verify()`` only detects *non-re-chained* tampering: it walks the chain and
checks that each record commits to the previous record's hash. That defends against an
attacker who makes an in-place edit, an insert, a mid-chain delete, or a reorder *without*
re-chaining, because the downstream hashes no longer match. It does NOT catch a
tail-truncation (a valid prefix is itself a valid chain) or a full deletion (the empty
chain verifies vacuously) — those leave no broken link.

It also does NOT defend against a *re-chained rewrite*. An attacker with write access to
the log (or to the in-memory chain) need not rewrite the whole chain: editing one record
and recomputing that record's ``record_hash`` plus every ``prev_hash``/``record_hash``
*downstream* of it (a partial re-chain from the edit point is enough; a full wholesale
fabrication is just the limiting case) yields an internally consistent chain, so
``verify()`` returns ``True`` — the keyless integrity check is blind to any re-chained
forgery because nothing outside the chain pins it down.

The fix is a *detached* signature: a small HMAC-SHA256 tag over a checkpoint
``{index, tail_hash}`` produced with a key the writer does not control. To forge the
chain, an attacker would now also have to forge the HMAC, which is infeasible without
the key. The hash chain proves *internal* consistency; the signed checkpoint proves the
chain is the *same* chain a trusted signer endorsed.

TRUST MODEL — READ THIS
-----------------------
This module provides only the *mechanism*. It is tamper-resistant ONLY if the signing
key lives OUTSIDE the trust domain of the process that writes the audit log:

  * keel-core (this package) ships the HMAC mechanism, nothing more.
  * keel-pro (or the operator) holds the key in a separate trust domain — an env var
    injected by a supervisor, a file readable only by a sidecar, or a KMS/HSM that
    signs on request. The agent process must never be able to read the key.

If the agent process can read the key, it can re-sign its own forgery and this buys you
nothing. Keeping the key out-of-process is the whole point: an external verifier
(``external_verify``) can then attest the log independently of whoever wrote it.

HMAC vs. asymmetric signatures: HMAC requires the verifier to hold the same secret as
the signer. That is fine for the common "trusted operator verifies its own agent" case.
If signer and verifier must be mutually distrusting, swap HMAC for an Ed25519 detached
signature behind the same ``Checkpoint`` shape — the chain logic here is unchanged.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from pathlib import Path

from keel.kernel.audit import AuditChain

__all__ = [
    "Checkpoint",
    "ChainSigner",
    "sign_checkpoint",
    "verify_checkpoint",
    "external_verify",
]

# Domain-separation tag: prevents a checkpoint signature from ever being confused with,
# or replayed as, some other HMAC over the same key (e.g. a token signature).
_CHECKPOINT_DOMAIN = "keel.audit.checkpoint.v1"


def _coerce_key(key: bytes | str) -> bytes:
    return key.encode("utf-8") if isinstance(key, str) else key


@dataclass(frozen=True)
class Checkpoint:
    """A signed commitment to the state of an audit chain at a point in time.

    ``index``     — number of records the chain held when signed (its length). Pinning
                    the length defeats truncation/extension forgeries that happen to
                    reproduce a prior ``tail_hash``.
    ``tail_hash`` — the chain's tail hash at that index (the hash of the last record, or
                    the all-zero genesis hash for an empty chain).
    ``signature`` — HMAC-SHA256 over the canonical (domain, index, tail_hash, ts) tuple.
    ``ts``        — wall-clock time the checkpoint was signed (informational; it is
                    inside the signed payload so it cannot be altered undetected).
    """

    index: int
    tail_hash: str
    signature: str
    ts: float

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "tail_hash": self.tail_hash,
            "signature": self.signature,
            "ts": self.ts,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Checkpoint":
        return cls(
            index=int(data["index"]),
            tail_hash=str(data["tail_hash"]),
            signature=str(data["signature"]),
            ts=float(data["ts"]),
        )


def _checkpoint_mac(key: bytes, index: int, tail_hash: str, ts: float) -> str:
    """Canonical HMAC-SHA256 over a checkpoint's signed fields.

    The message is canonical JSON (sorted keys, fixed domain tag) so signer and verifier
    always serialize identically regardless of dict ordering or float formatting quirks.
    """
    body = json.dumps(
        {
            "domain": _CHECKPOINT_DOMAIN,
            "index": index,
            "tail_hash": tail_hash,
            "ts": ts,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hmac.new(key, body.encode("utf-8"), hashlib.sha256).hexdigest()


class ChainSigner:
    """Signs and verifies detached checkpoints over an audit chain with an HMAC key.

    The key SHOULD originate outside this process (env/file/KMS) — see the module
    docstring. ``ChainSigner`` does not generate or persist a key; refusing to invent one
    is deliberate, so a caller can never accidentally rely on an in-process default.
    """

    def __repr__(self) -> str:
        # NEVER expose the HMAC signing key via repr / str / log / exception traceback (canon Δ6, key
        # isolation): a leaked key forges every checkpoint. ChainSigner holds RAW key bytes (like
        # TokenAuthority._secret), so a default object repr would not leak — but a logged object or an
        # exception frame still could. Show only the non-sensitive shape. Sibling-close to TokenAuthority.
        return "<ChainSigner key=***>"

    def __init__(self, key: bytes | str) -> None:
        key_bytes = _coerce_key(key)
        if not key_bytes:
            raise ValueError("ChainSigner requires a non-empty signing key")
        self._key = key_bytes

    @staticmethod
    def _state(audit_chain: AuditChain) -> tuple[int, str]:
        """The (index, tail_hash) pair a checkpoint commits to.

        ``tail_hash`` is read straight from the chain rather than recomputed, because the
        chain maintains it as each record is appended. The recompute-and-compare happens
        in ``verify_checkpoint``/``external_verify`` via ``AuditChain.verify()``.
        """
        return len(audit_chain), audit_chain.tail_hash

    def sign(self, audit_chain: AuditChain) -> Checkpoint:
        index, tail_hash = self._state(audit_chain)
        ts = time.time()
        sig = _checkpoint_mac(self._key, index, tail_hash, ts)
        return Checkpoint(index=index, tail_hash=tail_hash, signature=sig, ts=ts)

    def verify(self, audit_chain: AuditChain, checkpoint: Checkpoint) -> bool:
        """True iff the chain matches the checkpoint AND the checkpoint's HMAC is valid.

        Three independent conditions must all hold:
          1. the chain's hash links are internally consistent (``AuditChain.verify``);
          2. the chain's current (index, tail_hash) equals what the checkpoint pinned;
          3. the checkpoint signature is a valid HMAC under our key.

        A wholesale rewrite passes (1) but produces a different tail_hash, so it fails (2)
        unless the attacker also forges (3) — which needs the out-of-process key.
        """
        if not audit_chain.verify():
            return False
        index, tail_hash = self._state(audit_chain)
        if index != checkpoint.index or tail_hash != checkpoint.tail_hash:
            return False
        expected = _checkpoint_mac(self._key, checkpoint.index, checkpoint.tail_hash, checkpoint.ts)
        # constant-time compare: never leak how many leading hex digits matched.
        return hmac.compare_digest(expected, checkpoint.signature)


def sign_checkpoint(audit_chain: AuditChain, key: bytes | str) -> Checkpoint:
    """Produce a detached, signed checkpoint over ``audit_chain``'s current tail."""
    return ChainSigner(key).sign(audit_chain)


def verify_checkpoint(audit_chain: AuditChain, checkpoint: Checkpoint, key: bytes | str) -> bool:
    """Verify ``audit_chain`` against ``checkpoint`` using ``key``. See ChainSigner.verify."""
    return ChainSigner(key).verify(audit_chain, checkpoint)


def external_verify(
    audit_jsonl_path: Path | str,
    key: bytes | str,
    checkpoint: Checkpoint | dict,
) -> bool:
    """Independently attest a persisted audit log, free of the process that wrote it.

    Loads the JSONL chain via ``keel.kernel.audit.AuditChain`` (the same canonical
    representation the kernel uses), then requires BOTH:

      * the hash chain loads and internally verifies, and
      * the supplied signed ``checkpoint`` matches the loaded chain under ``key``.

    Because the key is the verifier's (held out-of-process from the writer), a forged log
    — even one whose hash chain is perfectly recomputed — cannot satisfy the signature
    and is rejected here. This is the property ``AuditChain.verify()`` alone cannot give.

    ``checkpoint`` may be a ``Checkpoint`` or its ``to_dict()`` form (e.g. loaded from a
    separate, key-holder-controlled checkpoint file).
    """
    path = Path(audit_jsonl_path)
    if not path.exists():
        return False
    if isinstance(checkpoint, dict):
        checkpoint = Checkpoint.from_dict(checkpoint)

    chain = AuditChain(path)
    # load() returns the chain's own verify() result after reloading from disk.
    if not chain.load():
        return False
    return verify_checkpoint(chain, checkpoint, key)
