"""Anchor the audit/Merkle log against silent truncation / rollback (the Schneier-Kelsey gap).

`AuditChain.verify()` only checks internal chain consistency, so a shorter-but-internally-valid
prefix — the most recent records silently deleted — still passes. An **anchor** pins a SIGNED
`(size, root)` Merkle tree head. `verify_extends()` then requires the current log to be an
append-only EXTENSION of the anchor (via an RFC 6962 consistency proof) and rejects any log whose
size < the anchored size. So truncating or rewriting already-anchored history is detectable.

Pure stdlib (HMAC here; the asymmetric Ed25519 variant for cross-trust-domain anchoring lives in
keel.pro.ed25519_signer). The signing key must live outside the log writer's trust domain.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

from keel.kernel.merkle import MerkleLog, verify_consistency

_TAG = b"keel.anchor.v1"


@dataclass
class Anchor:
    size: int
    root: str          # hex Merkle root at `size`
    signature: str     # hex HMAC over (tag | size | root | origin)

    def to_dict(self) -> dict:
        return {"size": self.size, "root": self.root, "signature": self.signature}

    @classmethod
    def from_dict(cls, d: dict) -> "Anchor":
        return cls(int(d["size"]), str(d["root"]), str(d["signature"]))


def _key_bytes(key: str | bytes) -> bytes:
    return key if isinstance(key, bytes) else str(key).encode("utf-8")


def _canon_root(root_hex: str) -> str | None:
    """Canonical lowercase-hex form of a Merkle root, or None if it is not valid hex."""
    try:
        return bytes.fromhex(root_hex).hex()
    except ValueError:
        return None


def _sign(size: int, root_hex: str, key: str | bytes, *, origin: str = "") -> str:
    # size and root must both be FIXED-WIDTH so the concatenation is unambiguous: origin is the
    # only variable-length field, and it is last, so nothing after it could be confused with it.
    # (A prior version encoded size as variable-length decimal text with no delimiter before the
    # 32-byte root, which let a different (size, root, origin) triple hash to the identical byte
    # string -- e.g. size=1/origin="23abc" and size=12/origin="3abc" against a root starting with
    # the byte 0x32 -- so one legitimately-issued signature also authenticated a forged claim.)
    msg = _TAG + size.to_bytes(8, "big") + bytes.fromhex(root_hex) + origin.encode("utf-8")
    return hmac.new(_key_bytes(key), msg, hashlib.sha256).hexdigest()


def anchor(merkle_log: MerkleLog, key: str | bytes, *, origin: str = "") -> Anchor:
    # An empty HMAC key mints a TRIVIALLY-FORGEABLE attestation (`hmac.new(b"", ...)` is a valid MAC
    # anyone can recompute), so refuse it at the library layer — symmetric with signing.ChainSigner,
    # which already raises on an empty key (~/keel_bugs.log #6, verify-triangle). cmd_anchor also
    # guards `if not key`; this closes the class for ANY caller of the kernel primitive, not just the CLI.
    if not _key_bytes(key):
        raise ValueError("anchor requires a non-empty signing key")
    th = merkle_log.tree_head()
    return Anchor(th.size, th.root, _sign(th.size, th.root, key, origin=origin))


def verify_anchor_sig(a: Anchor, key: str | bytes, *, origin: str = "") -> bool:
    # An empty HMAC key can NEVER authenticate an anchor: `hmac.new(b"", ...)` is a valid MAC an attacker
    # can forge out-of-band, so an empty key must fail CLOSED here rather than validate a forged empty-key
    # signature (~/keel_bugs.log #6, verify-triangle 2026-07-16). Symmetric with anchor()'s sign-side
    # refusal and ChainSigner's non-empty requirement; the CLI also guards `not key` for a clean error.
    if not _key_bytes(key):
        return False
    # a.size comes from an untrusted Anchor (e.g. Anchor.from_dict on an attacker-supplied JSON
    # file, or any direct Anchor(...) construction that skips from_dict's int() coercion) and
    # _sign() now encodes it via size.to_bytes(8, "big"), which raises AttributeError for a non-int
    # and OverflowError for a negative or >= 2**64 value -- fail closed here instead of letting
    # either exception propagate.
    if not isinstance(a.size, int) or not (0 <= a.size < 2**64):
        return False
    # Signature MALLEABILITY fix (audit/kill red-team #6): bytes.fromhex() normalizes case/whitespace, so
    # 'AB cd', 'abcd' and 'ABCD' all sign identically — the same signature then validates many root
    # strings, and code that compares the root STRING (not bytes) can be split-viewed. Require the stored
    # root to already BE the canonical lowercase-hex form, so there is exactly one valid representation.
    if a.root != _canon_root(a.root):
        return False
    # FRAMING fix: root must decode to exactly 32 bytes (the sha256 digest length every genuine
    # anchor() call produces). Without this, root is a variable-length field sandwiched between two
    # other fields, so an attacker could shift bytes from origin's front into root's tail (or vice
    # versa) and get an identical _sign() message -- and thus reuse a genuine signature -- for a
    # forged (root, origin) pair. Pinning root's length closes that boundary the same way size's
    # fixed-width encoding above closes the size|root boundary.
    if len(bytes.fromhex(a.root)) != 32:
        return False
    return hmac.compare_digest(a.signature, _sign(a.size, a.root, key, origin=origin))


def verify_extends(
    merkle_log: MerkleLog,
    a: Anchor,
    key: str | bytes,
    *,
    origin: str = "",
) -> bool:
    """True iff `merkle_log` is a signed, append-only extension of anchor `a`.

    Rejects: a forged/altered anchor signature; a log shorter than the anchored size
    (truncation); a log whose anchored prefix root no longer matches (rewrite)."""
    if not verify_anchor_sig(a, key, origin=origin):
        return False
    n = len(merkle_log)
    if n < a.size:                                  # truncation
        return False
    if a.size == 0:
        # A size-0 anchor attests only emptiness — it must not vouch for a non-empty log.
        return n == 0
    if n == a.size:
        return merkle_log.root().hex() == a.root
    proof = merkle_log.consistency_proof(a.size)
    return verify_consistency(a.size, n, bytes.fromhex(a.root), merkle_log.root(), proof)
