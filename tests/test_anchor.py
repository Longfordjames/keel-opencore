"""Merkle wired into the Kernel + anchor-based truncation/rollback detection."""

from __future__ import annotations

import copy

from keel.kernel import Kernel
from keel.kernel.anchor import Anchor, _sign, anchor, verify_anchor_sig, verify_extends
from keel.kernel.merkle import MerkleLog, verify_inclusion


# --- Kernel <-> Merkle wiring -------------------------------------------------

def test_kernel_records_feed_merkle():
    k = Kernel()
    for i in range(6):
        k.record("ep", "W", "act", {"i": i})
    th = k.tree_head()
    assert th.size == len(k.audit)            # one leaf per audit record
    leaf, proof, size = k.prove_inclusion(3)
    assert verify_inclusion(leaf, 3, size, proof, k.merkle.root())


# --- anchor: append-only extension verifies ----------------------------------

def test_extension_verifies():
    log = MerkleLog()
    for i in range(5):
        log.append_str(f"r{i}")
    a = anchor(log, key="operator-key")
    for i in range(5, 9):                     # append more (append-only)
        log.append_str(f"r{i}")
    assert verify_extends(log, a, "operator-key")


def test_truncation_rejected():
    log = MerkleLog()
    for i in range(8):
        log.append_str(f"r{i}")
    a = anchor(log, key="k")                  # anchor at size 8
    truncated = MerkleLog()
    for i in range(5):                        # a shorter prefix (records 5..7 deleted)
        truncated.append_str(f"r{i}")
    assert not verify_extends(truncated, a, "k")   # size 5 < anchored 8 -> rejected


def test_rewrite_rejected():
    log = MerkleLog()
    for i in range(8):
        log.append_str(f"r{i}")
    a = anchor(log, key="k")
    rewritten = MerkleLog()
    for i in range(8):
        rewritten.append_str("TAMPERED" if i == 2 else f"r{i}")
    for i in range(8, 12):
        rewritten.append_str(f"r{i}")
    # same size+ but the anchored prefix root differs -> consistency proof fails
    assert not verify_extends(rewritten, a, "k")


def test_wrong_key_rejected():
    log = MerkleLog()
    log.append_str("a")
    a = anchor(log, key="real")
    assert not verify_extends(log, a, "forged")


def test_anchor_serialization_roundtrip():
    log = MerkleLog()
    log.append_str("x")
    a = anchor(log, key="k")
    assert Anchor.from_dict(copy.deepcopy(a.to_dict())) == a


# --- HMAC message-framing: no delimiter-free concatenation ambiguity --------
#
# _sign() concatenates size | root | origin with no delimiter/length prefix. size was a
# variable-length decimal string and origin is a variable-length trailing string, so two
# different (size, root, origin) triples could produce the IDENTICAL byte string fed to
# HMAC -- meaning one legitimately-issued signature would also authenticate a forged
# Anchor claiming a different size/root/origin. Fix: size is now a fixed-width 8-byte
# big-endian integer and root is required to decode to exactly 32 bytes (the sha256
# digest length _canon_root doesn't itself enforce) -- with both non-trailing fields
# fixed-width, the only variable-length field (origin) is last, so no boundary is ambiguous.

def test_size_origin_concatenation_collision_rejected():
    # Pre-fix: str(1)+"23abc" == str(12)+"3abc" once concatenated after a root that starts
    # with the byte 0x32 ('2'), so a signature issued for (size=1, origin="23abc") also
    # verified for a forged (size=12, origin="3abc") claim against the same root.
    key = "test-key-123"
    root_hex = "32" * 32  # 32 bytes, every byte 0x32 ('2')
    sig_for_size_1 = _sign(1, root_hex, key, origin="23abc")
    forged = Anchor(size=12, root=root_hex, signature=sig_for_size_1)
    assert verify_anchor_sig(forged, key, origin="3abc") is False


def test_root_origin_boundary_shift_rejected():
    # Even with size fixed-width, an unvalidated variable-length root would still let an
    # attacker move bytes from origin's front into root's tail: a genuine sig for
    # (root, origin="prod") also signs (root+b"p", origin="rod") if root's length isn't
    # pinned to exactly 32 bytes.
    log = MerkleLog()
    log.append_str("a")
    key = "k"
    origin = "prod"
    a = anchor(log, key=key, origin=origin)
    forged_root = (bytes.fromhex(a.root) + origin[0].encode("utf-8")).hex()
    forged = Anchor(a.size, forged_root, a.signature)
    assert len(bytes.fromhex(forged.root)) == 33
    assert verify_anchor_sig(forged, key, origin=origin[1:]) is False


def test_negative_size_fails_closed_not_exception():
    a = Anchor(size=-1, root="ab" * 32, signature="00" * 32)
    assert verify_anchor_sig(a, "k") is False


def test_oversized_size_fails_closed_not_exception():
    a = Anchor(size=2**64, root="ab" * 32, signature="00" * 32)
    assert verify_anchor_sig(a, "k") is False


def test_non_int_size_fails_closed_not_exception():
    # Anchor.from_dict always int()-coerces size, but verify_anchor_sig is a public function --
    # a directly-constructed Anchor(size=3.5, ...) must fail closed, not raise AttributeError out
    # of size.to_bytes(8, "big") inside _sign().
    a = Anchor(size=3.5, root="ab" * 32, signature="00" * 32)
    assert verify_anchor_sig(a, "k") is False


def test_extension_still_verifies_with_fixed_width_framing():
    # Negative control: the framing change doesn't break the legitimate round trip.
    log = MerkleLog()
    for i in range(5):
        log.append_str(f"r{i}")
    a = anchor(log, key="operator-key")
    for i in range(5, 9):
        log.append_str(f"r{i}")
    assert verify_extends(log, a, "operator-key")
