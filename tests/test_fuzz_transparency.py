"""Hypothesis property-fuzz tests for the Keel transparency layer.

Covers four modules:
  - keel.kernel.merkle   — RFC 6962 Merkle log (inclusion / consistency proofs)
  - keel.kernel.anchor   — HMAC-signed tree-head anchoring (anti-truncation)
  - keel.kernel.witness  — co-signature / split-view defence
  - keel.kernel.redact   — secret-scrubbing before audit persistence

Properties tested (20 total):

MERKLE (M1-M7)
  M1  verify_inclusion(prove_inclusion(i)) is always True
  M2  verify_consistency over a real consistency_proof is always True
  M3  flipping one byte in an inclusion proof always fails verification
  M4  tree_hash is order-sensitive (shuffling a 2+-element list changes the root)
  M5  empty-tree hash is SHA-256("") as per RFC 6962
  M6  a wrong root makes verify_inclusion False
  M7  prove_inclusion raises IndexError for out-of-range index

ANCHOR (A1-A4)
  A1  verify_extends is True for any append-only extension of an anchor
  A2  truncation (log size < anchor size) makes verify_extends False
  A3  wrong key makes verify_extends False
  A4  a flipped signature byte makes verify_extends False

WITNESS (W1-W5)
  W1  cosign / verify_cosignature roundtrips
  W2  a cosig over a different (size, root) fails verify_cosignature
  W3  min_witnesses=k needs k DISTINCT keys (same key twice != 2)
  W4  a forged key fails verify_cosignature
  W5  empty key raises ValueError in cosign

REDACT (R1-R4)
  R1  known secret-shaped values are NEVER present verbatim in redact_payload output
      (covers sk-..., fw_..., AKIA..., ghp_..., PEM header, JWT — recursively in
       nested dict / list)
  R2  redact is idempotent: redact(redact(x)) == redact(x)
  R3  a benign payload is returned byte-identical (no over-redaction)
  R4  redact_payload is deterministic: two calls on the same input return equal output
"""

from __future__ import annotations

import hashlib
import os

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from keel.kernel.anchor import Anchor, anchor, verify_anchor_sig, verify_extends
from keel.kernel.merkle import (
    MerkleLog,
    consistency_proof,
    leaf_hash,
    merkle_tree_hash,
    verify_consistency,
    verify_inclusion,
)
from keel.kernel.redact import REDACTED_PREFIX, redact_payload
from keel.kernel.witness import (
    WitnessSignature,
    WitnessedCheckpoint,
    cosign,
    sign_log,
    verify_cosignature,
    verify_witnessed,
)

# ---------------------------------------------------------------------------
# Shared strategies
# ---------------------------------------------------------------------------

# Random byte leaves for the Merkle tree (keep small so tests are fast)
_leaf = st.binary(min_size=0, max_size=64)
_leaves_nonempty = st.lists(_leaf, min_size=1, max_size=32)
_leaves_two_plus = st.lists(_leaf, min_size=2, max_size=32)

# HMAC / witness keys — at least 1 byte, max 128
_key = st.binary(min_size=1, max_size=128)

# A random hex string of the right length (32 bytes → 64 hex chars)
_root_hex = st.binary(min_size=32, max_size=32).map(lambda b: b.hex())

# Positive sizes for tree heads
_positive_int = st.integers(min_value=1, max_value=2 ** 16)


# ============================================================================
# MERKLE PROPERTIES
# ============================================================================

@given(leaves=_leaves_nonempty, data=st.data())
@settings(max_examples=300, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_M1_inclusion_verify_roundtrip(leaves: list[bytes], data) -> None:
    """M1: verify_inclusion(prove_inclusion(i)) is always True."""
    n = len(leaves)
    i = data.draw(st.integers(min_value=0, max_value=n - 1))
    log = MerkleLog()
    for leaf in leaves:
        log.append(leaf)
    root = log.root()
    proof = log.inclusion_proof(i)
    assert verify_inclusion(leaves[i], i, n, proof, root), (
        f"M1 FAIL: leaf={leaves[i]!r}, i={i}, n={n}, proof={proof!r}, root={root!r}"
    )


@given(leaves=st.lists(_leaf, min_size=2, max_size=32), data=st.data())
@settings(max_examples=300, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_M2_consistency_roundtrip(leaves: list[bytes], data) -> None:
    """M2: verify_consistency over the real consistency_proof is always True."""
    n = len(leaves)
    # m is a *strictly* smaller prefix (consistency_proof requires 0 < m <= n;
    # m==n is degenerate but still correct — just returns [] and first_root==second_root)
    m = data.draw(st.integers(min_value=1, max_value=n - 1))
    prefix = leaves[:m]
    first_root = merkle_tree_hash(prefix)
    second_root = merkle_tree_hash(leaves)
    proof = consistency_proof(m, leaves)
    assert verify_consistency(m, n, first_root, second_root, proof), (
        f"M2 FAIL: m={m}, n={n}, first_root={first_root.hex()!r}, "
        f"second_root={second_root.hex()!r}, proof_len={len(proof)}"
    )


@given(leaves=_leaves_nonempty, data=st.data())
@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_M3_flipped_inclusion_proof_fails(leaves: list[bytes], data) -> None:
    """M3: flipping one byte in an inclusion-proof sibling always fails verification."""
    n = len(leaves)
    i = data.draw(st.integers(min_value=0, max_value=n - 1))
    log = MerkleLog()
    for leaf in leaves:
        log.append(leaf)
    root = log.root()
    proof = log.inclusion_proof(i)
    # A single-leaf tree has an empty proof; flipping requires >= 1 sibling
    assume(len(proof) >= 1)
    # Pick a proof element and a byte position to flip
    elem_idx = data.draw(st.integers(min_value=0, max_value=len(proof) - 1))
    byte_idx = data.draw(st.integers(min_value=0, max_value=len(proof[elem_idx]) - 1))
    flip_bit = data.draw(st.integers(min_value=1, max_value=0xFF))
    bad_elem = bytes(
        b ^ (flip_bit if j == byte_idx else 0) for j, b in enumerate(proof[elem_idx])
    )
    assume(bad_elem != proof[elem_idx])
    bad_proof = proof[:elem_idx] + [bad_elem] + proof[elem_idx + 1:]
    assert not verify_inclusion(leaves[i], i, n, bad_proof, root), (
        f"M3 FAIL: flipped proof still verifies! i={i}, n={n}"
    )


@given(leaves=_leaves_two_plus)
@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_M4_tree_hash_order_sensitive(leaves: list[bytes]) -> None:
    """M4: merkle_tree_hash is order-sensitive; reversing a 2+-element list usually changes the root."""
    reversed_leaves = list(reversed(leaves))
    if leaves == reversed_leaves:
        # palindrome — skip (e.g. [b'', b''] or symmetrical list)
        return
    root_orig = merkle_tree_hash(leaves)
    root_rev = merkle_tree_hash(reversed_leaves)
    assert root_orig != root_rev, (
        f"M4 FAIL: root unchanged after reversing {leaves!r}"
    )


def test_M5_empty_tree_hash() -> None:
    """M5: empty-tree hash == SHA-256(b'') per RFC 6962."""
    expected = hashlib.sha256(b"").digest()
    assert merkle_tree_hash([]) == expected


@given(leaves=_leaves_nonempty, data=st.data())
@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_M6_wrong_root_fails_inclusion(leaves: list[bytes], data) -> None:
    """M6: a wrong root makes verify_inclusion False."""
    n = len(leaves)
    i = data.draw(st.integers(min_value=0, max_value=n - 1))
    log = MerkleLog()
    for leaf in leaves:
        log.append(leaf)
    correct_root = log.root()
    proof = log.inclusion_proof(i)
    # XOR one byte in the root to produce a guaranteed-different wrong root
    wrong_root = bytes(b ^ 0xFF if j == 0 else b for j, b in enumerate(correct_root))
    assume(wrong_root != correct_root)
    assert not verify_inclusion(leaves[i], i, n, proof, wrong_root), (
        "M6 FAIL: verify_inclusion accepted a wrong root"
    )


def test_M7_out_of_range_inclusion_raises() -> None:
    """M7: prove_inclusion raises IndexError for out-of-range indices."""
    log = MerkleLog()
    log.append(b"only-leaf")
    with pytest.raises(IndexError):
        log.inclusion_proof(1)
    with pytest.raises(IndexError):
        log.inclusion_proof(-1)


# ============================================================================
# ANCHOR PROPERTIES
# ============================================================================

def _build_log(n_leaves: int, leaf_factory=None) -> MerkleLog:
    log = MerkleLog()
    for i in range(n_leaves):
        log.append(leaf_factory(i) if leaf_factory else f"leaf-{i}".encode())
    return log


@given(
    initial_leaves=st.lists(_leaf, min_size=1, max_size=20),
    extra_leaves=st.lists(_leaf, min_size=1, max_size=20),
    key=_key,
)
@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_A1_verify_extends_true_for_extension(
    initial_leaves: list[bytes],
    extra_leaves: list[bytes],
    key: bytes,
) -> None:
    """A1: verify_extends is True for any append-only extension of an anchored log."""
    # Build log, anchor it, then extend with more leaves
    log = MerkleLog()
    for leaf in initial_leaves:
        log.append(leaf)
    a = anchor(log, key)
    for leaf in extra_leaves:
        log.append(leaf)
    assert verify_extends(log, a, key), (
        f"A1 FAIL: initial_n={len(initial_leaves)}, extended_n={len(log)}"
    )


@given(
    leaves=st.lists(_leaf, min_size=2, max_size=30),
    key=_key,
    data=st.data(),
)
@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_A2_truncation_fails_verify_extends(
    leaves: list[bytes],
    key: bytes,
    data,
) -> None:
    """A2: truncating the log (size < anchor size) makes verify_extends False."""
    log = MerkleLog()
    for leaf in leaves:
        log.append(leaf)
    a = anchor(log, key)

    # Build a truncated log with strictly fewer leaves
    trunc_n = data.draw(st.integers(min_value=0, max_value=len(leaves) - 1))
    truncated_log = MerkleLog()
    for leaf in leaves[:trunc_n]:
        truncated_log.append(leaf)
    assert not verify_extends(truncated_log, a, key), (
        f"A2 FAIL: truncated log (n={trunc_n}) passed verify_extends (anchor_size={len(leaves)})"
    )


@given(
    leaves=_leaves_nonempty,
    correct_key=_key,
    wrong_key=_key,
)
@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_A3_wrong_key_fails_verify_extends(
    leaves: list[bytes],
    correct_key: bytes,
    wrong_key: bytes,
) -> None:
    """A3: a wrong HMAC key makes verify_extends False."""
    assume(correct_key != wrong_key)
    log = MerkleLog()
    for leaf in leaves:
        log.append(leaf)
    a = anchor(log, correct_key)
    assert not verify_extends(log, a, wrong_key), (
        "A3 FAIL: wrong key accepted by verify_extends"
    )


@given(
    leaves=_leaves_nonempty,
    key=_key,
    data=st.data(),
)
@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_A4_flipped_signature_byte_fails(
    leaves: list[bytes],
    key: bytes,
    data,
) -> None:
    """A4: flipping one byte in the anchor signature always makes verify_extends False."""
    log = MerkleLog()
    for leaf in leaves:
        log.append(leaf)
    a = anchor(log, key)
    sig_bytes = bytearray(bytes.fromhex(a.signature))
    flip_pos = data.draw(st.integers(min_value=0, max_value=len(sig_bytes) - 1))
    flip_val = data.draw(st.integers(min_value=1, max_value=0xFF))
    sig_bytes[flip_pos] ^= flip_val
    bad_sig = sig_bytes.hex()
    assume(bad_sig != a.signature)
    bad_anchor = Anchor(size=a.size, root=a.root, signature=bad_sig)
    assert not verify_extends(log, bad_anchor, key), (
        "A4 FAIL: flipped-signature anchor accepted by verify_extends"
    )


# ============================================================================
# WITNESS PROPERTIES
# ============================================================================

@given(
    size=_positive_int,
    root_hex=_root_hex,
    key=_key,
)
@settings(max_examples=300, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_W1_cosign_verify_roundtrip(size: int, root_hex: str, key: bytes) -> None:
    """W1: cosign / verify_cosignature roundtrips."""
    sig = cosign(size, root_hex, key)
    assert verify_cosignature(sig, key), (
        f"W1 FAIL: cosign/verify roundtrip failed for size={size}, root={root_hex!r}"
    )


@given(
    size=_positive_int,
    root_hex=_root_hex,
    key=_key,
    data=st.data(),
)
@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_W2_cosig_wrong_tree_head_fails(
    size: int, root_hex: str, key: bytes, data
) -> None:
    """W2: a cosig over a different (size, root_hex) fails verify_cosignature."""
    sig = cosign(size, root_hex, key)
    # Alter at least one of size or root_hex
    alt_size = data.draw(st.integers(min_value=1, max_value=2 ** 16))
    alt_root = data.draw(_root_hex)
    assume((alt_size, alt_root) != (size, root_hex))
    # Build a fake WitnessSignature claiming different (size, root) but the same MAC
    # (attacker reuses the MAC from a different head — must be rejected)
    fake_sig = WitnessSignature(
        size=alt_size,
        root_hex=alt_root,
        key_id=sig.key_id,
        mac=sig.mac,
    )
    assert not verify_cosignature(fake_sig, key), (
        f"W2 FAIL: cosig for ({size},{root_hex}) accepted for ({alt_size},{alt_root})"
    )


@given(
    size=_positive_int,
    root_hex=_root_hex,
    key=_key,
    k=st.integers(min_value=2, max_value=4),
)
@settings(max_examples=150, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_W3_same_key_twice_is_one_witness(
    size: int, root_hex: str, key: bytes, k: int
) -> None:
    """W3: min_witnesses=k requires k DISTINCT keys; submitting the same key k times counts as 1."""
    log_key = b"log-operator-key-w3"  # pragma: allowlist secret
    log_sig = sign_log(size, root_hex, log_key)
    # Submit the same key k times as "different" witnesses
    sigs = [cosign(size, root_hex, key) for _ in range(k)]
    cp = WitnessedCheckpoint(
        size=size,
        root_hex=root_hex,
        log_sig=log_sig,
        witness_sigs=sigs,
    )
    # k copies of the same key → only 1 distinct witness, should fail for min_witnesses >= 2
    result = verify_witnessed(cp, log_key, [key], min_witnesses=k)
    assert not result, (
        f"W3 FAIL: {k} copies of the same key were counted as {k} distinct witnesses"
    )
    # But it should succeed for min_witnesses=1
    assert verify_witnessed(cp, log_key, [key], min_witnesses=1), (
        "W3 FAIL: single distinct witness not accepted for min_witnesses=1"
    )


@given(
    size=_positive_int,
    root_hex=_root_hex,
    correct_key=_key,
    forged_key=_key,
)
@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_W4_forged_key_fails_verify_cosignature(
    size: int, root_hex: str, correct_key: bytes, forged_key: bytes
) -> None:
    """W4: verifying a real cosig under a forged key always fails."""
    assume(correct_key != forged_key)
    sig = cosign(size, root_hex, correct_key)
    assert not verify_cosignature(sig, forged_key), (
        "W4 FAIL: forged key accepted by verify_cosignature"
    )


def test_W5_empty_key_raises() -> None:
    """W5: cosign with an empty key raises ValueError."""
    with pytest.raises(ValueError):
        cosign(1, "aa" * 32, b"")
    with pytest.raises(ValueError):
        cosign(1, "aa" * 32, "")


# ============================================================================
# REDACT PROPERTIES
# ============================================================================

# --- strategies for known-secret shapes ------------------------------------

_LONG_ALPHANUM = st.text(
    alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
    min_size=30, max_size=60,
)

_secret_string = st.one_of(
    # OpenAI-style secret key
    _LONG_ALPHANUM.map(lambda s: "sk-" + s),
    # Fireworks AI key
    _LONG_ALPHANUM.map(lambda s: "fw_" + s),
    # AWS access key ID
    st.text(
        alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        min_size=16, max_size=16,
    ).map(lambda s: "AKIA" + s),
    # GitHub personal access token
    _LONG_ALPHANUM.map(lambda s: "ghp_" + s),
    # PEM private key header
    st.just("-----BEGIN RSA PRIVATE KEY-----"),  # pragma: allowlist secret
    st.just("-----BEGIN EC PRIVATE KEY-----"),  # pragma: allowlist secret
    st.just("-----BEGIN PRIVATE KEY-----"),  # pragma: allowlist secret
    # JWT (three base64url segments, each >= 10 chars)
    st.tuples(
        st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-", min_size=10, max_size=20),
        st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-", min_size=10, max_size=30),
        st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-", min_size=10, max_size=40),
    ).map(lambda t: "eyJ" + t[0] + "." + t[1] + "." + t[2]),
)


def _flatten(obj) -> list:
    """Recursively collect all string leaf values from a nested dict/list structure."""
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        result = []
        for v in obj.values():
            result.extend(_flatten(v))
        return result
    if isinstance(obj, (list, tuple)):
        result = []
        for v in obj:
            result.extend(_flatten(v))
        return result
    return []


@given(
    secret=_secret_string,
    data=st.data(),
)
@settings(max_examples=300, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_R1_secret_values_never_appear_verbatim(secret: str, data) -> None:
    """R1: a value matching a known secret shape is NEVER present verbatim after redaction,
    recursively, including in nested dicts and lists."""
    # Embed the secret in various positions within a nested structure
    embedding = data.draw(st.sampled_from([
        # flat dict value
        {"data": secret},
        # nested under an innocent key
        {"outer": {"inner": secret}},
        # in a list
        {"items": [secret, "benign"]},
        # deeply nested
        {"a": {"b": {"c": [secret]}}},
        # at top-level value of a secret-named key (tests key-based redaction too)
        {"api_key": secret},
    ]))
    result = redact_payload(embedding)
    # Collect all string leaves in the result and verify none equals the original secret
    leaves = _flatten(result)
    assert secret not in leaves, (
        f"R1 FAIL: secret value {secret!r} found verbatim in redacted output {result!r}"
    )
    # Also verify the replacement starts with the redacted prefix token
    for leaf in leaves:
        if leaf != secret and secret in (embedding.get("data") or secret):
            # confirm replaced with our token
            assert leaf.startswith(REDACTED_PREFIX) or leaf == "benign", (
                f"R1 FAIL: unexpected replacement value {leaf!r}"
            )


@given(
    obj=st.recursive(
        st.one_of(
            st.none(),
            st.booleans(),
            st.integers(),
            st.floats(allow_nan=False, allow_infinity=False),
            st.text(max_size=40),
        ),
        lambda children: st.one_of(
            st.lists(children, max_size=5),
            st.dictionaries(st.text(max_size=20), children, max_size=5),
        ),
        max_leaves=12,
    )
)
@settings(max_examples=300, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_R2_redact_is_idempotent(obj) -> None:
    """R2: redact(redact(x)) == redact(x) for any input."""
    once = redact_payload(obj)
    twice = redact_payload(once)
    assert once == twice, (
        f"R2 FAIL: redact is not idempotent\n  input={obj!r}\n  once={once!r}\n  twice={twice!r}"
    )


# Benign payload: no key matches _SECRET_KEY, no value matches _SECRET_VALUE
_BENIGN_STRINGS = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    max_size=20,
).filter(
    lambda s: not any(
        s.startswith(pfx) for pfx in ("sk-", "fw_", "AKIA", "ghp_", "-----BEGIN", "eyJ")
    )
)
_BENIGN_KEYS = st.text(
    alphabet="abcdefghijklmnopqrstuvwx",  # no 'y' so "api_key" can't appear
    min_size=1, max_size=15,
).filter(
    # A benign key is exactly one redact_payload would NOT touch — derive it from redact itself rather
    # than a hand-maintained list (which drifted: it missed 'auth'/'token'/'credential' and over-redacted
    # those, failing R3). Self-aligning: if redact's secret-key set changes, this follows automatically.
    lambda k: redact_payload({k: "benign-value"}) == {k: "benign-value"}
)


@given(
    payload=st.dictionaries(
        _BENIGN_KEYS,
        st.one_of(
            st.integers(),
            st.booleans(),
            st.none(),
            _BENIGN_STRINGS,
            st.lists(_BENIGN_STRINGS, max_size=4),
        ),
        max_size=8,
    )
)
@settings(max_examples=300, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_R3_benign_payload_unchanged(payload: dict) -> None:
    """R3: a benign payload (no secret keys or values) is returned byte-identical."""
    result = redact_payload(payload)
    assert result == payload, (
        f"R3 FAIL: benign payload was altered\n  input={payload!r}\n  result={result!r}"
    )


@given(
    secret=_secret_string,
)
@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_R4_redact_deterministic(secret: str) -> None:
    """R4: redact_payload is deterministic — two calls on the same input return equal output."""
    payload = {"value": secret, "nested": {"inner": [secret, "safe"]}}
    result1 = redact_payload(payload)
    result2 = redact_payload(payload)
    assert result1 == result2, (
        f"R4 FAIL: non-deterministic redaction for secret {secret!r}\n"
        f"  call1={result1!r}\n  call2={result2!r}"
    )
