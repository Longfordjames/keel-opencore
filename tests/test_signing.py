"""Detached checkpoint-signature tests for keel.kernel.signing.

These pin the one property AuditChain.verify() cannot provide on its own: resistance to
a *wholesale rewrite*, where an attacker recomputes the entire hash chain so verify()
passes but cannot reproduce a signature made with an out-of-process key.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from keel.kernel.audit import AuditChain
from keel.kernel.signing import (
    ChainSigner,
    Checkpoint,
    external_verify,
    sign_checkpoint,
    verify_checkpoint,
)

KEY = b"trusted-key-held-out-of-process-32b"
WRONG_KEY = b"attacker-guessed-this-wrong-keyyy!!"


def _chain(*actions: str) -> AuditChain:
    chain = AuditChain()
    for i, action in enumerate(actions):
        chain.append("ep", "C", action, {"i": i})
    return chain


def _persisted_chain(path: Path, *actions: str) -> AuditChain:
    chain = AuditChain(path)
    for i, action in enumerate(actions):
        chain.append("ep", "C", action, {"i": i})
    return chain


# --- happy path --------------------------------------------------------------

def test_valid_chain_and_checkpoint_verifies():
    chain = _chain("a", "b", "c")
    cp = sign_checkpoint(chain, KEY)
    assert isinstance(cp, Checkpoint)
    assert cp.index == 3
    assert cp.tail_hash == chain.tail_hash
    assert verify_checkpoint(chain, cp, KEY)


def test_signer_method_api_matches_functions():
    chain = _chain("a", "b")
    signer = ChainSigner(KEY)
    cp = signer.sign(chain)
    assert signer.verify(chain, cp)
    assert verify_checkpoint(chain, cp, KEY)


def test_empty_chain_signs_and_verifies():
    chain = AuditChain()
    cp = sign_checkpoint(chain, KEY)
    assert cp.index == 0
    assert cp.tail_hash == "0" * 64
    assert verify_checkpoint(chain, cp, KEY)


def test_str_and_bytes_keys_are_equivalent():
    chain = _chain("a", "b")
    cp = sign_checkpoint(chain, "shared-secret")
    assert verify_checkpoint(chain, cp, b"shared-secret")
    assert not verify_checkpoint(chain, cp, b"shared-secre7")


# --- piecemeal tamper, then re-sign with a DIFFERENT key ---------------------

def test_tamper_record_then_resign_with_different_key_fails():
    chain = _chain("a", "b", "c")
    cp = sign_checkpoint(chain, KEY)

    # Attacker edits a record in place. This alone breaks the hash chain...
    chain._records[1].payload["i"] = 999
    assert not chain.verify()
    # ...and therefore fails checkpoint verification under the real key.
    assert not verify_checkpoint(chain, cp, KEY)

    # Attacker re-signs the tampered chain, but only has a DIFFERENT key.
    forged_cp = sign_checkpoint(chain, WRONG_KEY)
    # The forged checkpoint commits to a broken chain, so verify() still fails,
    # and even against the forged checkpoint the real verifier's key rejects it.
    assert not verify_checkpoint(chain, forged_cp, KEY)


def test_checkpoint_signature_forged_with_wrong_key_rejected():
    chain = _chain("a", "b")
    real = sign_checkpoint(chain, KEY)
    forged = sign_checkpoint(chain, WRONG_KEY)
    # Same chain, same index/tail — only the HMAC differs by key.
    assert real.tail_hash == forged.tail_hash
    assert real.signature != forged.signature
    assert verify_checkpoint(chain, real, KEY)
    assert not verify_checkpoint(chain, forged, KEY)


# --- the headline case: WHOLESALE REWRITE -----------------------------------

def test_wholesale_rewrite_passes_hash_verify_but_signature_catches_it():
    chain = _chain("real-1", "real-2", "real-3")
    cp = sign_checkpoint(chain, KEY)  # signed by the trusted (out-of-process) key

    # Attacker fabricates a brand-new chain from scratch. Because append()
    # recomputes prev_hash/record_hash for every record, the forged chain is
    # internally consistent: AuditChain.verify() ALONE is fooled.
    forged = _chain("forged-1", "forged-2", "forged-3")
    assert forged.verify()  # <-- hash chain alone says "fine"

    # But the forged chain has a different tail_hash than the signed checkpoint,
    # so the detached signature catches the substitution.
    assert forged.tail_hash != cp.tail_hash
    assert not verify_checkpoint(forged, cp, KEY)

    # And the attacker cannot mint a matching checkpoint without the key:
    forged_cp = sign_checkpoint(forged, WRONG_KEY)
    assert forged.verify()                      # hash chain: still passes
    assert not verify_checkpoint(forged, forged_cp, KEY)  # signature: rejected


def test_rewrite_preserving_length_still_caught():
    # Even if the rewrite keeps the same number of records (index matches), the
    # content differs so tail_hash differs and the signature rejects it.
    chain = _chain("a", "b", "c")
    cp = sign_checkpoint(chain, KEY)
    forged = _chain("a", "b", "c-EVIL")
    assert forged.verify()
    assert len(forged) == cp.index            # same length
    assert forged.tail_hash != cp.tail_hash   # different content
    assert not verify_checkpoint(forged, cp, KEY)


def test_truncation_detected_by_index_pin():
    chain = _chain("a", "b", "c", "d")
    cp = sign_checkpoint(chain, KEY)
    # Attacker drops the last record. The truncated chain is still internally
    # consistent (it's a valid prefix), but its index/tail no longer match.
    truncated = _chain("a", "b", "c")
    assert truncated.verify()
    assert not verify_checkpoint(truncated, cp, KEY)


# --- external, out-of-process verification ----------------------------------

def test_external_verify_on_disk(tmp_path: Path):
    p = tmp_path / "audit.jsonl"
    chain = _persisted_chain(p, "a", "b", "c")
    cp = sign_checkpoint(chain, KEY)

    # A separate verifier process loads only the JSONL + checkpoint + key.
    assert external_verify(p, KEY, cp)
    assert external_verify(p, KEY, cp.to_dict())  # dict form too


def test_external_verify_rejects_wrong_key(tmp_path: Path):
    p = tmp_path / "audit.jsonl"
    chain = _persisted_chain(p, "a", "b")
    cp = sign_checkpoint(chain, KEY)
    assert not external_verify(p, WRONG_KEY, cp)


def test_external_verify_catches_disk_wholesale_rewrite(tmp_path: Path):
    p = tmp_path / "audit.jsonl"
    chain = _persisted_chain(p, "real-1", "real-2")
    cp = sign_checkpoint(chain, KEY)  # checkpoint kept in a separate trust domain

    # Attacker rewrites the whole JSONL file with a fresh, self-consistent chain
    # (re-derived hashes) signed with the wrong key. A naive AuditChain.load()
    # would verify the hash chain happily.
    forged_on_disk = AuditChain(p_forged := tmp_path / "forged.jsonl")
    forged_on_disk.append("evil-1", "C", "x", {})
    forged_on_disk.append("evil-2", "C", "y", {})
    p.write_text(p_forged.read_text(), encoding="utf-8")

    reloaded = AuditChain(p)
    assert reloaded.load()  # hash chain alone: FOOLED

    # But external_verify against the trusted checkpoint+key rejects the forgery.
    assert not external_verify(p, KEY, cp)


def test_external_verify_missing_file(tmp_path: Path):
    cp = sign_checkpoint(_chain("a"), KEY)
    assert not external_verify(tmp_path / "nope.jsonl", KEY, cp)


def test_external_verify_detects_tampered_checkpoint_ts(tmp_path: Path):
    # The ts is inside the signed payload, so editing it invalidates the HMAC.
    p = tmp_path / "audit.jsonl"
    chain = _persisted_chain(p, "a", "b")
    cp = sign_checkpoint(chain, KEY)
    tampered = Checkpoint(index=cp.index, tail_hash=cp.tail_hash,
                          signature=cp.signature, ts=cp.ts + 1000.0)
    assert not external_verify(p, KEY, tampered)


# --- mechanism guards --------------------------------------------------------

def test_empty_key_rejected():
    with pytest.raises(ValueError):
        ChainSigner(b"")
    with pytest.raises(ValueError):
        ChainSigner("")


def test_chain_signer_repr_masks_the_signing_key():
    # canon Δ6 (key isolation), sibling-close to TokenAuthority: the HMAC signing key must never appear in
    # repr/str/log — a leaked key forges every checkpoint in the TCB.
    signer = ChainSigner(b"SUPERSECRET-checkpoint-key-0123456789")
    assert "SUPERSECRET" not in repr(signer) and "key=***" in repr(signer)
    assert "SUPERSECRET" not in str(signer)


def test_checkpoint_roundtrip_dict():
    cp = sign_checkpoint(_chain("a"), KEY)
    assert Checkpoint.from_dict(cp.to_dict()) == cp


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
