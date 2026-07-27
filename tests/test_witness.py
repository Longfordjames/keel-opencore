"""Tests for keel.kernel.witness — split-view defeat via witness co-signatures.

Verifies:
 - a single witness cosign verifies correctly
 - a cosign over a DIFFERENT root fails
 - min_witnesses=2 requires two distinct witnesses
 - a forged witness key fails
 - the same key submitted twice does NOT count as 2 distinct witnesses
 - WitnessedCheckpoint round-trips through to_dict/from_dict
 - verify_cosignature returns False (not exception) for invalid sigs
 - empty key is rejected by cosign()
 - min_witnesses=0 passes with only a valid log signature (no witnesses needed)
 - a valid log sig + witnesses over mismatched (size, root) don't count

References: RFC 9162 §7 (CT gossip / split-view), Rekor witnessing,
  C2SP tlog-witness spec, and keel.kernel.witness module docstring.
"""

from __future__ import annotations

import warnings

import pytest

from keel.kernel.merkle import MerkleLog
from keel.kernel.witness import (
    Witness,
    WitnessLogState,
    WitnessSignature,
    WitnessedCheckpoint,
    checkpoint_hash,
    cosign,
    cosign_checked,
    sign_log,
    verify_cosignature,
    verify_witnessed,
)

# ---------------------------------------------------------------------------
# Test keys
# ---------------------------------------------------------------------------

LOG_KEY = b"log-operator-key-out-of-process!!"
WITNESS_KEY_A = b"witness-alice-key-0000000000000000"
WITNESS_KEY_B = b"witness-bob-key-111111111111111111"
WITNESS_KEY_C = b"witness-carol-key-222222222222222222"
WRONG_KEY = b"not-the-right-key-xxxxxxxxxxxxxxxx"

SAMPLE_SIZE = 42
SAMPLE_ROOT = "a" * 64        # 64 hex chars — a fake but format-correct Merkle root
OTHER_ROOT  = "b" * 64        # a DIFFERENT root (simulates a split-view attempt)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_checkpoint(
    size: int = SAMPLE_SIZE,
    root: str = SAMPLE_ROOT,
    *,
    extra_sigs: list[WitnessSignature] | None = None,
) -> WitnessedCheckpoint:
    log_sig = sign_log(size, root, LOG_KEY)
    return WitnessedCheckpoint(
        size=size,
        root_hex=root,
        log_sig=log_sig,
        witness_sigs=list(extra_sigs or []),
    )


# ---------------------------------------------------------------------------
# cosign / verify_cosignature basics
# ---------------------------------------------------------------------------

class TestCosign:
    def test_happy_path_single_witness(self):
        """A single witness cosign verifies successfully."""
        sig = cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A)
        assert sig.size == SAMPLE_SIZE
        assert sig.root_hex == SAMPLE_ROOT
        assert isinstance(sig.key_id, str) and len(sig.key_id) == 16
        assert verify_cosignature(sig, WITNESS_KEY_A)

    def test_cosign_over_different_root_fails(self):
        """A cosign over a DIFFERENT root must NOT verify against the original root."""
        sig_bad_root = cosign(SAMPLE_SIZE, OTHER_ROOT, WITNESS_KEY_A)
        # Manually repoint sig at the original root — verify_cosignature must reject it.
        sig_tampered = WitnessSignature(
            size=SAMPLE_SIZE,
            root_hex=SAMPLE_ROOT,   # ← swapped to original root
            key_id=sig_bad_root.key_id,
            mac=sig_bad_root.mac,   # ← mac is still over OTHER_ROOT
        )
        assert not verify_cosignature(sig_tampered, WITNESS_KEY_A)

    def test_forged_key_fails(self):
        """A witness co-signature verified with the wrong key must fail."""
        sig = cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A)
        assert not verify_cosignature(sig, WRONG_KEY)

    def test_str_and_bytes_keys_equivalent(self):
        sig = cosign(SAMPLE_SIZE, SAMPLE_ROOT, "some-str-key")
        assert verify_cosignature(sig, b"some-str-key")

    def test_tampered_mac_fails(self):
        sig = cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A)
        bad_sig = WitnessSignature(
            size=sig.size,
            root_hex=sig.root_hex,
            key_id=sig.key_id,
            mac="0" * 64,  # zeroed-out MAC
        )
        assert not verify_cosignature(bad_sig, WITNESS_KEY_A)

    def test_tampered_size_fails(self):
        sig = cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A)
        bad_sig = WitnessSignature(
            size=sig.size + 1,     # size tampered
            root_hex=sig.root_hex,
            key_id=sig.key_id,
            mac=sig.mac,
        )
        assert not verify_cosignature(bad_sig, WITNESS_KEY_A)

    def test_empty_key_rejected(self):
        with pytest.raises(ValueError, match="non-empty"):
            cosign(SAMPLE_SIZE, SAMPLE_ROOT, b"")

    def test_verify_cosignature_empty_key_returns_false(self):
        sig = cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A)
        assert not verify_cosignature(sig, b"")

    def test_distinct_keys_produce_distinct_key_ids(self):
        sig_a = cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A)
        sig_b = cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_B)
        assert sig_a.key_id != sig_b.key_id

    def test_same_key_produces_same_key_id(self):
        sig1 = cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A)
        sig2 = cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A)
        assert sig1.key_id == sig2.key_id

    def test_witness_sig_roundtrip(self):
        sig = cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A)
        restored = WitnessSignature.from_dict(sig.to_dict())
        assert restored == sig
        assert verify_cosignature(restored, WITNESS_KEY_A)


def test_cosign_direct_call_emits_runtime_warning():
    with pytest.warns(UserWarning, match="unchecked witness primitive.*cosign_checked"):
        sig = cosign(16, "a" * 64, b"testkey")
    assert sig.size == 16


def test_cosign_checked_does_not_emit_warning():
    state = WitnessLogState()
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        cosign_checked(state, "", 16, "a" * 64, b"testkey")
    assert recorded == []


# ---------------------------------------------------------------------------
# verify_witnessed
# ---------------------------------------------------------------------------

class TestVerifyWitnessed:
    def test_single_witness_verifies(self):
        """Happy path: log sig valid + 1 witness co-sig satisfies min_witnesses=1."""
        cp = _make_checkpoint()
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A))
        assert verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=1)

    def test_no_witnesses_fails_min_1(self):
        """min_witnesses=1 with zero witness sigs must fail."""
        cp = _make_checkpoint()
        assert not verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=1)

    def test_min_witnesses_zero_only_log_sig_needed(self):
        """min_witnesses=0 succeeds with just a valid log sig and no witness sigs."""
        cp = _make_checkpoint()
        assert verify_witnessed(cp, LOG_KEY, [], min_witnesses=0)

    def test_invalid_log_sig_fails_regardless_of_witnesses(self):
        """A bad log signature must cause verify_witnessed to fail even with valid witnesses."""
        cp = _make_checkpoint()
        cp.log_sig = "deadbeef" * 8       # corrupt the log signature
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A))
        assert not verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=1)

    def test_wrong_log_key_fails(self):
        """A log signature verified with the wrong key must fail."""
        cp = _make_checkpoint()
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A))
        assert not verify_witnessed(cp, WRONG_KEY, [WITNESS_KEY_A], min_witnesses=1)

    def test_min_witnesses_2_needs_two_distinct(self):
        """min_witnesses=2 requires two distinct co-sigs (distinct key_ids)."""
        cp = _make_checkpoint()
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A))
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_B))
        assert verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A, WITNESS_KEY_B], min_witnesses=2)

    def test_min_witnesses_2_only_one_distinct_fails(self):
        """min_witnesses=2 with only one valid witness co-sig must fail."""
        cp = _make_checkpoint()
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A))
        # Only one witness key is trusted; WITNESS_KEY_B is not in the trusted set.
        assert not verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=2)

    def test_same_key_twice_counts_as_one_distinct_witness(self):
        """Submitting the same witness key twice must NOT count as 2 distinct witnesses."""
        cp = _make_checkpoint()
        # Same key submitted twice → same key_id → only 1 distinct witness.
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A))
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A))
        # min_witnesses=1 should pass...
        assert verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=1)
        # ...but min_witnesses=2 must fail.
        assert not verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=2)

    def test_forged_witness_key_not_counted(self):
        """A witness co-sig from a key NOT in the trusted witness_keys list must be ignored."""
        cp = _make_checkpoint()
        # WRONG_KEY is not in the trusted witness set.
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WRONG_KEY))
        assert not verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=1)

    def test_witness_over_different_root_not_counted(self):
        """A witness co-sig over OTHER_ROOT must not satisfy a checkpoint at SAMPLE_ROOT."""
        cp = _make_checkpoint(size=SAMPLE_SIZE, root=SAMPLE_ROOT)
        # Witness co-signed a DIFFERENT root (split-view scenario from the witness's POV).
        wrong_root_sig = cosign(SAMPLE_SIZE, OTHER_ROOT, WITNESS_KEY_A)
        # Repoint the sig's stored root to SAMPLE_ROOT to try to trick the verifier.
        # (In practice the attacker might send a raw WitnessSignature with wrong root.)
        cp.witness_sigs.append(
            WitnessSignature(
                size=wrong_root_sig.size,
                root_hex=SAMPLE_ROOT,   # lie about root; mac still covers OTHER_ROOT
                key_id=wrong_root_sig.key_id,
                mac=wrong_root_sig.mac,
            )
        )
        assert not verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=1)

    def test_witness_over_different_size_not_counted(self):
        """A witness co-sig with a mismatched size field is not counted."""
        cp = _make_checkpoint(size=SAMPLE_SIZE, root=SAMPLE_ROOT)
        mismatched_size_sig = cosign(SAMPLE_SIZE + 1, SAMPLE_ROOT, WITNESS_KEY_A)
        cp.witness_sigs.append(mismatched_size_sig)
        # The sig's size != checkpoint.size, so it must be rejected.
        assert not verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=1)

    def test_three_witnesses_min_2_passes(self):
        """Three valid distinct witnesses satisfies min_witnesses=2."""
        cp = _make_checkpoint()
        cp.witness_sigs.extend([
            cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A),
            cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_B),
            cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_C),
        ])
        assert verify_witnessed(
            cp, LOG_KEY,
            [WITNESS_KEY_A, WITNESS_KEY_B, WITNESS_KEY_C],
            min_witnesses=2,
        )

    def test_untrusted_keys_mixed_with_trusted(self):
        """Only sigs from keys in the trusted witness_keys list are counted."""
        cp = _make_checkpoint()
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A))
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WRONG_KEY))  # not trusted
        # One trusted sig → min_witnesses=1 passes.
        assert verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=1)
        # Still only one trusted sig → min_witnesses=2 fails.
        assert not verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=2)


# ---------------------------------------------------------------------------
# WitnessedCheckpoint serialisation
# ---------------------------------------------------------------------------

class TestWitnessedCheckpointSerde:
    def test_roundtrip_no_witnesses(self):
        cp = _make_checkpoint()
        restored = WitnessedCheckpoint.from_dict(cp.to_dict())
        assert restored.size == cp.size
        assert restored.root_hex == cp.root_hex
        assert restored.log_sig == cp.log_sig
        assert restored.witness_sigs == []

    def test_roundtrip_with_witnesses(self):
        cp = _make_checkpoint()
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A))
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_B))
        restored = WitnessedCheckpoint.from_dict(cp.to_dict())
        assert restored.size == cp.size
        assert restored.root_hex == cp.root_hex
        assert restored.log_sig == cp.log_sig
        assert len(restored.witness_sigs) == 2
        # Co-signatures still verify after round-trip.
        assert verify_cosignature(restored.witness_sigs[0], WITNESS_KEY_A)
        assert verify_cosignature(restored.witness_sigs[1], WITNESS_KEY_B)

    def test_verify_witnessed_after_roundtrip(self):
        cp = _make_checkpoint()
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A))
        cp.witness_sigs.append(cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_B))
        restored = WitnessedCheckpoint.from_dict(cp.to_dict())
        assert verify_witnessed(
            restored, LOG_KEY, [WITNESS_KEY_A, WITNESS_KEY_B], min_witnesses=2
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_verify_witnessed_respects_prev_ratchet_with_cosign_checked_is_fixed():
    """钉死 red-team #8: cosign_checked 扩展签名的 prev 棘轮须被 verify_witnessed 认可（非恒 prev=""）。

    修复前 FAIL/ERROR：WitnessedCheckpoint 无 prev 字段(TypeError)，或扩展副签
    verify_cosignature(..., prev=prev)==True 而 verify_witnessed==False（硬编码 prev=""）。
    """
    from keel.kernel.witness import (
        Witness, WitnessedCheckpoint, checkpoint_hash, cosign, sign_log,
        verify_cosignature, verify_witnessed,
    )
    from keel.kernel.merkle import MerkleLog
    log = MerkleLog()
    log.append(b"leaf-a")
    log.append(b"leaf-b")
    origin = "https://repro08.example/log"
    log_key = b"repro08-log-operator-key!!!!"
    wk = b"repro08-independent-witness!!"
    w = Witness(genesis=True)
    size1 = len(log); root1 = log.root().hex()
    w.cosign_checked(origin, size1, root1, wk, prev="")
    log.append(b"leaf-c")
    prev = checkpoint_hash(origin, size1, root1, prev="")
    size2 = len(log); root2 = log.root().hex()
    wsig2 = w.cosign_checked(origin, size2, root2, wk, prev=prev, consistency=log)
    log_sig2 = sign_log(size2, root2, log_key, origin=origin, prev=prev)
    assert verify_cosignature(wsig2, wk, origin=origin, prev=prev)
    cp = WitnessedCheckpoint(size=size2, root_hex=root2, log_sig=log_sig2, witness_sigs=[wsig2], prev=prev)
    assert verify_witnessed(cp, log_key, [wk], min_witnesses=1, origin=origin)
    # genesis（prev=""）仍正确
    g_sig = sign_log(size1, root1, log_key, origin=origin, prev="")
    g_ws = cosign(size1, root1, wk, origin=origin, prev="")
    gcp = WitnessedCheckpoint(size=size1, root_hex=root1, log_sig=g_sig, witness_sigs=[g_ws], prev="")
    assert verify_witnessed(gcp, log_key, [wk], min_witnesses=1, origin=origin)


def test_cosign_checked_rejects_origin_rebinding_after_empty_origin():
    """Empty first origin must still bind: a later different origin raises mismatch.

    Regression: truthiness of ``state.origin`` used to skip the guard forever after
    the first cosign with ``origin=""``, silently allowing rebinding to another log.
    """
    w = Witness(genesis=True)
    root = "a" * 64
    w.cosign_checked("", 10, root, b"key", prev="")
    prev_hash = w.state.last_checkpoint_hash
    with pytest.raises(ValueError, match="origin mismatch"):
        w.cosign_checked("attacker-log-B", 10, root, b"key", prev=prev_hash)


def test_cosign_checked_allows_consistent_empty_origin():
    """Same empty origin on a second equal-size cosign must still succeed."""
    w = Witness(genesis=True)
    root = "a" * 64
    w.cosign_checked("", 10, root, b"key", prev="")
    prev_hash = w.state.last_checkpoint_hash
    w.cosign_checked("", 10, root, b"key", prev=prev_hash)
    assert w.state.origin == ""
    assert w.state.origin_bound is True


def test_cosign_checked_rejects_origin_rebinding_after_nonempty_origin():
    """Non-empty first origin still rejects a different second origin (sanity)."""
    w = Witness(genesis=True)
    root = "a" * 64
    w.cosign_checked("log-A", 10, root, b"key", prev="")
    prev_hash = w.state.last_checkpoint_hash
    with pytest.raises(ValueError, match="origin mismatch"):
        w.cosign_checked("log-B", 10, root, b"key", prev=prev_hash)


def test_cosign_checked_rejects_rebind_on_prebound_state():
    """A state pre-constructed with a nonempty ``origin`` locks it in immediately.

    Regression (found by triangle review of the empty-origin fix): the first cut of
    ``origin_bound`` inference only looked at ``last_checkpoint_hash``, so
    ``WitnessLogState(origin="intended-log")`` -- an established construction idiom
    used throughout this test suite -- was NOT considered bound and its very first
    ``cosign_checked`` call would silently accept a different, attacker-controlled
    origin instead of raising. ``__post_init__`` must also treat a nonempty ``origin``
    at construction time as already-bound.
    """
    state = WitnessLogState(origin="intended-log")
    w = Witness(state=state)
    with pytest.raises(ValueError, match="origin mismatch"):
        w.cosign_checked("attacker-log", 10, "a" * 64, b"key", prev="")


def test_witness_bare_construction_requires_genesis():
    """Constructing Witness() with no arguments must raise immediately (restart-amnesia)."""
    with pytest.raises(ValueError, match="genesis"):
        Witness()


def test_witness_genesis_true_allows_first_cosign():
    """Witness(genesis=True) can co-sign a genesis head like the old default."""
    log = MerkleLog()
    log.append(b"genesis-leaf")
    w = Witness(genesis=True)
    size = len(log)
    root = log.root().hex()
    w.cosign_checked("https://example.com/log", size, root, WITNESS_KEY_A, prev="")
    assert w.state.last_size == size


def test_witness_explicit_blank_state_needs_no_genesis():
    """An explicitly-passed blank WitnessLogState succeeds without genesis=True."""
    w = Witness(WitnessLogState())
    assert w.state.last_size == 0


def test_witness_provided_state_ignores_genesis_flag():
    """When a non-blank state is given, genesis=True is ignored and state is kept."""
    some_state = WitnessLogState(
        origin="o",
        last_size=3,
        last_root="deadbeef" * 8,
        last_checkpoint_hash="abc123",
    )
    w = Witness(state=some_state, genesis=True)
    assert w.state.last_size == 3


def test_restart_then_fork_attack_blocked_by_genesis_guard():
    """Restart-then-fork attack: both restart paths reject the fork, for different reasons.

    A witness that co-signs a genesis head and then *correctly* persists+reloads its
    state across a restart (the discipline this guard exists to force) still rejects a
    subsequent equal-size fork via cosign_checked's own consistency checks -- persistence
    alone does not weaken the split-view defence. The *vulnerable* bare-restart path
    (a fresh Witness() with no state) never even reaches cosign_checked: it is refused
    at construction time, before the fork could be co-signed at all.
    """
    log = MerkleLog()
    log.append(b"leaf-1")
    log.append(b"leaf-2")
    origin = "https://restart-fork.example/log"
    w = Witness(genesis=True)
    w.cosign_checked(origin, len(log), log.root().hex(), WITNESS_KEY_A, prev="")

    # Simulate a process restart that correctly persisted and reloaded state
    # (a fresh WitnessLogState object with the same field values, standing in for a
    # deserialised copy loaded from disk) rather than starting blank.
    recovered_state = WitnessLogState(
        origin=w.state.origin,
        last_size=w.state.last_size,
        last_root=w.state.last_root,
        last_checkpoint_hash=w.state.last_checkpoint_hash,
    )
    w_after_restart = Witness(state=recovered_state)

    forked = MerkleLog()
    forked.append(b"fork-1")
    forked.append(b"fork-2")
    assert len(forked) == len(log)
    assert forked.root().hex() != log.root().hex()

    with pytest.raises(ValueError, match="fork"):
        w_after_restart.cosign_checked(
            origin,
            len(forked),
            forked.root().hex(),
            WITNESS_KEY_A,
            prev=recovered_state.last_checkpoint_hash,
        )

    # The vulnerable bare-restart path is refused before it could ever reach this check.
    with pytest.raises(ValueError, match="genesis"):
        Witness()


def test_restart_then_origin_rebind_blocked_by_inferred_origin_bound():
    """Restored state omitting origin_bound still rejects origin rebind after restart.

    Persistence formats that predate ``origin_bound`` only store the original four
    scalars. ``WitnessLogState.__post_init__`` must infer ``origin_bound=True`` from
    a nonempty ``last_checkpoint_hash`` so restart does not reopen a one-call
    origin-rebind window.
    """
    log = MerkleLog()
    log.append(b"leaf-1")
    origin = "https://origin-a.example/log"
    w = Witness(genesis=True)
    size = len(log)
    root = log.root().hex()
    w.cosign_checked(origin, size, root, WITNESS_KEY_A, prev="")

    # Restore with only the four original scalars (omit origin_bound), as an
    # old-format persisted JSON caller would.
    recovered_state = WitnessLogState(
        origin=w.state.origin,
        last_size=w.state.last_size,
        last_root=w.state.last_root,
        last_checkpoint_hash=w.state.last_checkpoint_hash,
    )
    assert recovered_state.origin_bound is True
    w_after_restart = Witness(state=recovered_state)

    with pytest.raises(ValueError, match="origin mismatch"):
        w_after_restart.cosign_checked(
            "https://attacker-origin.example/log",
            size,
            root,
            WITNESS_KEY_A,
            prev=recovered_state.last_checkpoint_hash,
        )


def test_fresh_witness_log_state_origin_bound_remains_false():
    """A never-used WitnessLogState must not auto-bind origin."""
    assert WitnessLogState().origin_bound is False


def test_restart_then_empty_origin_rebind_blocked_by_inferred_origin_bound():
    """Old-format restore of an *empty*-origin-bound state still rejects rebind.

    Triangle nit (both Grok and Gemini independently flagged this gap): the existing
    restart-inference regression test above only exercises a nonempty first origin.
    The original vulnerability was specifically about ``origin=""``, so the
    ``last_checkpoint_hash``-only inference branch needs its own empty-origin coverage.
    """
    w = Witness(genesis=True)
    root = "a" * 64
    w.cosign_checked("", 10, root, b"key", prev="")

    recovered_state = WitnessLogState(
        origin=w.state.origin,
        last_size=w.state.last_size,
        last_root=w.state.last_root,
        last_checkpoint_hash=w.state.last_checkpoint_hash,
    )
    assert recovered_state.origin_bound is True
    w_after_restart = Witness(state=recovered_state)

    with pytest.raises(ValueError, match="origin mismatch"):
        w_after_restart.cosign_checked(
            "attacker-log", 10, root, b"key", prev=recovered_state.last_checkpoint_hash
        )


def test_explicit_origin_bound_false_is_overridden_by_nonempty_origin():
    """Passing ``origin_bound=False`` explicitly cannot resurrect the rebind window.

    Triangle nit (both Grok and Gemini independently flagged this gap): a bool
    dataclass field cannot distinguish "not set" from "explicitly False", so
    ``__post_init__`` must force ``origin_bound=True`` whenever ``origin`` or
    ``last_checkpoint_hash`` is nonempty, regardless of what was passed for
    ``origin_bound`` itself -- a persisted/constructed state can't zero the flag
    to reopen the one-call rebind window.
    """
    state = WitnessLogState(origin="intended-log", origin_bound=False)
    assert state.origin_bound is True
    w = Witness(state=state)
    with pytest.raises(ValueError, match="origin mismatch"):
        w.cosign_checked("attacker-log", 10, "a" * 64, b"key", prev="")


def test_stateless_cosign_unaffected_by_genesis_guard():
    """Module-level cosign/verify_cosignature/verify_witnessed need no genesis arg."""
    sig = cosign(SAMPLE_SIZE, SAMPLE_ROOT, WITNESS_KEY_A)
    assert verify_cosignature(sig, WITNESS_KEY_A)
    cp = _make_checkpoint()
    cp.witness_sigs.append(sig)
    assert verify_witnessed(cp, LOG_KEY, [WITNESS_KEY_A], min_witnesses=1)
    # checkpoint_hash remains usable without any Witness / genesis involvement
    assert isinstance(checkpoint_hash("o", SAMPLE_SIZE, SAMPLE_ROOT, prev=""), str)
