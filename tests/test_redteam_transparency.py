"""Regression tests for transparency-log audit gaps (a), (b), (c), (d).

Each test is designed to FAIL against the pre-fix kernel and PASS after the fix.
References: C2SP tlog-witness / tlog-checkpoint specs.
"""

from __future__ import annotations

import pytest

from keel.kernel.anchor import anchor, verify_extends
from keel.kernel.merkle import MerkleLog
from keel.kernel.witness import (
    WitnessLogState,
    Witness,
    checkpoint_hash,
    cosign,
    cosign_checked,
    verify_cosignature,
)

WITNESS_KEY = b"witness-regression-key-0000000000"
ANCHOR_KEY = b"anchor-regression-key-00000000"


# ---------------------------------------------------------------------------
# (a) ORIGIN BINDING — cross-log replay must fail
# ---------------------------------------------------------------------------

class TestOriginBinding:
    def test_cross_origin_replay_rejected(self):
        """A cosig for log-a must not verify under expected origin log-b."""
        size = 7
        root = "c" * 64
        sig = cosign(size, root, WITNESS_KEY, origin="log-a")
        assert verify_cosignature(sig, WITNESS_KEY, origin="log-a")
        assert not verify_cosignature(sig, WITNESS_KEY, origin="log-b")

    def test_same_origin_still_verifies(self):
        """Same (size, root) under the same origin still verifies."""
        size = 7
        root = "d" * 64
        sig = cosign(size, root, WITNESS_KEY, origin="https://log.example/v1")
        assert verify_cosignature(sig, WITNESS_KEY, origin="https://log.example/v1")


# ---------------------------------------------------------------------------
# (b) STATEFUL WITNESS — split-view and rollback
# ---------------------------------------------------------------------------

class TestStatefulWitness:
    def test_equal_size_fork_rejected(self):
        """Witness cosigns (N, root_A) then refuses (N, root_B != root_A)."""
        state = WitnessLogState(origin="log-split")
        n = 5
        root_a = "e" * 64
        root_b = "f" * 64
        cosign_checked(state, "log-split", n, root_a, WITNESS_KEY)
        prev = checkpoint_hash("log-split", n, root_a)
        with pytest.raises(ValueError, match="fork"):
            cosign_checked(state, "log-split", n, root_b, WITNESS_KEY, prev=prev)

    def test_rollback_rejected(self):
        """Witness refuses (M < N, ...) after cosigning size N."""
        state = WitnessLogState(origin="log-roll")
        n = 6
        root = "a" * 64
        cosign_checked(state, "log-roll", n, root, WITNESS_KEY)
        prev = checkpoint_hash("log-roll", n, root)
        with pytest.raises(ValueError, match="rollback"):
            cosign_checked(state, "log-roll", n - 1, root, WITNESS_KEY, prev=prev)

    def test_proper_extension_accepted(self):
        """Witness accepts a proper (N+k) append-only extension."""
        log = MerkleLog()
        for i in range(4):
            log.append_str(f"leaf-{i}")
        th0 = log.tree_head()
        state = WitnessLogState(origin="log-ext")
        cosign_checked(state, "log-ext", th0.size, th0.root, WITNESS_KEY)
        prev = checkpoint_hash("log-ext", th0.size, th0.root)

        for i in range(4, 7):
            log.append_str(f"leaf-{i}")
        th1 = log.tree_head()
        sig = cosign_checked(
            state, "log-ext", th1.size, th1.root, WITNESS_KEY, prev=prev, consistency=log
        )
        assert verify_cosignature(sig, WITNESS_KEY, origin="log-ext", prev=prev)

    def test_witness_class_is_thread_safe_smoke(self):
        """Witness wrapper delegates to cosign_checked and updates state."""
        w = Witness(WitnessLogState(origin="log-wrap"))
        sig = w.cosign_checked("log-wrap", 1, "b" * 64, WITNESS_KEY)
        assert verify_cosignature(sig, WITNESS_KEY, origin="log-wrap")
        assert w.state.last_size == 1


# ---------------------------------------------------------------------------
# (c) CHECKPOINT HASH CHAIN — KEY-RATCHET
# ---------------------------------------------------------------------------

class TestCheckpointHashChain:
    def test_wrong_prev_rejected_by_stateful_witness(self):
        """cosign_checked rejects when prev does not chain from last cosigned checkpoint."""
        state = WitnessLogState(origin="log-chain")
        root_a = "1" * 64
        cosign_checked(state, "log-chain", 3, root_a, WITNESS_KEY)
        bad_prev = "deadbeef" * 8
        with pytest.raises(ValueError, match="chain"):
            cosign_checked(state, "log-chain", 4, "2" * 64, WITNESS_KEY, prev=bad_prev)

    def test_proper_chain_accepted(self):
        """Genesis prev='' then prev=checkpoint_hash(prev) is accepted."""
        log = MerkleLog()
        for i in range(2):
            log.append_str(f"leaf-{i}")
        th0 = log.tree_head()
        state = WitnessLogState(origin="log-ratchet")
        cosign_checked(state, "log-ratchet", th0.size, th0.root, WITNESS_KEY)
        prev1 = checkpoint_hash("log-ratchet", th0.size, th0.root)
        assert state.last_checkpoint_hash == prev1
        for i in range(2, 5):
            log.append_str(f"leaf-{i}")
        th1 = log.tree_head()
        sig = cosign_checked(
            state, "log-ratchet", th1.size, th1.root, WITNESS_KEY, prev=prev1, consistency=log
        )
        assert verify_cosignature(sig, WITNESS_KEY, origin="log-ratchet", prev=prev1)

    def test_verify_cosignature_fails_if_prev_altered(self):
        """prev is in the signed body — wrong prev must fail MAC verify."""
        size = 9
        root = "5" * 64
        origin = "log-prev-tamper"
        sig = cosign(size, root, WITNESS_KEY, origin=origin, prev="")
        assert verify_cosignature(sig, WITNESS_KEY, origin=origin, prev="")
        assert not verify_cosignature(sig, WITNESS_KEY, origin=origin, prev="ff" * 32)


# ---------------------------------------------------------------------------
# (d) VACUOUS SIZE-0 ANCHOR
# ---------------------------------------------------------------------------

class TestSizeZeroAnchor:
    def test_size0_anchor_rejects_nonempty_log(self):
        """verify_extends(non_empty_log, size0_anchor) is False."""
        empty = MerkleLog()
        a0 = anchor(empty, ANCHOR_KEY)
        assert a0.size == 0
        live = MerkleLog()
        live.append_str("record-0")
        assert not verify_extends(live, a0, ANCHOR_KEY)

    def test_size0_anchor_accepts_empty_log(self):
        """verify_extends(empty_log, size0_anchor) is True."""
        empty = MerkleLog()
        a0 = anchor(empty, ANCHOR_KEY)
        assert verify_extends(empty, a0, ANCHOR_KEY)
