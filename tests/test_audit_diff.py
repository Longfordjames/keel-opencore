"""Tests for keel.observe.audit_diff."""

from __future__ import annotations

import pytest

from keel.kernel.kernel import Kernel
from keel.observe.audit_diff import AuditDiff, audit_diff, old_tail_hash


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def make_kernel():
    return Kernel()


# ---------------------------------------------------------------------------
# old_tail_hash
# ---------------------------------------------------------------------------

def test_old_tail_hash_empty():
    assert old_tail_hash([]) == "0" * 64


def test_old_tail_hash_non_empty():
    k = make_kernel()
    k.record("ep1", "actor", "token_issued")
    records = k.audit.records()
    assert old_tail_hash(records) == records[-1].record_hash


# ---------------------------------------------------------------------------
# basic extension scenario
# ---------------------------------------------------------------------------

def test_chain_extended():
    k = make_kernel()
    k.record("ep1", "actor", "token_issued")
    k.record("ep1", "actor", "token_issued")
    old_records = k.audit.records()

    k.record("ep1", "actor", "token_issued")
    k.record("ep1", "actor", "token_issued")
    new_records = k.audit.records()

    diff = audit_diff(old_records, new_records)

    assert len(diff.added) == 2
    assert diff.removed == []
    assert diff.chain_extended is True
    assert diff.chain_broken is False
    assert diff.old_size == 2
    assert diff.new_size == 4
    assert diff.delta_size == 2


# ---------------------------------------------------------------------------
# empty old scenario
# ---------------------------------------------------------------------------

def test_empty_old():
    k = make_kernel()
    k.record("ep1", "actor", "token_issued")
    k.record("ep1", "actor", "token_issued")
    new_records = k.audit.records()

    diff = audit_diff([], new_records)

    assert diff.added == new_records
    assert diff.removed == []
    assert diff.chain_extended is False   # old is empty
    assert diff.chain_broken is False
    assert diff.old_size == 0
    assert diff.new_size == 2


# ---------------------------------------------------------------------------
# head-dropped / tail-retained: a legitimate continuation, NOT chain_broken
# (the real chain_broken scenario is covered by test_chain_broken_tail_removed below)
# ---------------------------------------------------------------------------

def test_head_dropped_but_tail_continuation_intact_is_not_flagged_chain_broken():
    """2026-07-18 test-health audit: the ORIGINAL test_chain_broken() built exactly this
    scenario (head dropped, tail retained, new record legitimately continuing from the
    retained tail), then its own in-code reasoning conceded chain_extended comes out True
    here (not the chain_broken=True the test name promised) — and it ended in a bare `pass`
    with NO assertion at all, passing vacuously. Renamed + fixed with the CORRECT (honest)
    assertions rather than abandoned: this scenario legitimately extends the chain (the
    algorithm only checks the OLD TAIL, never full internal history — see audit_diff.py's
    docstring comment on chain_extended/chain_broken), so it is NOT flagged as chain_broken.
    The real, distinctly-different chain_broken scenario (tail dropped, unrelated
    continuation) is covered separately by test_chain_broken_tail_removed below.

    WORTH DOCUMENTING (this test's actual point): dropping only the HEAD of old, with a
    legitimate tail-forward continuation, is INVISIBLE to chain_extended/chain_broken —
    a caller checking ONLY those two booleans would miss this history-pruning tamper
    entirely. It IS visible in diff.removed, which any caller relying on this diff for
    tamper detection MUST also check, not just chain_broken.
    """
    k = make_kernel()
    k.record("ep1", "actor", "token_issued")
    k.record("ep1", "actor", "token_issued")
    k.record("ep1", "actor", "token_issued")
    old_records = k.audit.records()  # [r0, r1, r2]; old tail = r2

    k.record("ep1", "actor", "token_issued")
    full_new = k.audit.records()  # [r0, r1, r2, r3]; r3.prev_hash == r2.record_hash

    # Simulate a tampered new snapshot: drop old_records[0] (the HEAD), keep the rest.
    tampered_new = full_new[1:]  # r1, r2, r3 present; r0 absent

    diff = audit_diff(old_records, tampered_new)

    # r0 (head) is missing from tampered_new -> visible in removed.
    assert any(r.record_hash == old_records[0].record_hash for r in diff.removed)
    # r3 (the new record) is in added.
    assert any(r.record_hash == full_new[3].record_hash for r in diff.added)
    # r3.prev_hash == old tail (r2).record_hash -> a LEGITIMATE continuation from the
    # retained tail, so chain_extended IS True here (this is the honest result, not a bug).
    assert diff.chain_extended is True
    # Because chain_extended is True, chain_broken is False BY DEFINITION (see audit_diff.py:
    # chain_broken requires `not chain_extended`) -- even though history was pruned (r0 lost).
    assert diff.chain_broken is False


def test_chain_broken_tail_removed():
    """Tail of old is missing in new, but some old records remain — chain_broken."""
    k = make_kernel()
    k.record("ep1", "actor", "token_issued")
    k.record("ep1", "actor", "token_issued")
    k.record("ep1", "actor", "token_issued")
    old_records = k.audit.records()  # [r0, r1, r2]; old tail = r2

    # Build a tampered new: keep r0 and r1, drop r2, add a fresh record from a new kernel
    k2 = make_kernel()
    k2.record("ep1", "actor", "token_issued")
    new_extra = k2.audit.records()  # brand-new chain, unrelated prev_hash

    tampered_new = old_records[:2] + new_extra  # r0, r1 present; r2 absent; new extra added

    diff = audit_diff(old_records, tampered_new)

    # r2 removed, new_extra[0] added
    assert any(r.record_hash == old_records[2].record_hash for r in diff.removed)
    assert any(r.record_hash == new_extra[0].record_hash for r in diff.added)
    # chain not extended (new_extra[0].prev_hash != r2.record_hash)
    assert diff.chain_extended is False
    # old records r0, r1 are still present → chain_broken
    assert diff.chain_broken is True


# ---------------------------------------------------------------------------
# action_delta
# ---------------------------------------------------------------------------

def test_action_delta():
    k = make_kernel()
    k.record("ep1", "actor", "token_issued")
    k.record("ep1", "actor", "token_issued")
    old_records = k.audit.records()

    k.record("ep1", "actor", "token_issued")
    k.record("ep1", "actor", "token_issued")
    new_records = k.audit.records()

    diff = audit_diff(old_records, new_records)

    # 2 token_issued records added, 0 removed
    assert diff.action_delta.get("token_issued") == 2


def test_action_delta_mixed():
    k = make_kernel()
    k.record("ep1", "actor", "alpha")
    k.record("ep1", "actor", "beta")
    old_records = k.audit.records()

    # new snapshot: alpha record gone, two gamma records added
    k2 = make_kernel()
    k2.record("ep1", "actor", "beta")
    k2.record("ep1", "actor", "gamma")
    k2.record("ep1", "actor", "gamma")
    new_records = k2.audit.records()

    diff = audit_diff(old_records, new_records)

    # alpha removed (-1), gamma added (+2), beta count unchanged (0 net)
    assert diff.action_delta.get("alpha") == -1
    assert diff.action_delta.get("gamma") == 2
    assert "beta" not in diff.action_delta  # net zero


# ---------------------------------------------------------------------------
# removed scenario
# ---------------------------------------------------------------------------

def test_removed_records():
    k = make_kernel()
    k.record("ep1", "actor", "token_issued")
    k.record("ep1", "actor", "token_issued")
    old_records = k.audit.records()

    # new snapshot has only the first record
    new_records = old_records[:1]

    diff = audit_diff(old_records, new_records)

    assert diff.added == []
    assert len(diff.removed) == 1
    assert diff.removed[0].record_hash == old_records[1].record_hash
    assert diff.delta_size == -1
