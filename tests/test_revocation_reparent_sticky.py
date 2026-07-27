"""Regression: reparent must not silently forget implicit revocation.

Pins the sticky-freeze behavior of ``RevocationSet.register_child`` when an
already-registered child that is currently revoked (via ancestry) is re-pointed
to a new, unrevoked parent.
"""

from __future__ import annotations

from keel.kernel.revocation import RevocationSet


def test_reparent_after_parent_revoke_keeps_child_revoked():
    """Primary regression: reparent to unrevoked Q must not forget revocation via P."""
    rs = RevocationSet()
    rs.register_child("child", "P")
    rs.revoke("P")
    assert rs.is_revoked("child") is True

    rs.register_child("child", "Q")  # Q never revoked
    assert rs.is_revoked("child") is True
    assert "child" in rs.revoked_ids(), "the freeze must land in _revoked, not just is_revoked's return value"


def test_legitimate_reparent_without_revocation_stays_unrevoked():
    """Reparent with no revocation involved must leave the child unrevoked."""
    rs = RevocationSet()
    rs.register_child("child", "P")
    rs.register_child("child", "Q")
    assert rs.is_revoked("child") is False


def test_identical_parent_reregister_is_true_noop():
    """Same (child, parent) twice must not spuriously freeze revocation."""
    rs = RevocationSet()
    rs.register_child("child", "P")
    rs.register_child("child", "P")
    assert rs.is_revoked("child") is False


def test_reparent_implicitly_revoked_grandchild_stays_sticky():
    """Two-hop ancestry revoke then reparent grandchild; child chain unaffected."""
    rs = RevocationSet()
    rs.register_child("child", "P")
    rs.register_child("grandchild", "child")
    rs.revoke("P")
    assert rs.is_revoked("grandchild") is True
    assert rs.is_revoked("child") is True

    rs.register_child("grandchild", "Q")  # Q unrevoked; skip past "child"
    assert rs.is_revoked("grandchild") is True
    assert rs.is_revoked("child") is True


def test_multi_reparent_across_unrevoked_parents_never_spurious():
    """Repeated reparents among unrevoked parents must never mark the child revoked."""
    rs = RevocationSet()
    rs.register_child("child", "P1")
    assert rs.is_revoked("child") is False

    rs.register_child("child", "P2")
    assert rs.is_revoked("child") is False

    rs.register_child("child", "P3")
    assert rs.is_revoked("child") is False

    rs.register_child("child", "P4")
    assert rs.is_revoked("child") is False


def test_reparented_child_not_caught_by_stale_parent_subtree_revoke():
    """After a legal reparent, revoke_subtree(old_parent) must not catch the child."""
    rs = RevocationSet()
    rs.register_child("child", "OldParent")
    rs.register_child("child", "NewParent")  # legal re-delegation; never revoked
    rs.revoke_subtree("OldParent")
    assert rs.is_revoked("child") is False
    assert rs.is_revoked("NewParent") is False


def test_reparented_grandchild_subtree_not_caught_by_stale_ancestor_revoke():
    """Grandchild reparented off the chain must escape the old ancestor's subtree revoke."""
    rs = RevocationSet()
    rs.register_child("child", "P")
    rs.register_child("grandchild", "child")
    rs.register_child("grandchild", "Q")  # grandchild leaves child's subtree
    rs.revoke_subtree("P")
    assert rs.is_revoked("grandchild") is False
    assert rs.is_revoked("child") is True  # child never moved; still under P


def test_ancestry_walk_without_reparent_still_works():
    """Grandparent revoke still implicitly revokes child and grandchild (no reparent)."""
    rs = RevocationSet()
    rs.register_child("child", "grandparent")
    rs.register_child("grandchild", "child")
    rs.revoke("grandparent")

    assert rs.is_revoked("grandparent") is True
    assert rs.is_revoked("child") is True
    assert rs.is_revoked("grandchild") is True
