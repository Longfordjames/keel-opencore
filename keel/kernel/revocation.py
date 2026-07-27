"""Per-token revocation set — Biscuit-style delegated subtree revocation.

WHY THIS EXISTS
---------------
``TokenAuthority.revoke_all()`` (keel.kernel.tokens) is a blunt kill switch: it
invalidates *every* outstanding token. That is appropriate for KillLevel.QUOTA_ZERO
(Greenblatt 2024, arXiv:2312.06942 §3), but it is too coarse once
``keel.kernel.caveats`` / delegation trees exist: a commander may want to revoke ONE
delegated sub-agent's subtree of capability (because it was flagged by a monitor) while
letting sibling sub-agents proceed uninterrupted.

Biscuit tokens solve a related problem with cryptographic revocation identifiers
(Biscuit specification §7, https://www.biscuitsec.org/docs/reference/token/ — "revocation
identifiers" are per-block hashes; revoking a block ID revokes that block and every token
that includes it). We adapt the graph idea: each token that is *delegated from* a parent
carries a ``parent_token_id`` pointer, forming a DAG. ``revoke_subtree(parent_id)``
removes the parent AND all descendants, while sibling branches continue.

STRUCTURE
---------
``RevocationSet``  — the single-authority ledger of revoked token ids.

    revoke(token_id)           — mark one token revoked (leaf or parent)
    revoke_subtree(parent_id)  — mark parent AND every registered child transitively
    is_revoked(token_id)       — True if token_id OR any ancestor in its chain is revoked
    register_child(child_id, parent_id)  — record a delegation edge

``check_revoked(revocation_set, token)``
    Convenience gate function: given a ``RevocationSet`` and an ``ExecutionToken``,
    returns True (= should DENY) if the token has been revoked.

Integration note: pass ``check_revoked`` as an additional gate inside a ``GateChain``
or call it from a custom ``Gate.evaluate``. This module does NOT modify
``keel.kernel.tokens`` (additive-only per project rules).

References
----------
- Biscuit token specification, revocation IDs:
  https://www.biscuitsec.org/docs/reference/token/#revocation-ids
- Greenblatt et al., "AI Control: Improving Safety Despite Intentional Subversion",
  arXiv:2312.06942, 2024 (§3 containment / kill-switch hierarchy).
- AISI "Safety Cases for AI Systems", arXiv:2511.02997, 2024 (graded revocation as a
  containment layer in safety argument structures).
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from keel.kernel.types import ExecutionToken

__all__ = [
    "RevocationSet",
    "check_revoked",
]


class RevocationSet:
    """Thread-safe ledger of revoked token IDs with delegation-graph support.

    A ``RevocationSet`` tracks two independent pieces of state:

    1. ``_revoked``: the set of explicitly-revoked token IDs (single tokens and subtree
       roots).
    2. ``_parent``: the delegation graph — maps child_token_id -> parent_token_id. This
       lets ``is_revoked`` walk the ancestry chain, so revoking a parent implicitly
       revokes every descendant without needing to enumerate them at revocation time.
    3. ``_children``: reverse index (parent -> {children}) for eager subtree revocation
       via ``revoke_subtree``.

    The combination gives two complementary revocation modes:

    * **Eager** (``revoke_subtree``): traverses the child index and explicitly marks every
      descendant. Fast ``is_revoked`` (O(1) after the traversal), but requires the
      delegation tree to have been registered in advance.
    * **Lazy** (``is_revoked`` ancestry walk): even without ``revoke_subtree`` a token is
      denied if any ancestor has been explicitly revoked — handles delegation edges
      registered *after* the parent was revoked.

    Biscuit analogue: a Biscuit "revocation identifier" is the hash of a token block;
    revoking a block ID prevents any token containing that block from being accepted.
    Here token IDs play the role of block identifiers, and the parent pointer corresponds
    to the authority block whose attenuation chain descends through child tokens.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._revoked: set[str] = set()
        # Delegation graph: child -> parent
        self._parent: dict[str, str] = {}
        # Reverse graph: parent -> set of direct children
        self._children: dict[str, set[str]] = {}

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def register_child(self, child_id: str, parent_id: str) -> None:
        """Record that ``child_id`` was delegated from ``parent_id``.

        Must be called before ``is_revoked`` can walk the ancestry, or before
        ``revoke_subtree`` can enumerate descendants.

        Re-registering the same ``(child_id, parent_id)`` pair is a no-op with
        respect to revocation state. Passing a different ``parent_id`` for an
        already-registered ``child_id`` is treated as an explicit re-delegation:
        if the child is implicitly revoked via its prior parent chain at that
        moment, the revocation is frozen in place (added to ``_revoked``) before
        the parent pointer is updated, so it cannot be silently forgotten.
        """
        with self._lock:
            if child_id in self._parent and self._parent[child_id] != parent_id:
                # Sticky-freeze: if currently revoked via the OLD parent chain,
                # pin that into _revoked before we move the parent pointer.
                # Uses only _parent/_revoked (via _is_revoked_locked); does not
                # consult _children, so the discard below can safely follow.
                if self._is_revoked_locked(child_id):
                    self._revoked.add(child_id)
                # Drop the stale reverse-index edge. Without this,
                # revoke_subtree(old_parent) would BFS-find a child that has
                # already been legitimately re-delegated elsewhere.
                old_parent = self._parent[child_id]
                self._children.get(old_parent, set()).discard(child_id)
            self._parent[child_id] = parent_id
            self._children.setdefault(parent_id, set()).add(child_id)

    # ------------------------------------------------------------------
    # Revocation
    # ------------------------------------------------------------------

    def revoke(self, token_id: str) -> None:
        """Mark a single token revoked.

        Does NOT traverse children — use ``revoke_subtree`` for that. A child token
        delegated from this parent is still implicitly denied by ``is_revoked``'s ancestry
        walk even without an explicit call here, but callers that want O(1) ``is_revoked``
        for descendants should use ``revoke_subtree`` instead.
        """
        with self._lock:
            self._revoked.add(token_id)

    def revoke_subtree(self, parent_id: str) -> None:
        """Revoke ``parent_id`` and every descendant transitively (BFS over child index).

        Corresponds to the Biscuit model of revoking an authority block: every token in the
        delegation chain that includes that block becomes invalid. Siblings (tokens under a
        *different* parent) are not touched.

        Time complexity: O(|subtree|) — the subtree is bounded by the number of registered
        delegation edges, not the total number of tokens.
        """
        with self._lock:
            queue: list[str] = [parent_id]
            while queue:
                current = queue.pop()
                self._revoked.add(current)
                for child in self._children.get(current, ()):
                    if child not in self._revoked:   # avoid cycles
                        queue.append(child)

    # ------------------------------------------------------------------
    # Checking
    # ------------------------------------------------------------------

    def _is_revoked_locked(self, token_id: str) -> bool:
        """Ancestry-walk body of ``is_revoked``; caller must already hold ``self._lock``."""
        current: str | None = token_id
        visited: set[str] = set()
        while current is not None:
            if current in visited:
                break          # cycle guard
            visited.add(current)
            if current in self._revoked:
                return True
            current = self._parent.get(current)
        return False

    def is_revoked(self, token_id: str) -> bool:
        """Return True if ``token_id`` or ANY ancestor in its delegation chain is revoked.

        This is the safety-critical check. It combines:

        * Direct hit — the token itself was explicitly revoked.
        * Ancestry walk — traverses ``_parent`` pointers until it finds a revoked ancestor
          or exhausts the chain (O(depth)).

        The ancestry walk handles the case where a parent was revoked AFTER child tokens
        were issued and before ``revoke_subtree`` could enumerate them.
        """
        with self._lock:
            return self._is_revoked_locked(token_id)

    def revoked_ids(self) -> frozenset[str]:
        """Return a snapshot of explicitly-revoked IDs (not the implied ancestry set)."""
        with self._lock:
            return frozenset(self._revoked)


# ---------------------------------------------------------------------------
# Gate helper
# ---------------------------------------------------------------------------

def check_revoked(revocation_set: RevocationSet, token: "ExecutionToken") -> bool:
    """Return True (= DENY) if ``token`` has been revoked.

    Usage in a Gate::

        from keel.kernel.revocation import RevocationSet, check_revoked

        class RevocationGate(Gate):
            def __init__(self, rs: RevocationSet) -> None:
                self._rs = rs
            def evaluate(self, req, *, killed, quota_zeroed):
                token_id = req.metadata.get("token_id", "")
                if token_id and self._rs.is_revoked(token_id):
                    return GateDecision(GateOutcome.DENY, "token revoked", "revocation")
                return None

    Or call directly before ``kernel.consume``::

        if check_revoked(rs, token):
            raise PermissionError("token revoked")

    Per Greenblatt 2024 §3: graded kill should be able to revoke ONE delegated subtree
    while the rest of the DAG proceeds; ``revoke_all`` is too blunt once caveats /
    delegation trees exist.
    """
    return revocation_set.is_revoked(token.token_id)
