"""Predicate-based projection layer over a list of AuditRecord.

Pure stdlib — no third-party dependencies. Read-only; never mutates the
records passed in at construction.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable

from keel.kernel.types import AuditRecord

_KEY_ATTRS = {"episode_id", "actor", "action"}


class EpisodeFilter:
    """A read-only, predicate-driven view over an ordered sequence of AuditRecords."""

    def __init__(self, records: list[AuditRecord]) -> None:
        # Store a shallow copy so callers cannot affect internal state.
        self._records: list[AuditRecord] = list(records)

    # ------------------------------------------------------------------
    # Convenience filters
    # ------------------------------------------------------------------

    def by_episode(self, episode_id: str) -> list[AuditRecord]:
        """Return records whose episode_id matches *episode_id* (order preserved)."""
        return [r for r in self._records if r.episode_id == episode_id]

    def by_actor(self, actor: str) -> list[AuditRecord]:
        """Return records whose actor matches *actor* (order preserved)."""
        return [r for r in self._records if r.actor == actor]

    def by_action(self, action: str) -> list[AuditRecord]:
        """Return records whose action matches *action* (order preserved)."""
        return [r for r in self._records if r.action == action]

    # ------------------------------------------------------------------
    # General filter
    # ------------------------------------------------------------------

    def where(self, predicate: Callable[[AuditRecord], bool]) -> list[AuditRecord]:
        """Return every record for which *predicate* returns True (order preserved)."""
        return [r for r in self._records if predicate(r)]

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def count_by(self, key: str) -> dict[str, int]:
        """Return a Counter-style dict of occurrences grouped by *key*.

        *key* must be one of ``'episode_id'``, ``'actor'``, or ``'action'``.

        Raises ``ValueError`` for unknown keys.
        """
        if key not in _KEY_ATTRS:
            raise ValueError(
                f"count_by key must be one of {sorted(_KEY_ATTRS)!r}, got {key!r}"
            )
        return dict(Counter(getattr(r, key) for r in self._records))

    # ------------------------------------------------------------------
    # First-match helper
    # ------------------------------------------------------------------

    def first(
        self, predicate: Callable[[AuditRecord], bool] | None = None
    ) -> AuditRecord | None:
        """Return the first record matching *predicate*, or the first record overall.

        Returns ``None`` when no records satisfy the predicate (or the list is empty).
        """
        if predicate is None:
            return self._records[0] if self._records else None
        for r in self._records:
            if predicate(r):
                return r
        return None
