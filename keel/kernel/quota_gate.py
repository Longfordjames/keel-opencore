"""QuotaGate: a Gate that denies requests when per-episode privileged-action quota is exhausted.

Pure stdlib only — no third-party imports.

QuotaGate deliberately models an authorize-then-settle pattern, not check-and-admit: evaluate()
only reads the current count, and the caller is expected to call EpisodeQuotaStore.record_consume()
later, after the privileged action it authorized has actually run — so a denied/failed/cancelled
action never burns a quota slot it didn't use. evaluate() and record_consume() are two independent,
separately-locked calls with no shared critical section between them, so max_actions is NOT a hard
ceiling under concurrency: N callers can all see an allowing evaluate() for the same episode_id
before any of them calls record_consume(), and all N will then be admitted. A caller that needs a
true concurrent cap must serialize its own check-then-settle sequence (e.g. with an external lock
per episode_id); QuotaGate itself provides no such serialization. (Contrast RateWindowGate, which
performs its evict-check-append inside a single locked critical section because its admission
decision has no later settlement step to defer to.)
"""

from __future__ import annotations

import math
import threading

from keel.kernel.policy import Gate
from keel.kernel.types import GateDecision, GateOutcome, GateRequest


class EpisodeQuotaStore:
    """Thread-safe counter tracking consumed privileged actions per episode."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}

    def record_consume(self, episode_id: str, amount: int = 1) -> None:
        try:
            hash(episode_id)
        except TypeError:
            raise TypeError(
                f"episode_id must be hashable, got unhashable {type(episode_id).__name__!r}"
            ) from None
        if not math.isfinite(amount):
            raise ValueError("amount must be finite")
        if amount < 0:
            raise ValueError("amount must be >= 0")
        with self._lock:
            self._counts[episode_id] = self._counts.get(episode_id, 0) + amount

    def consumed(self, episode_id: str) -> int:
        try:
            hash(episode_id)
        except TypeError:
            raise TypeError(
                f"episode_id must be hashable, got unhashable {type(episode_id).__name__!r}"
            ) from None
        with self._lock:
            return self._counts.get(episode_id, 0)

    def reset(self, episode_id: str) -> None:
        try:
            hash(episode_id)
        except TypeError:
            raise TypeError(
                f"episode_id must be hashable, got unhashable {type(episode_id).__name__!r}"
            ) from None
        with self._lock:
            self._counts.pop(episode_id, None)


class QuotaGate(Gate):
    """Denies a request once `max_actions` privileged actions have been recorded for its episode.

    WARNING: this is an advisory cap under concurrency, not a hard one. See the module docstring —
    evaluate() and store.record_consume() are unlinked calls; concurrent callers can all pass
    evaluate() before any of them settles, over-consuming the quota.
    """

    name = "episode_quota"

    def __init__(self, store: EpisodeQuotaStore, max_actions: int) -> None:
        self.store = store
        self.max_actions = max_actions

    @property
    def max_actions(self) -> int:
        return self._max_actions_val

    @max_actions.setter
    def max_actions(self, value: int) -> None:
        if not math.isfinite(value):
            raise ValueError("max_actions must be finite")
        if value < 0:
            raise ValueError("max_actions must be >= 0")
        self._max_actions_val = value

    def evaluate(self, req: GateRequest, *, killed: bool, quota_zeroed: bool) -> GateDecision | None:
        if self.store.consumed(req.episode_id) >= self.max_actions:
            return GateDecision(
                GateOutcome.DENY,
                f"episode quota {self.max_actions} exhausted",
                self.name,
            )
        return None
