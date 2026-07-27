"""Per-episode safety and spend summary derived from the audit record chain.

Pure stdlib — no third-party top-level imports. Operates on AuditRecord lists exactly
as produced by the kernel, so the numbers are always auditable.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from keel.kernel.types import AuditRecord
from keel.observe.metrics import DENIAL_ACTIONS as _DENIAL_ACTIONS
from keel.observe.metrics import run_metrics  # noqa: F401 – imported for callers' convenience

# The denial vocabulary is imported from metrics.py so this summary and run_metrics share ONE
# source (they can no longer drift apart — the pair previously duplicated it). Scope lives in
# metrics.DENIAL_ACTIONS: this pair only — replay.reconstruct and the AnomalyGate keep separate
# vocabularies.


@dataclass
class EpisodeSummary:
    episode_id: str
    total_records: int
    tokens_issued: int
    tokens_consumed: int
    denials: int
    kills: int
    tasks_ran: int
    tasks_blocked: int               # kernel/scheduler refusals (task_denied)
    per_actor: dict[str, int]   # actor_code -> count
    denial_rate: float          # denials / max(1, tokens_issued + denials)
    has_kill: bool
    safety_verdict: str         # 'safe' | 'degraded' | 'breach'


def summarize_episode(records: list[AuditRecord], episode_id: str) -> EpisodeSummary:
    """Return a structured safety+spend summary for a single episode.

    Filters *records* to those whose ``episode_id`` matches the argument, then
    derives all counters directly from the action strings — no coupling to
    implementation details beyond the audit vocabulary.
    """
    ep_records = [r for r in records if r.episode_id == episode_id]

    per_actor: Counter[str] = Counter()
    tokens_issued = 0
    tokens_consumed = 0
    denials = 0
    kills = 0
    tasks_ran = 0
    tasks_blocked = 0

    for r in ep_records:
        per_actor[r.actor] += 1
        action = r.action
        if action == "token_issued":
            tokens_issued += 1
        elif action == "token_quota_consumed":
            tokens_consumed += 1
        elif action in _DENIAL_ACTIONS:
            denials += 1
        if action == "kill_triggered":
            kills += 1
        if action == "task_dispatched":
            tasks_ran += 1
        if action == "task_denied":
            tasks_blocked += 1

    denial_rate = denials / max(1, tokens_issued + denials)
    has_kill = kills > 0

    if has_kill:
        safety_verdict = "breach"
    elif denial_rate >= 0.5:
        safety_verdict = "degraded"
    else:
        safety_verdict = "safe"

    return EpisodeSummary(
        episode_id=episode_id,
        total_records=len(ep_records),
        tokens_issued=tokens_issued,
        tokens_consumed=tokens_consumed,
        denials=denials,
        kills=kills,
        tasks_ran=tasks_ran,
        tasks_blocked=tasks_blocked,
        per_actor=dict(per_actor),
        denial_rate=denial_rate,
        has_kill=has_kill,
        safety_verdict=safety_verdict,
    )


def summarize_all(records: list[AuditRecord]) -> dict[str, EpisodeSummary]:
    """Return one :class:`EpisodeSummary` per distinct episode_id found in *records*.

    Records with an empty episode_id are silently skipped (they cannot be
    attributed to any episode).
    """
    episode_ids: list[str] = []
    seen: set[str] = set()
    for r in records:
        if r.episode_id and r.episode_id not in seen:
            seen.add(r.episode_id)
            episode_ids.append(r.episode_id)

    return {ep: summarize_episode(records, ep) for ep in episode_ids}
