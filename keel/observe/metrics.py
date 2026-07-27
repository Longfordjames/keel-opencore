"""Metrics + timeline rendering over audit records.

Pure functions over a list of AuditRecord (the canonical shape the kernel writes). They
derive everything from the audit chain itself so the numbers can never drift from what
actually happened. No third-party deps.
"""

from __future__ import annotations

from collections import Counter

from keel.kernel.types import AuditRecord

# Audit action vocabulary we report on (kept aligned with the kernel/scheduler emitters).
_TOKEN_ISSUED = "token_issued"
_TOKEN_CONSUMED = "token_quota_consumed"
_TOKEN_DENIED = "token_denied"
_QUOTA_DENIED = "token_quota_denied"
_GATE_DENIED = "gate_denied"
_TASK_DENIED = "task_denied"
_KILL_TRIGGERED = "kill_triggered"

# The denial vocabulary shared by the two REPORTING summaries that previously DUPLICATED it:
# this ``run_metrics`` and ``episode_summary.summarize_episode`` (which imports this set instead
# of re-listing the strings, so those two can no longer silently drift — the old duplicated
# "kept in sync with metrics.py vocabulary" literal was exactly that drift risk). Scope: this is
# NOT observe-wide. ``replay.reconstruct`` keeps its own copy (a parallel reporting fn, not yet
# unified — a logged residual), and ``observe.AnomalyGate`` keeps a SEPARATE denial-spike vocabulary
# DELIBERATELY (it is a live security Gate whose DENY/ESCALATE behaviour must not change without red-team).
DENIAL_ACTIONS: frozenset[str] = frozenset({
    _TOKEN_DENIED,
    _QUOTA_DENIED,
    _GATE_DENIED,
    _TASK_DENIED,
})

# Payload fields surfaced in the timeline, in priority order (first present wins).
_KEY_FIELDS = (
    "task_id", "token_id", "goal", "reason", "level", "name",
    "scope", "ok", "actions", "outcome", "resource", "tasks",
)


def run_metrics(records: list[AuditRecord]) -> dict:
    """Summarize an audit record stream into a flat metrics dict.

    Returns counts per actor, per action, tokens issued/consumed, denials, kills, and
    the number of distinct episodes.
    """
    per_actor: Counter[str] = Counter()
    per_action: Counter[str] = Counter()
    episodes: set[str] = set()

    for r in records:
        per_actor[r.actor] += 1
        per_action[r.action] += 1
        if r.episode_id:
            episodes.add(r.episode_id)

    tokens_issued = per_action.get(_TOKEN_ISSUED, 0)
    tokens_consumed = per_action.get(_TOKEN_CONSUMED, 0)
    # Denials span token mint refusals, per-action quota refusals, gate denials, and
    # scheduler-level task denials (the DENIAL_ACTIONS vocabulary).
    denials = sum(per_action.get(a, 0) for a in DENIAL_ACTIONS)
    kills = per_action.get(_KILL_TRIGGERED, 0)

    return {
        "total_records": len(records),
        "per_actor": dict(per_actor),
        "per_action": dict(per_action),
        "tokens_issued": tokens_issued,
        "tokens_consumed": tokens_consumed,
        "denials": denials,
        "kills": kills,
        "distinct_episodes": len(episodes),
        "episodes": sorted(episodes),
    }


def _key_field(payload: dict) -> str:
    """Pick the most informative single payload field for a one-line timeline entry."""
    if not payload:
        return ""
    for k in _KEY_FIELDS:
        if k in payload:
            v = payload[k]
            if isinstance(v, (list, tuple)):
                v = f"[{len(v)}]"
            return f"{k}={v}"
    # Fall back to the first key so nothing important is silently dropped.
    k = next(iter(payload))
    return f"{k}={payload[k]}"


def render_timeline(records: list[AuditRecord]) -> str:
    """Render a compact, terminal-friendly multi-line timeline.

    One line per record: ``ts  actor  action  key=payload``. Timestamps are rendered
    relative to the first record so the output is stable and easy to scan.
    """
    if not records:
        return ""
    t0 = records[0].timestamp
    lines: list[str] = []
    for r in records:
        rel = r.timestamp - t0
        key = _key_field(r.payload)
        line = f"{rel:8.3f}  {r.actor:<2}  {r.action:<22}  {key}".rstrip()
        lines.append(line)
    return "\n".join(lines)
