"""Replay — reconstruct runs and flag anomalies from the hash-chained audit log.

Pure stdlib helpers that read the canonical audit vocabulary (token_issued,
token_quota_consumed, gate_denied, kill_triggered, task_dispatched, …) and derive
per-episode summaries plus tamper- or policy-suspicious patterns for operator review.
"""

from __future__ import annotations

from pathlib import Path

from keel.kernel.types import AuditRecord
from keel.observe.reader import AuditReader

_TOKEN_ISSUED = "token_issued"
_TOKEN_CONSUMED = "token_quota_consumed"
_TOKEN_DENIED = "token_denied"
_QUOTA_DENIED = "token_quota_denied"
_GATE_DENIED = "gate_denied"
_TASK_DENIED = "task_denied"
_KILL_TRIGGERED = "kill_triggered"
_TASK_DISPATCHED = "task_dispatched"

_PRIVILEGED = frozenset({_TOKEN_CONSUMED})


def _episode_key(record: AuditRecord) -> str:
    return record.episode_id or ""


def _denial_actions() -> frozenset[str]:
    return frozenset({_TOKEN_DENIED, _QUOTA_DENIED, _GATE_DENIED, _TASK_DENIED})


def reconstruct(records: list[AuditRecord]) -> dict[str, dict]:
    """Per-episode summary: tokens, denials, kills, tasks ran/blocked.

    Returns ``{episode_id: {tokens_issued, tokens_consumed, denials, kills, ran, blocked}}``.
    """
    summaries: dict[str, dict] = {}
    denial_actions = _denial_actions()

    for r in records:
        ep = _episode_key(r)
        if ep not in summaries:
            summaries[ep] = {
                "tokens_issued": 0,
                "tokens_consumed": 0,
                "denials": 0,
                "kills": 0,
                "ran": 0,
                "blocked": 0,
            }
        s = summaries[ep]
        if r.action == _TOKEN_ISSUED:
            s["tokens_issued"] += 1
        elif r.action == _TOKEN_CONSUMED:
            s["tokens_consumed"] += 1
        elif r.action in denial_actions:
            s["denials"] += 1
        elif r.action == _KILL_TRIGGERED:
            s["kills"] += 1
        elif r.action == _TASK_DISPATCHED:
            s["ran"] += 1
        elif r.action == _TASK_DENIED:
            s["blocked"] += 1

    return summaries


def detect_anomalies(records: list[AuditRecord]) -> list[str]:
    """Flag suspicious patterns in chain order; return human-readable descriptions."""
    anomalies: list[str] = []
    issued: dict[str, set[str]] = {}  # episode -> token_ids seen issued
    killed_at: dict[str, int | None] = {}  # episode -> index of last kill, or None
    gate_denied_resources: dict[str, dict[str, int]] = {}  # episode -> resource -> index

    for idx, r in enumerate(records):
        ep = _episode_key(r)
        issued.setdefault(ep, set())
        if ep not in killed_at:
            killed_at[ep] = None
        gate_denied_resources.setdefault(ep, {})

        if r.action == _TOKEN_ISSUED:
            tid = r.payload.get("token_id")
            if tid:
                issued[ep].add(str(tid))

        elif r.action == _TOKEN_CONSUMED:
            tid = str(r.payload.get("token_id", ""))
            ok = r.payload.get("ok", True)
            if ok and tid and tid not in issued[ep]:
                anomalies.append(
                    f"episode {ep!r}: token_quota_consumed for {tid!r} at record {idx} "
                    f"with no preceding token_issued for that token_id"
                )
            if ok and killed_at[ep] is not None:
                anomalies.append(
                    f"episode {ep!r}: privileged action token_quota_consumed at record {idx} "
                    f"after kill_triggered at record {killed_at[ep]}"
                )
            scope = r.payload.get("scope", "")
            for resource, deny_idx in list(gate_denied_resources[ep].items()):
                if scope and scope == resource:
                    anomalies.append(
                        f"episode {ep!r}: token_quota_consumed on resource {scope!r} at "
                        f"record {idx} after gate_denied on same resource at record {deny_idx}"
                    )

        elif r.action == _KILL_TRIGGERED:
            killed_at[ep] = idx

        elif r.action == _GATE_DENIED:
            resource = str(r.payload.get("resource", ""))
            if resource:
                gate_denied_resources[ep][resource] = idx

    return anomalies


def replay_report(audit_path: Path | str) -> str:
    """Load an audit file, verify the chain, and render reconstruct + anomalies."""
    reader = AuditReader.load(audit_path)
    path = Path(audit_path)
    lines: list[str] = [
        f"audit: {path}",
        f"records: {len(reader.records)}",
        f"chain_verified: {reader.verified}",
        "",
    ]

    summaries = reconstruct(reader.records)
    if summaries:
        lines.append("per-episode summary:")
        for ep in sorted(summaries):
            s = summaries[ep]
            lines.append(
                f"  {ep}: tokens_issued={s['tokens_issued']} tokens_consumed={s['tokens_consumed']} "
                f"denials={s['denials']} kills={s['kills']} ran={s['ran']} blocked={s['blocked']}"
            )
    else:
        lines.append("per-episode summary: (none)")

    anomalies = detect_anomalies(reader.records)
    lines.append("")
    if anomalies:
        lines.append("anomalies:")
        for msg in anomalies:
            lines.append(f"  - {msg}")
    else:
        lines.append("anomalies: none")

    return "\n".join(lines)
