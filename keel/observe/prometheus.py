"""Prometheus text exposition over an audit run.

Renders counters derived from :func:`keel.observe.metrics.run_metrics` so the
exported numbers can never drift from the rest of observability.

Pure stdlib.
"""

from __future__ import annotations

from pathlib import Path

from keel.kernel.types import AuditRecord
from keel.observe.metrics import run_metrics
from keel.observe.reader import AuditReader


def _esc_label(value: str) -> str:
    """Escape a label value for Prometheus text exposition."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _counter(name: str, help_text: str, value: int | float) -> list[str]:
    return [
        f"# HELP {name} {help_text}",
        f"# TYPE {name} counter",
        f"{name} {value}",
    ]


def _gauge(name: str, help_text: str, value: int | float) -> list[str]:
    return [
        f"# HELP {name} {help_text}",
        f"# TYPE {name} gauge",
        f"{name} {value}",
    ]


def render_prometheus(records: list[AuditRecord], *, verified: bool | None = None) -> str:
    """Render Prometheus text exposition format from audit records.

    ``verified``: the hash-chain verify verdict — KEYLESS consistency-only, not a cryptographic
    tamper-proof — to export as ``keel_audit_verified`` (1/0). When
    ``None`` (default) it is re-computed locally from ``records`` (mirrors the dashboard's
    bare-list path). A caller with a loaded :class:`AuditReader` should pass the AUTHORITATIVE
    on-disk verdict ``verified=reader.verified``. The override is LOAD-BEARING for the
    ``records=[]`` case only: a MISSING / non-regular chain loads as empty, and the ``None``-default
    recompute would re-verify that empty list VACUOUSLY 1 — the override exports the honest 0. A
    TAMPERED chain WITH records already recomputes to 0 under the default (the parsed records fail
    the re-link), so the override is not what catches tampering there; it keeps the gauge tied to the
    same authoritative on-disk verdict the offline / serve callers read. An existing EMPTY regular
    file re-verifies vacuously either way (``verified 1 / records 0``) — pair with
    ``keel_audit_records_total`` (``verified==1`` is attested only when records>0).
    """
    m = run_metrics(records)
    if verified is None:
        from keel.observe.dashboard import _records_verify  # shared reverify (no drift)

        verified = _records_verify(records)
    lines: list[str] = []

    lines.extend(_gauge(
        "keel_audit_verified",
        "1 if the audit hash-chain verifies (keyless consistency), else 0. "
        "Attested only alongside keel_audit_records_total>0 (an empty chain verifies vacuously).",
        int(bool(verified)),
    ))

    lines.extend(_counter(
        "keel_audit_records_total",
        "Total number of hash-chained audit records.",
        m["total_records"],
    ))
    lines.extend(_counter(
        "keel_tokens_issued_total",
        "Total capability tokens issued by the kernel.",
        m["tokens_issued"],
    ))
    lines.extend(_counter(
        "keel_tokens_consumed_total",
        "Total token quota consumed.",
        m["tokens_consumed"],
    ))
    lines.extend(_counter(
        "keel_denials_total",
        "Total denials (token, quota, gate, task).",
        m["denials"],
    ))
    lines.extend(_counter(
        "keel_kills_total",
        "Total kill actions triggered.",
        m["kills"],
    ))
    lines.extend(_counter(
        "keel_episodes_total",
        "Number of distinct episode IDs in the audit chain.",
        m["distinct_episodes"],
    ))

    name = "keel_actor_records_total"
    lines.append(f"# HELP {name} Audit records per actor.")
    lines.append(f"# TYPE {name} counter")
    for actor in sorted(m["per_actor"]):
        val = m["per_actor"][actor]
        lines.append(f'{name}{{actor="{_esc_label(actor)}"}} {val}')

    return "\n".join(lines) + "\n"


def write_prometheus(audit_path: Path | str, out_path: Path | str) -> Path:
    """Load an audit file, render Prometheus exposition, and write to ``out_path``."""
    reader = AuditReader.load(audit_path)
    # Export the AUTHORITATIVE on-disk verdict so a missing / non-regular / tampered on-disk
    # chain surfaces as keel_audit_verified 0 rather than a vacuous-empty-list 1.
    text = render_prometheus(reader.records, verified=reader.verified)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out
