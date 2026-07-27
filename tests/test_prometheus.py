"""Prometheus exposition tests: run a real orchestration, export metrics."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from keel.observe import AuditReader
from keel.observe.prometheus import render_prometheus, write_prometheus
from keel.runtime.orchestrator import build_default


@pytest.fixture()
def audit_file(tmp_path: Path) -> Path:
    p = tmp_path / "audit.jsonl"
    orch = build_default(audit_path=p)
    report = orch.run("x")
    assert report.ok
    assert report.audit_verified
    assert p.exists()
    return p


def test_render_prometheus_output(audit_file: Path):
    reader = AuditReader.load(audit_file)
    text = render_prometheus(reader.records)
    assert "# TYPE keel_audit_records_total counter" in text
    match = re.search(r"^keel_audit_records_total (\d+)$", text, re.MULTILINE)
    assert match is not None
    assert int(match.group(1)) > 0
    assert re.search(r'^keel_actor_records_total\{actor="[^"]+"\} \d+$', text, re.MULTILINE)


def test_write_prometheus_writes_nonempty_file(audit_file: Path, tmp_path: Path):
    out = tmp_path / "metrics.prom"
    written = write_prometheus(audit_file, out)
    assert written == out
    assert out.exists()
    assert out.read_text(encoding="utf-8").strip() != ""


def test_prometheus_exports_verified_gauge(audit_file: Path):
    """REGRESSION (antifragile deep-pass, 2026-07-12): /metrics previously surfaced NO verified
    field — a scraper could not tell a verified chain from a tampered / unreadable one. A green
    run must export keel_audit_verified 1 as a gauge (state, not a monotonic counter).
    """
    reader = AuditReader.load(audit_file)
    text = render_prometheus(reader.records, verified=reader.verified)
    assert "# TYPE keel_audit_verified gauge" in text  # gauge type, not counter
    assert re.search(r"^keel_audit_verified 1$", text, re.MULTILINE)


def test_render_prometheus_verified_override_zero_on_missing():
    """The authoritative verdict must win over the local recompute: empty records re-verify
    vacuously 1, but passing verified=False (a missing / non-regular / tampered on-disk chain)
    must export keel_audit_verified 0 — the metric-surface analogue of the dashboard false-green.
    """
    text = render_prometheus([], verified=False)
    assert re.search(r"^keel_audit_verified 0$", text, re.MULTILINE)
    # bare-list default (no override) recomputes locally: empty is vacuously verified -> 1.
    assert re.search(r"^keel_audit_verified 1$", render_prometheus([]), re.MULTILINE)


def test_write_prometheus_missing_is_not_false_green(tmp_path: Path):
    """REGRESSION (antifragile deep-pass #6, 2026-07-12): the offline write_prometheus(<missing>)
    export must fail closed. AuditReader.load fails closed on a missing path (verified=False), and
    write_prometheus threads reader.verified — so a missing on-disk chain must export
    keel_audit_verified 0, never the vacuous-empty-list 1."""
    missing = tmp_path / "nope.jsonl"
    out = tmp_path / "metrics.prom"
    assert not missing.exists()
    write_prometheus(missing, out)
    text = out.read_text(encoding="utf-8")
    assert re.search(r"^keel_audit_verified 0$", text, re.MULTILINE)  # <-- not a vacuous 1
    assert re.search(r"^keel_audit_records_total 0$", text, re.MULTILINE)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
