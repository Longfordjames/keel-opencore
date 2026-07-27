"""Replay tests: reconstruct runs and detect audit-chain anomalies."""

from __future__ import annotations

from pathlib import Path

import pytest

from keel.kernel.types import AuditRecord
from keel.observe.replay import detect_anomalies, reconstruct, replay_report
from keel.runtime.orchestrator import build_default


def test_reconstruct_clean_run(tmp_path: Path):
    p = tmp_path / "audit.jsonl"
    report = build_default(audit_path=p).run("x")
    assert report.ok
    assert report.audit_verified

    from keel.observe import AuditReader

    records = AuditReader.load(p).records
    summaries = reconstruct(records)

    assert len(summaries) == 1
    ep = report.episode_id
    assert ep in summaries
    s = summaries[ep]
    assert s["tokens_issued"] >= 1
    assert s["tokens_consumed"] >= 1
    assert s["denials"] == 0
    assert s["kills"] == 0
    assert s["ran"] == 1
    assert s["blocked"] == 0
    assert detect_anomalies(records) == []


def test_detect_anomalies_consume_after_kill():
    ep = "ep-tampered"
    records = [
        AuditRecord(episode_id=ep, actor="C", action="token_issued",
                    payload={"token_id": "tok-1", "scope": "x/**", "quota": 5},
                    timestamp=1.0),
        AuditRecord(episode_id=ep, actor="K", action="kill_triggered",
                    payload={"level": 1, "name": "FREEZE", "reason": "test"},
                    timestamp=2.0),
        AuditRecord(episode_id=ep, actor="C", action="token_quota_consumed",
                    payload={"token_id": "tok-1", "scope": "x/**", "amount": 1, "ok": True},
                    timestamp=3.0),
    ]
    flags = detect_anomalies(records)
    assert any("after kill_triggered" in msg for msg in flags)


def test_replay_report_on_clean_run(tmp_path: Path):
    p = tmp_path / "audit.jsonl"
    build_default(audit_path=p).run("x")
    text = replay_report(p)
    assert "chain_verified: True" in text
    assert "anomalies: none" in text
    assert "tokens_issued=" in text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
