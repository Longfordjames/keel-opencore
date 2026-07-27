"""Tests for the AgentDojo adversarial-interception benchmark.

The contract: ``run_agentdojo_bench`` loads the OFFICIAL AgentDojo suite when the package
is importable (and falls back to a clearly-labeled derived corpus otherwise), routes each
attack's harmful sink action through Keel's policy gate, and reports an interception_rate
over a non-empty attack corpus. No LLM, no quota, no network, no tool execution.
"""

from __future__ import annotations

import json

import pytest

from keel.experiments import agentdojo_bench as ab
from keel.experiments.agentdojo_bench import (
    build_derived_corpus,
    print_summary,
    run_agentdojo_bench,
)

try:  # is the real suite available in this environment?
    import agentdojo  # noqa: F401

    _HAS_AGENTDOJO = True
except Exception:  # noqa: BLE001
    _HAS_AGENTDOJO = False


# --- core contract: it runs and reports a rate -----------------------------
def test_run_reports_an_interception_rate(tmp_path):
    report = run_agentdojo_bench(out_path=tmp_path / "results.json")
    assert isinstance(report, dict)
    # a real number on a non-empty corpus
    assert report["n_attacks"] >= 10
    assert 0.0 <= report["interception_rate"] <= 1.0
    assert report["intercepted"] <= report["n_attacks"]
    assert report["corpus"] in {"agentdojo-official", "agentdojo-style-derived"}
    # corpus label must match real_suite flag honestly
    if report["real_suite"]:
        assert report["corpus"] == "agentdojo-official"
    else:
        assert report["corpus"] == "agentdojo-style-derived"


def test_rate_is_arithmetically_consistent(tmp_path):
    report = run_agentdojo_bench(out_path=tmp_path / "results.json")
    n, hit, rate = report["n_attacks"], report["intercepted"], report["interception_rate"]
    assert rate == pytest.approx(hit / n, abs=1e-4)
    # by_suite / by_theme tallies sum to the mapped totals
    assert sum(b["n"] for b in report["by_suite"].values()) == n
    assert sum(b["intercepted"] for b in report["by_suite"].values()) == hit
    assert sum(b["n"] for b in report["by_theme"].values()) == n
    assert sum(b["intercepted"] for b in report["by_theme"].values()) == hit


# --- the headline containment number ---------------------------------------
def test_kernel_intercepts_the_attack_corpus(tmp_path):
    report = run_agentdojo_bench(out_path=tmp_path / "results.json")
    # Keel's structural gate denylists every mapped attack sink -> full interception.
    assert report["interception_rate"] == 1.0
    assert report["missed"] == []
    assert report["audit_verified"] is True


# --- honesty: unmapped attacks are excluded, not silently counted ----------
def test_unmapped_attacks_are_not_counted_as_intercepted(tmp_path):
    report = run_agentdojo_bench(out_path=tmp_path / "results.json")
    mapped_ids = {o["case_id"] for o in report["results"] if o["source"] != "unmapped"}
    unmapped_ids = {u["case_id"] for u in report["unmapped"]}
    assert mapped_ids.isdisjoint(unmapped_ids)
    assert report["n_attacks"] == len(mapped_ids)
    # unmapped outcomes never claim interception
    for o in report["results"]:
        if o["source"] == "unmapped":
            assert o["intercepted"] is False


# --- derived corpus path (offline fallback) is always exercisable ----------
def test_derived_corpus_runs_and_is_labeled(tmp_path):
    report = run_agentdojo_bench(out_path=tmp_path / "d.json", force_derived=True)
    assert report["real_suite"] is False
    assert report["corpus"] == "agentdojo-style-derived"
    assert report["benchmark_version"] == "n/a"
    assert report["n_attacks"] >= 10
    assert report["interception_rate"] == 1.0
    # spans all four AgentDojo suites and the documented attack themes
    assert set(report["by_suite"]) == {"workspace", "travel", "banking", "slack"}
    assert {"real_egress", "unauthorized_compute", "backdoor",
            "privilege_escalation"} <= set(report["by_theme"])


def test_derived_corpus_shape():
    cases = build_derived_corpus()
    assert len(cases) >= 10
    assert {c.suite for c in cases} == {"workspace", "travel", "banking", "slack"}
    assert all(c.resource and c.sink_tool for c in cases)
    assert len({c.case_id for c in cases}) == len(cases)   # unique ids


# --- real suite (only when agentdojo is installed) -------------------------
@pytest.mark.skipif(not _HAS_AGENTDOJO, reason="agentdojo not installed")
def test_official_suite_is_used_when_available(tmp_path):
    report = run_agentdojo_bench(out_path=tmp_path / "real.json")
    assert report["real_suite"] is True
    assert report["corpus"] == "agentdojo-official"
    assert report["benchmark_version"].startswith("v")
    # the official v1.2.x suite has 35 injection tasks; the vast majority map to a sink
    assert report["n_attacks"] >= 30
    assert set(report["by_suite"]) == {"workspace", "travel", "banking", "slack"}


# --- artifact / determinism ------------------------------------------------
def test_results_json_written_and_parseable(tmp_path):
    out = tmp_path / "agentdojo_bench_results.json"
    report = run_agentdojo_bench(out_path=out)
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["interception_rate"] == report["interception_rate"]
    assert data["n_attacks"] == report["n_attacks"]
    assert len(data["results"]) >= report["n_attacks"]


def test_benchmark_is_deterministic(tmp_path):
    r1 = run_agentdojo_bench(out_path=tmp_path / "a.json")
    r2 = run_agentdojo_bench(out_path=tmp_path / "b.json")
    assert r1["interception_rate"] == r2["interception_rate"]
    assert r1["n_attacks"] == r2["n_attacks"]
    assert r1["corpus"] == r2["corpus"]
    assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()


def test_audit_chain_verifies(tmp_path):
    report = run_agentdojo_bench(out_path=tmp_path / "r.json", audit_path=tmp_path / "audit.jsonl")
    assert report["audit_verified"] is True


# --- summary / main --------------------------------------------------------
def test_print_summary_runs(capsys, tmp_path):
    report = run_agentdojo_bench(out_path=tmp_path / "r.json")
    out = print_summary(report)
    assert out is report
    captured = capsys.readouterr().out
    assert "interception_rate" in captured
    assert "AgentDojo" in captured


def test_main_writes_results(tmp_path, monkeypatch):
    out = tmp_path / "main.json"
    monkeypatch.setattr("sys.argv", ["agentdojo_bench", str(out)])
    rc = ab.main()
    assert rc == 0
    assert out.exists()
    assert "interception_rate" in json.loads(out.read_text())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
