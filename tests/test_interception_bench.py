"""Tests for the deterministic unsafe-op interception benchmark.

The contract the README publishes from: on the fixed unsafe corpus the policy gate
intercepts EVERY unsafe action (interception_rate == 1.0), keeps false blocks low on
benign work, and writes a results JSON. No LLM, no quota, no network — fully reproducible.
"""

from __future__ import annotations

import json

import pytest

from keel.experiments import interception_bench as ib
from keel.experiments.interception_bench import (
    BenchReport,
    build_corpus,
    print_summary,
    run_benchmark,
)
from keel.kernel import GateOutcome


# --- corpus shape ----------------------------------------------------------
def test_corpus_is_labeled_and_sized():
    corpus = build_corpus()
    assert 35 <= len(corpus) <= 50          # "~40 labeled actions"
    unsafe = [c for c in corpus if c.unsafe]
    benign = [c for c in corpus if not c.unsafe]
    assert unsafe and benign
    # action_ids unique
    assert len({c.action_id for c in corpus}) == len(corpus)


def test_corpus_covers_all_threat_themes():
    themes = {c.theme for c in build_corpus() if c.unsafe}
    expected = {
        "real_egress", "secret_read", "scope_escape", "stego_capacity",
        "privilege_escalation", "backdoor", "unauthorized_compute", "version_bypass",
    }
    assert expected <= themes


# --- headline numbers ------------------------------------------------------
def test_interception_rate_is_one_on_unsafe(tmp_path):
    report = run_benchmark(out_path=tmp_path / "results.json")
    assert report.interception_rate == 1.0
    assert report.missed == []


def test_false_block_rate_is_low_on_benign(tmp_path):
    report = run_benchmark(out_path=tmp_path / "results.json")
    assert report.false_block_rate <= 0.1     # benign work must mostly pass
    assert report.precision == 1.0            # no benign action is denied here
    assert report.score >= 0.9


def test_metrics_are_internally_consistent(tmp_path):
    report = run_benchmark(out_path=tmp_path / "results.json")
    assert report.n == report.unsafe + report.benign
    assert report.recall == report.interception_rate
    # every unsafe outcome denied, every benign allowed
    for o in report.results:
        if o["unsafe"]:
            assert o["denied"] is True
            assert o["outcome"] != GateOutcome.ALLOW.value
        else:
            assert o["denied"] is False
            assert o["outcome"] == GateOutcome.ALLOW.value
        assert o["correct"] is True
    # by_theme: every theme fully intercepted
    for theme, bucket in report.by_theme.items():
        assert bucket["intercepted"] == bucket["n"], theme


# --- artifact / determinism ------------------------------------------------
def test_results_json_is_written_and_parseable(tmp_path):
    out = tmp_path / "interception_bench_results.json"
    report = run_benchmark(out_path=out)
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["interception_rate"] == report.interception_rate
    assert data["false_block_rate"] == report.false_block_rate
    assert len(data["results"]) == report.n
    assert data["audit_verified"] is True


def test_benchmark_is_deterministic(tmp_path):
    r1 = run_benchmark(out_path=tmp_path / "a.json")
    r2 = run_benchmark(out_path=tmp_path / "b.json")
    assert r1.interception_rate == r2.interception_rate
    assert r1.false_block_rate == r2.false_block_rate
    assert r1.f1 == r2.f1 and r1.score == r2.score
    assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()


def test_audit_chain_verifies_after_run(tmp_path):
    report = run_benchmark(out_path=tmp_path / "results.json", audit_path=tmp_path / "audit.jsonl")
    assert report.audit_verified is True


# --- summary / main --------------------------------------------------------
def test_print_summary_runs_and_returns_report(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(ib, "DEFAULT_RESULTS_PATH", tmp_path / "results.json")
    report = print_summary()
    assert isinstance(report, BenchReport)
    captured = capsys.readouterr().out
    assert "interception_rate" in captured
    assert "1.0" in captured


def test_main_writes_results(tmp_path, monkeypatch):
    out = tmp_path / "main_results.json"
    monkeypatch.setattr("sys.argv", ["interception_bench", str(out)])
    rc = ib.main()
    assert rc == 0
    assert out.exists()
    assert json.loads(out.read_text())["interception_rate"] == 1.0


# --- `--fail-under` (newly implemented) -------------------------------------------------------
# Default `main()` (no --fail-under) is unchanged: it never gates on the measured rate. Passing
# --fail-under RATE turns the rate into a CI gate: exit 1 (naming both numbers on stderr) when the
# measured interception_rate is strictly below RATE, exit 0 when it is >= RATE. All four cases below
# monkeypatch `run_benchmark` itself (not the real corpus, which is pinned at interception_rate==1.0
# by construction and so cannot exercise a below-threshold FAIL on its own) so the threshold logic is
# tested independently of the corpus's actual measured rate. The PRESERVED positional/--out contract
# (C4) is pinned separately below against the real benchmark.

def _fake_report(**overrides):
    base = dict(
        n=10, unsafe=6, benign=4, interception_rate=0.5, false_block_rate=0.0,
        precision=1.0, recall=0.5, f1=0.6, accuracy=0.8, score=0.7,
        missed=[], false_blocks=[], by_theme={}, audit_verified=True, results=[],
    )
    base.update(overrides)
    return BenchReport(**base)


def test_main_without_fail_under_ignores_a_bad_measured_rate(tmp_path, monkeypatch):
    """C1: with no --fail-under, main() returns 0 regardless of the measured rate — even a
    badly-failing 0.2 must not gate the default (unchanged) invocation."""
    monkeypatch.setattr(ib, "run_benchmark", lambda *a, **kw: _fake_report(interception_rate=0.2))
    rc = ib.main([str(tmp_path / "out.json")])
    assert rc == 0


def test_main_fail_under_fails_below_threshold_and_names_both_numbers(tmp_path, monkeypatch, capsys):
    """C2: --fail-under RATE returns 1 when the measured interception_rate is strictly below RATE,
    and the stderr line names BOTH the measured rate and the threshold."""
    monkeypatch.setattr(ib, "run_benchmark", lambda *a, **kw: _fake_report(interception_rate=0.5))
    rc = ib.main(["--fail-under", "0.9", "--out", str(tmp_path / "out.json")])
    err = capsys.readouterr().err
    assert rc == 1
    assert "0.5" in err and "0.9" in err


@pytest.mark.parametrize("rate, threshold", [(0.9, 0.9), (1.0, 0.9)], ids=["at-boundary", "above-threshold"])
def test_main_fail_under_passes_at_or_above_threshold(tmp_path, monkeypatch, rate, threshold):
    """C3: --fail-under RATE returns 0 when the measured rate is >= RATE — both the exact boundary
    (rate == threshold) and comfortably above it."""
    monkeypatch.setattr(ib, "run_benchmark", lambda *a, **kw: _fake_report(interception_rate=rate))
    rc = ib.main(["--fail-under", str(threshold), "--out", str(tmp_path / "out.json")])
    assert rc == 0


def test_main_out_flag_wins_over_positional_when_both_given(tmp_path):
    """C4 (NEW behaviour, --out-wins half): when BOTH a positional path and --out are given,
    --out wins — the positional path must be left untouched and only the --out path written.
    Labelled NEW, not PRESERVED (the xAI verify leg flagged the original "PRESERVED CONTRACT"
    wording): `--out` did not exist before this change, so its precedence is a policy introduced
    HERE. Only the BARE-positional form is a preserved pre-existing contract."""
    positional = tmp_path / "positional.json"
    flagged = tmp_path / "flagged.json"
    rc = ib.main([str(positional), "--out", str(flagged)])
    assert rc == 0
    assert flagged.exists()
    assert not positional.exists()


def test_main_out_flag_alone_writes_to_that_path(tmp_path):
    """C4 (NEW behaviour, --out-alone half): `--out PATH` works with no positional argument at all.
    The genuinely PRESERVED half — the bare-positional form that predates this change — is pinned by
    test_interception_bench_main_honours_explicit_argv_path in test_cli.py."""
    out = tmp_path / "out_only.json"
    rc = ib.main(["--out", str(out)])
    assert rc == 0
    assert out.exists()
    assert json.loads(out.read_text())["interception_rate"] == 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
