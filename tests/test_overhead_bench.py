"""Fast contract tests for the kernel syscall overhead benchmark."""

from __future__ import annotations

from keel.experiments.overhead_bench import measure_overhead, print_summary

EXPECTED_KEYS = frozenset({"n", "median_us", "p95_us", "throughput_per_sec", "baseline_us"})


def test_measure_overhead_returns_expected_keys_and_positive_metrics():
    result = measure_overhead(n=200)
    assert EXPECTED_KEYS <= result.keys()
    assert result["n"] == 200
    assert result["median_us"] > 0
    assert result["p95_us"] > 0
    assert result["throughput_per_sec"] > 0
    assert result["baseline_us"] >= 0


def test_print_summary_accepts_precomputed_result(capsys):
    result = measure_overhead(n=50)
    print_summary(result)
    out = capsys.readouterr().out
    assert "kernel syscall overhead" in out.lower()
    assert "median_us" in out
