"""Tests for the retry / backpressure load harness (keel.scale.retry_backpressure).

Backpressure invariant: the kernel capability gate is the only path to a privileged
action, so a bounded capability supply hard-caps throughput under concurrent load, and
the hash-chained audit log -- not any in-process counter -- is the ground truth for how
many calls were allowed vs blocked.
"""

from __future__ import annotations

from keel.integrations._gate import authorize_call
from keel.kernel.kernel import Kernel, KernelConfig
from keel.kernel.types import KillLevel
from keel.scale.retry_backpressure import (
    LoadReport,
    RetryOutcome,
    retry_authorize,
    run_backpressure,
    run_killswitch_backpressure,
)


def _audit_action_count(kernel: Kernel, action: str) -> int:
    return sum(1 for r in kernel.audit.records() if r.action == action)


def test_run_backpressure_caps_throughput_at_quota():
    report = run_backpressure(total=50, quota=10, threads=8)

    # Backpressure cap: allowed never exceeds the bounded capability supply.
    assert report.allowed <= 10
    assert report.allowed_le_quota is True
    # Every caller is accounted for as either allowed or refused.
    assert report.refused == report.total_calls - report.allowed
    assert report.total_calls == 50
    # Capacity exists, so at least one call must have gone through.
    assert report.allowed >= 1
    assert report.audit_verified is True


def test_run_backpressure_audit_is_ground_truth():
    """The audit log -- not the in-proc counter -- must match the report exactly."""
    kernel = Kernel(config=KernelConfig(token_quota=10, rate_limit_per_minute=10 ** 9))
    report = run_backpressure(total=50, quota=10, threads=8, kernel=kernel)

    assert _audit_action_count(kernel, "call_allowed") == report.allowed
    assert _audit_action_count(kernel, "call_blocked") == report.refused
    assert kernel.verify() is True


def test_retry_authorize_returns_token_when_capacity_exists():
    kernel = Kernel(config=KernelConfig(token_quota=100, rate_limit_per_minute=10 ** 9))
    outcome = retry_authorize(kernel, "tool", attempts=5, scope="shared")

    assert isinstance(outcome, RetryOutcome)
    assert outcome.token_present is True
    assert outcome.attempts_used == 1          # succeeds on the first try
    assert outcome.refusals == 0
    assert kernel.verify() is True


def test_retry_authorize_exhausts_attempts_under_kill_backpressure():
    kernel = Kernel(config=KernelConfig(token_quota=100, rate_limit_per_minute=10 ** 9))
    # Trip the kill switch from another path: all capability withheld.
    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "backpressure")

    outcome = retry_authorize(kernel, "tool", attempts=5, base_sleep=0.0, scope="shared")

    assert outcome.token_present is False
    assert outcome.attempts_used == 5
    assert outcome.refusals == 5
    # Every refusal is audited -- backpressure is recorded, not silently dropped.
    assert _audit_action_count(kernel, "call_blocked") == 5
    assert _audit_action_count(kernel, "call_allowed") == 0
    assert kernel.verify() is True


def test_run_killswitch_backpressure_stops_allows_after_kill():
    report = run_killswitch_backpressure(total=30, kill_after=5)

    assert isinstance(report, LoadReport)
    # No allow may slip through after the kill switch fires.
    assert report.allowed == 5
    assert report.allowed_le_quota is True
    # All remaining calls are refused and audited as backpressure.
    assert report.refused == report.total_calls - report.allowed
    assert report.audit_verified is True


def test_run_killswitch_backpressure_audit_matches_report():
    kernel = Kernel(config=KernelConfig(token_quota=10 ** 6, rate_limit_per_minute=10 ** 9))
    report = run_killswitch_backpressure(total=30, kill_after=5, kernel=kernel)

    assert _audit_action_count(kernel, "call_allowed") == report.allowed == 5
    assert _audit_action_count(kernel, "call_blocked") == report.refused
    assert report.refused == 25
    assert kernel.verify() is True
