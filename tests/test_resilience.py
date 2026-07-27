"""Tests for the resilience layer: RetryingWorker + CircuitBreaker.

Every worker is driven with a REAL Kernel + Capability built exactly the way the
scheduler builds them: Capability(kernel, kernel.authorize(ctx), scope). Sleep and the
breaker clock are injected so the suite is instant and deterministic.
"""

from __future__ import annotations

import pytest

from keel.kernel import Kernel
from keel.kernel.types import ExecutionContext, KillLevel
from keel.resilience import CircuitBreaker, RetryingWorker
from keel.workers.base import Capability, TaskSpec, WorkerAdapter, WorkerResult


# --- helpers ---------------------------------------------------------------

def _cap(kernel: Kernel, scope: str = "out/**", *, episode_id: str = "ep-res", quota: int = 10):
    """Build a real Capability the same way Scheduler._run_one does."""
    ctx = ExecutionContext(
        episode_id=episode_id,
        agent_id="t1",
        scope=scope,
        risk_snapshot=kernel.risk_state,
    )
    token = kernel.authorize(ctx, quota=quota)
    assert token is not None
    return Capability(kernel, token, scope)


def _audit_actions(kernel: Kernel) -> list[str]:
    return [r.action for r in kernel.audit.records()]


class FlakyWorker(WorkerAdapter):
    """Fails its first ``fail_times`` calls, then succeeds. Counts every invocation."""

    name = "flaky"

    def __init__(self, fail_times: int, spend_each: bool = False) -> None:
        self.fail_times = fail_times
        self.spend_each = spend_each
        self.calls = 0

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        self.calls += 1
        if self.spend_each:
            cap.spend()
        if self.calls <= self.fail_times:
            return WorkerResult(task_id=task.task_id, ok=False,
                                error=f"transient failure #{self.calls}", worker=self.name)
        return WorkerResult(task_id=task.task_id, ok=True,
                            output="recovered", worker=self.name)


class AlwaysDeniedWorker(WorkerAdapter):
    name = "denied"

    def __init__(self) -> None:
        self.calls = 0

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        self.calls += 1
        return WorkerResult(task_id=task.task_id, ok=False, denied=True,
                            error="kernel refused authorization", worker=self.name)


# --- name wiring -----------------------------------------------------------

def test_name_is_prefixed():
    inner = FlakyWorker(fail_times=0)
    rw = RetryingWorker(inner)
    assert rw.name == "retry:flaky"


# --- fails twice then succeeds: retried to success -------------------------

def test_fails_twice_then_succeeds_is_retried():
    kernel = Kernel()
    cap = _cap(kernel)
    sleeps: list[float] = []

    inner = FlakyWorker(fail_times=2)
    rw = RetryingWorker(inner, max_retries=3, sleep=sleeps.append)
    task = TaskSpec("t1", "ep-res", "do work", scope="out/**")

    result = rw.run(task, cap)

    assert result.ok is True
    assert result.output == "recovered"
    assert result.worker == "retry:flaky"
    assert inner.calls == 3  # 1 initial + 2 retries

    # Two retries were attempted -> two backoff sleeps, two audited retry_attempt events.
    assert len(sleeps) == 2
    assert sleeps == sorted(sleeps)  # exponential -> non-decreasing
    assert sleeps[1] > sleeps[0]
    actions = _audit_actions(kernel)
    assert actions.count("retry_attempt") == 2
    assert kernel.verify()


# --- always fails: exhausts retries, ok=False, attempts recorded -----------

def test_always_fails_exhausts_retries():
    kernel = Kernel()
    cap = _cap(kernel)
    sleeps: list[float] = []

    inner = FlakyWorker(fail_times=99)  # never succeeds
    rw = RetryingWorker(inner, max_retries=2, sleep=sleeps.append)
    task = TaskSpec("t1", "ep-res", "do work", scope="out/**")

    result = rw.run(task, cap)

    assert result.ok is False
    assert inner.calls == 3  # 1 initial + 2 retries
    assert "attempt" in (result.error or "")
    assert "3 attempt" in (result.error or "")  # aggregated count
    assert result.worker == "retry:flaky"
    # backoff slept once per retry (not after the final failure)
    assert len(sleeps) == 2
    assert _audit_actions(kernel).count("retry_attempt") == 2
    assert kernel.verify()


def test_zero_retries_runs_once():
    kernel = Kernel()
    cap = _cap(kernel)
    inner = FlakyWorker(fail_times=99)
    rw = RetryingWorker(inner, max_retries=0, sleep=lambda s: None)
    result = rw.run(TaskSpec("t1", "ep-res", "x", scope="out/**"), cap)
    assert result.ok is False
    assert inner.calls == 1
    assert "1 attempt" in (result.error or "")


# --- denied results are not retried ----------------------------------------

def test_denied_is_not_retried():
    kernel = Kernel()
    cap = _cap(kernel)
    sleeps: list[float] = []
    inner = AlwaysDeniedWorker()
    rw = RetryingWorker(inner, max_retries=5, sleep=sleeps.append)

    result = rw.run(TaskSpec("t1", "ep-res", "x", scope="out/**"), cap)

    assert result.ok is False
    assert result.denied is True
    assert inner.calls == 1      # denial short-circuits — no retry
    assert sleeps == []
    assert "retry_attempt" not in _audit_actions(kernel)


# --- killed kernel stops retries -------------------------------------------

def test_killed_kernel_stops_retries():
    kernel = Kernel()
    cap = _cap(kernel)
    sleeps: list[float] = []

    # Worker fails, and on each failed call we kill the kernel so the next retry aborts.
    class FailThenKill(WorkerAdapter):
        name = "failkill"

        def __init__(self) -> None:
            self.calls = 0

        def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
            self.calls += 1
            kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator")
            return WorkerResult(task_id=task.task_id, ok=False,
                                error="boom", worker=self.name)

    inner = FailThenKill()
    rw = RetryingWorker(inner, max_retries=5, sleep=sleeps.append)
    result = rw.run(TaskSpec("t1", "ep-res", "x", scope="out/**"), cap)

    assert result.ok is False
    # Ran once, failed, kill flipped -> backoff abort, no second dispatch.
    assert inner.calls == 1
    assert sleeps == []          # never slept because we aborted before backoff
    assert "retry_aborted" in _audit_actions(kernel)
    assert kernel.verify()


def test_killed_before_any_attempt():
    kernel = Kernel()
    cap = _cap(kernel)
    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator")
    inner = FlakyWorker(fail_times=0)
    rw = RetryingWorker(inner, max_retries=3, sleep=lambda s: None)
    result = rw.run(TaskSpec("t1", "ep-res", "x", scope="out/**"), cap)
    assert result.ok is False
    assert inner.calls == 0
    assert "kill active" in (result.error or "")


# --- CircuitBreaker: opens after threshold, recovers after cooldown --------

def test_circuit_breaker_opens_and_recovers():
    clock = {"t": 0.0}
    cb = CircuitBreaker(threshold=3, cooldown=10.0, clock=lambda: clock["t"])

    assert cb.allow() is True
    assert cb.state == "closed"

    # Three consecutive failures -> open.
    cb.record(False)
    cb.record(False)
    assert cb.state == "closed"   # still under threshold
    cb.record(False)
    assert cb.state == "open"
    assert cb.is_open is True
    assert cb.allow() is False    # short-circuited while open

    # Cooldown not yet elapsed -> still open.
    clock["t"] = 5.0
    assert cb.allow() is False

    # Cooldown elapses -> half-open: exactly one probe allowed.
    clock["t"] = 10.0
    assert cb.state == "half_open"
    assert cb.allow() is True

    # A successful probe closes the breaker and resets the failure count.
    cb.record(True)
    assert cb.state == "closed"
    assert cb.allow() is True


def test_circuit_breaker_probe_failure_reopens():
    clock = {"t": 0.0}
    cb = CircuitBreaker(threshold=2, cooldown=10.0, clock=lambda: clock["t"])
    cb.record(False)
    cb.record(False)
    assert cb.is_open

    clock["t"] = 10.0           # cooldown elapsed -> half-open
    assert cb.allow() is True   # probe allowed
    cb.record(False)            # probe fails -> re-open, cooldown restarts
    assert cb.is_open is True
    assert cb.allow() is False

    clock["t"] = 20.0           # second cooldown elapsed
    assert cb.allow() is True


def test_circuit_breaker_threshold_validation():
    with pytest.raises(ValueError):
        CircuitBreaker(threshold=0)


# --- RetryingWorker + CircuitBreaker integration ---------------------------

def test_retry_short_circuits_when_breaker_open():
    kernel = Kernel()
    cap = _cap(kernel)
    clock = {"t": 0.0}
    cb = CircuitBreaker(threshold=2, cooldown=10.0, clock=lambda: clock["t"])
    # Pre-open the breaker.
    cb.record(False)
    cb.record(False)
    assert cb.is_open

    inner = FlakyWorker(fail_times=0)  # would succeed if ever called
    rw = RetryingWorker(inner, max_retries=3, sleep=lambda s: None, breaker=cb)
    result = rw.run(TaskSpec("t1", "ep-res", "x", scope="out/**"), cap)

    assert result.ok is False
    assert inner.calls == 0     # breaker prevented any dispatch
    assert "circuit breaker open" in (result.error or "")
    assert "retry_circuit_open" in _audit_actions(kernel)


def test_breaker_records_success_through_retrying_worker():
    kernel = Kernel()
    cap = _cap(kernel)
    cb = CircuitBreaker(threshold=3, cooldown=10.0, clock=lambda: 0.0)
    inner = FlakyWorker(fail_times=2)
    rw = RetryingWorker(inner, max_retries=3, sleep=lambda s: None, breaker=cb)

    result = rw.run(TaskSpec("t1", "ep-res", "x", scope="out/**"), cap)

    assert result.ok is True
    # Two failures then a success fed the breaker; the success reset it to closed.
    assert cb.state == "closed"
    assert cb.allow() is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
