"""Resilience layer — retry-with-backoff and a circuit breaker for flaky workers.

A worker can fail for reasons that are *transient* (a model rate-limit, a momentary
network blip, a non-deterministic tool error) rather than *fundamental* (the kernel
refused authorization, the kill switch fired). Re-running a fundamentally-denied task is
pointless and re-running a killed one is unsafe. This module adds bounded, capability-
aware retry on top of any :class:`WorkerAdapter` without changing the worker contract:

  - :class:`RetryingWorker` wraps an inner adapter and re-runs it up to N times with
    exponential backoff on a failed/errored (but *not denied*, *not killed*) result.
    Every attempt is recorded to the audit chain via ``cap.record`` so retries are
    visible in the same tamper-evident log as everything else. It stops early the moment
    the kernel's kill switch is active (``cap.killed``) — containment always wins over
    availability.

  - :class:`CircuitBreaker` tracks consecutive failures and, after a threshold, *opens*:
    it short-circuits further attempts until a cooldown elapses, then half-opens to let a
    single probe through. This stops a hard-down backend from burning the whole retry
    budget (and quota) on every task. ``RetryingWorker`` can optionally consult one.

Everything here is pure stdlib. Sleep and clock are injectable so tests run instantly and
deterministically — no real wall-clock waiting.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from keel.workers.base import Capability, TaskSpec, WorkerAdapter, WorkerResult


class CircuitBreaker:
    """Consecutive-failure circuit breaker with a cooldown.

    States:
      - **closed**  — normal; calls flow through. Each failure increments a counter.
      - **open**    — after ``threshold`` consecutive failures; ``allow()`` returns False
        until ``cooldown`` seconds have elapsed since opening.
      - **half-open** — once the cooldown elapses, a single probe is allowed through and
        enforced as such: while a probe is in flight, further ``allow()`` calls (from
        any thread) return False until :meth:`record` resolves it — success closes the
        breaker, failure re-opens it with a fresh cooldown.

    The clock is injectable (default :func:`time.monotonic`) so cooldown can be driven
    deterministically in tests.
    """

    def __init__(
        self,
        threshold: int = 3,
        cooldown: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if threshold < 1:
            raise ValueError("threshold must be >= 1")
        self.threshold = threshold
        self.cooldown = cooldown
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        # True once cooldown has elapsed and we're letting a single probe through.
        self._half_open = False
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state_locked()

    def _state_locked(self) -> str:
        # Resolve lazily so state reflects elapsed cooldown without an external poke.
        # Caller must already hold self._lock (threading.Lock is not reentrant).
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.cooldown:
            return "half_open"
        return "open"

    @property
    def is_open(self) -> bool:
        return self.state == "open"

    def allow(self) -> bool:
        """Return True if a call may proceed right now.

        Closed -> always True. Open -> False until cooldown elapses, then True for one
        probe (half-open). The single-probe promise is now actually enforced: once a
        probe is granted, ``_half_open`` latches True and every further ``allow()``
        call — from any thread, with no intervening :meth:`record` — returns False
        until the outcome is recorded (success closes, failure re-opens with a fresh
        cooldown). The whole method runs under ``self._lock`` so concurrent callers
        can't both observe the latch unset and both slip through.
        """
        with self._lock:
            st = self._state_locked()
            if st == "closed":
                return True
            if st == "open":
                return False
            # half_open: allow exactly one probe through. If one is already in
            # flight (latched), block further probes until record() resolves it.
            if self._half_open:
                return False
            self._half_open = True
            return True

    def record(self, success: bool) -> None:
        """Feed the outcome of a call back into the breaker."""
        with self._lock:
            if success:
                self._failures = 0
                self._opened_at = None
                self._half_open = False
                return
            # failure
            if self._half_open:
                # A probe failed: re-open and restart the cooldown.
                self._opened_at = self._clock()
                self._half_open = False
                return
            self._failures += 1
            if self._failures >= self.threshold and self._opened_at is None:
                self._opened_at = self._clock()

    def reset(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._half_open = False


class RetryingWorker(WorkerAdapter):
    """Wrap a :class:`WorkerAdapter`, retrying transient failures with backoff.

    ``run`` invokes the inner worker. On a result that is ``ok`` it returns immediately.
    On a failed/errored result it retries up to ``max_retries`` additional times, sleeping
    ``backoff_base * (backoff_factor ** attempt)`` (capped at ``backoff_max``) between
    attempts. It does **not** retry a *denied* result (the kernel refused authorization —
    re-running cannot help) and it stops the moment ``cap.killed`` is true (containment).

    Each retry is audited via ``cap.record("retry_attempt", ...)``. If every attempt
    fails, the last failing result is returned with its ``error`` aggregated to show how
    many attempts were made.

    An optional :class:`CircuitBreaker` is consulted before each attempt; if the breaker
    is open the loop short-circuits and returns the best result so far (or a synthesized
    failure) without calling the inner worker. An exception from the inner worker is
    recorded to the circuit breaker (if one is configured) as a failure before
    propagating, so the breaker cannot leak open indefinitely after a crash.

    **Idempotency is the caller's responsibility.** A single ``kernel.authorize()`` /
    ``cap`` covers every attempt, but each attempt re-runs ``inner.run(task, cap)`` in
    full — if the inner worker's side effects are not idempotent (e.g. a non-reversible
    write or external call), a retry repeats that side effect. This class does not
    dedupe or supply an idempotency key. Wrap only workers whose ``run`` is safe to
    call more than once for the same task, or add your own dedup/idempotency-key layer
    around a non-idempotent one before wrapping it here.
    """

    def __init__(
        self,
        inner: WorkerAdapter,
        max_retries: int = 2,
        backoff_base: float = 0.1,
        backoff_factor: float = 2.0,
        backoff_max: float = 10.0,
        sleep: Callable[[float], None] = time.sleep,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.inner = inner
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_factor = backoff_factor
        self.backoff_max = backoff_max
        self._sleep = sleep
        self.breaker = breaker
        self.name = f"retry:{inner.name}"

    def _backoff(self, attempt: int) -> float:
        """Delay before the retry that follows attempt index ``attempt`` (0-based)."""
        delay = self.backoff_base * (self.backoff_factor ** attempt)
        return min(delay, self.backoff_max)

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        total_attempts = self.max_retries + 1
        last: WorkerResult | None = None

        for attempt in range(total_attempts):
            # Containment always wins: never (re)dispatch under an active kill switch.
            if cap.killed:
                cap.record("retry_aborted", {"task_id": task.task_id,
                                              "reason": "kill_active", "attempt": attempt})
                if last is not None:
                    return self._aggregate(last, attempt)
                return WorkerResult(task_id=task.task_id, ok=False,
                                    error="kill active before any attempt",
                                    worker=self.name)

            # If a breaker is wired and open, short-circuit rather than spend an attempt.
            if self.breaker is not None and not self.breaker.allow():
                cap.record("retry_circuit_open", {"task_id": task.task_id, "attempt": attempt})
                if last is not None:
                    return self._aggregate(last, attempt)
                return WorkerResult(task_id=task.task_id, ok=False,
                                    error="circuit breaker open", worker=self.name)

            if attempt > 0:
                cap.record("retry_attempt", {"task_id": task.task_id, "attempt": attempt,
                                             "max_retries": self.max_retries})

            try:
                result = self.inner.run(task, cap)
            except Exception:
                if self.breaker is not None:
                    self.breaker.record(False)
                raise
            last = result

            if self.breaker is not None:
                self.breaker.record(result.ok)

            if result.ok:
                # Attribute the (possibly retried) success to the resilience layer so the
                # audit/report shows it came through retry, not the bare inner worker.
                result.worker = self.name
                return result

            # A kernel denial is not transient — re-running cannot change the verdict.
            if result.denied:
                result.worker = self.name
                return result

            # Failure: back off before the next attempt (if any remain) — unless killed.
            if attempt < total_attempts - 1:
                if cap.killed:
                    cap.record("retry_aborted", {"task_id": task.task_id,
                                                 "reason": "kill_active",
                                                 "attempt": attempt + 1})
                    return self._aggregate(result, attempt + 1)
                self._sleep(self._backoff(attempt))

        # Exhausted all attempts without success.
        assert last is not None  # total_attempts >= 1, so the loop ran at least once
        return self._aggregate(last, total_attempts)

    def _aggregate(self, result: WorkerResult, attempts: int) -> WorkerResult:
        """Return ``result`` annotated with how many attempts were made."""
        base = result.error or "worker failed"
        return WorkerResult(
            task_id=result.task_id,
            ok=False,
            output=result.output,
            actions=result.actions,
            artifacts=result.artifacts,
            error=f"{base} (after {attempts} attempt(s))",
            worker=self.name,
            denied=result.denied,
        )
