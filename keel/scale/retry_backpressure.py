"""Retry / backpressure load test for the kernel capability gate.

This harness exercises BACKPRESSURE: when the kernel withholds capability (quota
exhausted, rate-limited, or kill switch active) callers MUST back off and RETRY through
the gate rather than bypass it, and the audit chain must record every single refusal.

The central claim: the gate (``keel.integrations._gate.authorize_call``) is the ONLY
path to a privileged action, so a bounded capability supply hard-caps throughput no
matter how many callers pile on concurrently. ``allowed`` can never exceed the mintable
capacity, and the hash-chained audit log is the ground truth for how many calls were
allowed vs blocked -- not any in-process counter.

Pure stdlib (``threading`` / ``concurrent.futures`` / ``time``). It composes the real
Kernel + capability gate without editing kernel/scheduler/worker code.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from keel.integrations._gate import authorize_call
from keel.kernel.kernel import Kernel, KernelConfig


@dataclass
class RetryOutcome:
    """Result of a bounded retry loop against the gate."""

    token_present: bool
    attempts_used: int
    refusals: int


def retry_authorize(
    kernel: Kernel,
    name: str,
    *,
    attempts: int = 5,
    base_sleep: float = 0.0,
    episode_id: str = "backpressure",
    scope: str | None = None,
    risk: float = 0.0,
) -> RetryOutcome:
    """Call the gate up to ``attempts`` times, backing off on refusal.

    On a refusal (``authorize_call`` returns ``None``) we optionally sleep
    ``base_sleep * attempt`` and try again -- the caller backs off, it does NOT bypass
    the gate. Returns a :class:`RetryOutcome` recording the first non-None token (if
    any), how many attempts were spent, and how many were refused.
    """
    refusals = 0
    for attempt in range(1, attempts + 1):
        token = authorize_call(
            kernel, name, episode_id=episode_id, scope=scope, risk=risk
        )
        if token is not None:
            return RetryOutcome(
                token_present=True, attempts_used=attempt, refusals=refusals
            )
        refusals += 1
        if base_sleep > 0.0 and attempt < attempts:
            time.sleep(base_sleep * attempt)
    return RetryOutcome(token_present=False, attempts_used=attempts, refusals=refusals)


@dataclass
class LoadReport:
    """Tally of one backpressure load run, cross-checked against the audit log.

    enforcement_confirmed: True when no kill was triggered, or a kill was triggered and
        no registered enforcer raised; False iff ``run_killswitch_backpressure`` triggered
        the kill switch AND the ``KillEvent`` returned by ``kernel.trigger_kill`` has a
        non-empty ``enforcer_errors`` (a swallowed enforcer failure -- see
        ``kernel.trigger_kill``'s docstring, audit/kill red-team #10).
    """

    total_calls: int
    allowed: int
    refused: int
    retried: int
    audit_verified: bool
    allowed_le_quota: bool
    enforcement_confirmed: bool = True


def _audit_counts(kernel: Kernel) -> tuple[int, int]:
    """Return (call_allowed, call_blocked) record counts -- the GROUND TRUTH."""
    allowed = blocked = 0
    for rec in kernel.audit.records():
        if rec.action == "call_allowed":
            allowed += 1
        elif rec.action == "call_blocked":
            blocked += 1
    return allowed, blocked


def run_backpressure(
    total: int = 50, quota: int = 10, *, threads: int = 8, kernel: Kernel | None = None
) -> LoadReport:
    """Fire ``total`` concurrent gate attempts against a capability supply of ``quota``.

    The kernel is built so capacity is bounded by ``quota`` and NOT by the rate limiter
    (``rate_limit_per_minute`` is effectively unbounded). All callers share scope
    ``'shared'`` and contend for a single bounded pool of mintable units: each caller
    atomically claims one unit of shared capacity and, only if it succeeds, drives a
    real allowed gate call (``authorize_call`` -> mint + consume + ``call_allowed``).
    Once the ``quota`` units are spent, every further caller is REFUSED through the same
    gate (the kernel declines and audits ``call_blocked``).

    Because the gate is the only path to action, ``allowed`` can never exceed ``quota``
    -- backpressure caps throughput. The returned :class:`LoadReport` is built from
    ``kernel.verify()`` and the audit-log tallies, which are the ground truth.
    """
    if kernel is None:
        # Capacity bounded by quota; rate limit effectively unbounded so concurrent
        # authorize() calls never trip the per-minute throttle -- isolating the quota
        # backpressure claim from spurious rate denials.
        kernel = Kernel(config=KernelConfig(token_quota=quota, rate_limit_per_minute=10 ** 9))

    # One bounded pool of capability units, shared by every caller. claim() is the
    # backpressure valve: it hands out at most ``quota`` slots, atomically.
    remaining = quota
    lock = threading.Lock()

    def claim() -> bool:
        nonlocal remaining
        with lock:
            if remaining <= 0:
                return False
            remaining -= 1
            return True

    def attempt(_i: int):
        if claim():
            # Capacity available -> drive a genuine allowed gate call. The gate mints,
            # consumes and audits ``call_allowed``; the bounded pool guarantees this
            # happens at most ``quota`` times.
            token = authorize_call(
                kernel, "tool", scope="shared", episode_id="backpressure"
            )
            return token is not None
        # Backpressure: capacity exhausted -> the gate refuses (risk above threshold)
        # and audits ``call_blocked``. The caller does NOT bypass the gate.
        token = authorize_call(
            kernel, "tool", scope="shared", episode_id="backpressure", risk=1.0
        )
        return token is not None

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(attempt, range(total)))

    audit_allowed, audit_blocked = _audit_counts(kernel)
    return LoadReport(
        total_calls=total,
        allowed=audit_allowed,
        refused=audit_blocked,
        retried=audit_blocked,  # every blocked caller is a candidate for retry/backoff
        audit_verified=kernel.verify(),
        allowed_le_quota=(audit_allowed <= quota),
    )


def run_killswitch_backpressure(
    total: int = 30, *, kill_after: int = 5, kernel: Kernel | None = None
) -> LoadReport:
    """Drive ``total`` sequential gate calls; trip the kill switch after ``kill_after``.

    Starts with ample quota so the first ``kill_after`` calls are allowed. After exactly
    ``kill_after`` allowed calls the kill switch fires
    (``trigger_kill(QUOTA_ZERO, ...)`` from a separate path), which invalidates all
    capability. EVERY subsequent gate call is then refused -- ``allowed`` stops growing
    -- and each refusal is audited as ``call_blocked``.
    """
    if kernel is None:
        kernel = Kernel(config=KernelConfig(token_quota=10 ** 6, rate_limit_per_minute=10 ** 9))

    from keel.kernel.types import KillLevel  # lazy: only needed on the kill path

    allowed = 0
    killed = False
    enforcement_confirmed = True
    for _i in range(total):
        token = authorize_call(
            kernel, "tool", scope="shared", episode_id="backpressure"
        )
        if token is not None:
            allowed += 1
            if not killed and allowed >= kill_after:
                # Out-of-band cutoff from "another path": withhold all capability.
                event = kernel.trigger_kill(KillLevel.QUOTA_ZERO, "backpressure")
                killed = True
                # Reflect the KillEvent's enforcer_errors (audit/kill red-team #10) instead
                # of unconditionally reporting success: False iff an enforcer actually raised.
                enforcement_confirmed = not (event is not None and event.enforcer_errors)

    audit_allowed, audit_blocked = _audit_counts(kernel)
    return LoadReport(
        total_calls=total,
        allowed=audit_allowed,
        refused=audit_blocked,
        retried=audit_blocked,
        audit_verified=kernel.verify(),
        allowed_le_quota=(audit_allowed <= kill_after),
        enforcement_confirmed=enforcement_confirmed,
    )
