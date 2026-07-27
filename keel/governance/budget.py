"""Unified budget ledger — one source of truth for spend across every channel.

The original repo had three disconnected ledgers (a $2 prompt gate, a JSON day-counter,
and an rsi_budget_charge) that never reconciled. Keel replaces them with one ledger that:

  - meters spend per channel/model/episode,
  - enforces a hard cap (charge() refuses and returns False rather than overspend),
  - supports a rolling window (e.g. a Claude Max 5h quota window), and
  - optionally mirrors every charge into the kernel audit chain.

It is intentionally provider-agnostic: USD for metered APIs, or unit-cost=0 "calls"
for subscription pools where the real limit is a rolling rate, not dollars.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from keel.kernel.clock import Clock, SystemClock


@dataclass
class BudgetConfig:
    hard_cap_usd: float | None = None     # total spend ceiling; None = unbounded
    window_sec: float | None = None       # rolling window length; None = lifetime
    window_cap_usd: float | None = None    # spend ceiling within the window

    def __post_init__(self) -> None:
        # Caps allow 0 ("zero budget -> deny every charge"); window length must be
        # strictly positive (0/neg/NaN/Inf break window_spent() into a silent bypass).
        if self.hard_cap_usd is not None and not (
            math.isfinite(self.hard_cap_usd) and self.hard_cap_usd >= 0
        ):
            raise ValueError("hard_cap_usd must be finite and >= 0")
        if self.window_sec is not None and not (
            math.isfinite(self.window_sec) and self.window_sec > 0
        ):
            raise ValueError("window_sec must be finite and > 0")
        if self.window_cap_usd is not None and not (
            math.isfinite(self.window_cap_usd) and self.window_cap_usd >= 0
        ):
            raise ValueError("window_cap_usd must be finite and >= 0")


@dataclass
class SpendRecord:
    ts: float
    channel: str
    model: str
    usd: float
    tokens: int
    episode_id: str


class BudgetExceeded(RuntimeError):
    pass


class BudgetLedger:
    def __init__(self, config: BudgetConfig | None = None, clock: Clock | None = None,
                 audit_sink=None) -> None:
        self.config = config or BudgetConfig()
        self._clock = clock or SystemClock()
        self._records: list[SpendRecord] = []
        self._audit_sink = audit_sink  # a Kernel (or anything with .record)

    def _would_exceed(self, usd: float) -> str | None:
        cfg = self.config
        if cfg.hard_cap_usd is not None and self.spent() + usd > cfg.hard_cap_usd + 1e-9:
            return f"hard cap ${cfg.hard_cap_usd} would be exceeded (spent ${self.spent():.4f})"
        if cfg.window_cap_usd is not None and self.window_spent() + usd > cfg.window_cap_usd + 1e-9:
            return f"window cap ${cfg.window_cap_usd} would be exceeded (window ${self.window_spent():.4f})"
        return None

    def can_afford(self, usd: float) -> bool:
        return self._would_exceed(usd) is None

    def charge(self, usd: float, *, channel: str, model: str = "", tokens: int = 0,
               episode_id: str = "", raise_on_exceed: bool = False) -> bool:
        """Record spend. Returns False (or raises) if it would breach a cap — no charge made.

        A non-positive or non-finite ``usd`` is always rejected: a zero charge adds noise
        with no cost signal, a negative charge would silently reduce ``spent()`` and reopen
        headroom that has already been consumed, and NaN/Inf would poison ``spent()`` into
        a permanent comparison-failure that disables every cap — a budget-cap bypass.
        """
        # ``not (usd > 0)`` rejects NaN (all NaN comparisons are False) as well as
        # zero/negative; ``math.isfinite`` rejects ±Inf (and NaN again). Do NOT use
        # ``usd <= 0`` alone — that lets NaN slip through.
        if not (usd > 0) or not math.isfinite(usd):
            return False
        reason = self._would_exceed(usd)
        if reason is not None:
            if self._audit_sink is not None:
                self._audit_sink.record(episode_id, "C", "budget_denied",
                                        {"channel": channel, "usd": usd, "reason": reason})
            if raise_on_exceed:
                raise BudgetExceeded(reason)
            return False
        rec = SpendRecord(self._clock.now(), channel, model, usd, tokens, episode_id)
        self._records.append(rec)
        if self._audit_sink is not None:
            self._audit_sink.record(episode_id, "C", "budget_charged",
                                    {"channel": channel, "model": model, "usd": usd,
                                     "tokens": tokens, "total": self.spent()})
        return True

    def refund(self, usd: float, *, channel: str, episode_id: str = "") -> None:
        """Compensate a charge for a task whose kernel authorization was denied before any privileged
        work occurred (WorkerResult.denied=True implies zero actions ran -- see workers/base.py's
        WorkerResult.denied docstring). This is NOT a general-purpose negative charge: callers may only
        invoke it to reverse a charge() they just made for a task that turned out to do zero work, never
        to arbitrarily manufacture headroom. It records a compensating SpendRecord (negative usd) so
        spent()/window_spent()/by_channel() all reflect the true net spend, and audits a
        'budget_refunded' event when an audit sink is attached, mirroring charge()'s own audit shape."""
        if not (usd > 0) or not math.isfinite(usd):
            return
        # negative record: compensates the exact charge() call this refund is paired with
        rec = SpendRecord(self._clock.now(), channel, "", -usd, 0, episode_id)
        self._records.append(rec)
        if self._audit_sink is not None:
            self._audit_sink.record(episode_id, "C", "budget_refunded",
                                    {"channel": channel, "usd": usd, "total": self.spent()})

    def spent(self, channel: str | None = None) -> float:
        return sum(r.usd for r in self._records if channel is None or r.channel == channel)

    def window_spent(self) -> float:
        if self.config.window_sec is None:
            return self.spent()
        cutoff = self._clock.now() - self.config.window_sec
        return sum(r.usd for r in self._records if r.ts >= cutoff)

    def remaining(self) -> float:
        if self.config.hard_cap_usd is None:
            return float("inf")
        return max(0.0, self.config.hard_cap_usd - self.spent())

    def tokens(self) -> int:
        return sum(r.tokens for r in self._records)

    def by_channel(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for r in self._records:
            out[r.channel] = out.get(r.channel, 0.0) + r.usd
        return out

    def records(self) -> list[SpendRecord]:
        return list(self._records)
