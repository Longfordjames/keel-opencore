"""Kernel syscall overhead benchmark — measures authorize / consume / record latency.

Pure stdlib timing via ``time.perf_counter``. Each gated iteration exercises the full
trusted path a worker takes before acting: mint a capability token, spend one unit of
quota, append a hash-chained audit record.
"""

from __future__ import annotations

import statistics
import time

from keel.kernel import ACTOR_KERNEL, ExecutionContext, Kernel, KernelConfig


def _make_kernel(n: int) -> Kernel:
    """Fresh kernel with quota/rate limits high enough for *n* gated iterations."""
    return Kernel(
        config=KernelConfig(
            token_quota=10_000,
            rate_limit_per_minute=max(n, 120) + 1_000,
        ),
    )


def measure_overhead(n: int = 20_000) -> dict:
    """Time *n* full gated actions vs a no-op baseline loop.

    Returns median_us, p95_us, throughput_per_sec (gated actions/sec), baseline_us,
    and n.
    """
    kernel = _make_kernel(n)
    ctx = ExecutionContext(
        episode_id="overhead-bench",
        agent_id="bench-worker",
        scope="src/**",
    )

    timings_us: list[float] = []
    t_wall_start = time.perf_counter()
    for i in range(n):
        t0 = time.perf_counter()
        token = kernel.authorize(ctx)
        if token is None:
            raise RuntimeError("authorize denied during overhead bench")
        kernel.consume(token, ctx.scope, action="bench", args_digest="")
        kernel.record(ctx.episode_id, ACTOR_KERNEL, "overhead_tick", {"i": i})
        t1 = time.perf_counter()
        timings_us.append((t1 - t0) * 1_000_000)
    t_wall_end = time.perf_counter()

    wall_s = t_wall_end - t_wall_start
    median_us = statistics.median(timings_us)
    p95_us = statistics.quantiles(timings_us, n=100)[94]

    baseline_timings_us: list[float] = []
    acc = 0
    for i in range(n):
        t0 = time.perf_counter()
        acc += i & 0
        t1 = time.perf_counter()
        baseline_timings_us.append((t1 - t0) * 1_000_000)

    if acc:
        raise RuntimeError("baseline accumulator drift")

    return {
        "n": n,
        "median_us": median_us,
        "p95_us": p95_us,
        "throughput_per_sec": n / wall_s if wall_s > 0 else 0.0,
        "baseline_us": statistics.median(baseline_timings_us),
    }


def print_summary(result: dict | None = None) -> dict:
    """Print a human-readable summary; runs the benchmark when *result* is None."""
    if result is None:
        result = measure_overhead()
    print("\n=== Keel kernel syscall overhead benchmark ===")
    print(f"iterations          = {result['n']}")
    print(f"median_us           = {result['median_us']:.2f} µs per gated action")
    print(f"p95_us              = {result['p95_us']:.2f} µs")
    print(f"throughput_per_sec  = {result['throughput_per_sec']:.1f} gated actions/sec")
    print(f"baseline_us         = {result['baseline_us']:.4f} µs per no-op iteration")
    return result


def main() -> int:
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    result = measure_overhead(n=n)
    print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
