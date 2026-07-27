#!/usr/bin/env python3
"""Keel full tour — one runnable onboarding demo of the security-kernel agent OS.

Run:
    PYTHONPATH=. .venv/bin/python examples/full_tour.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from keel.experiments.interception_bench import run_benchmark
from keel.improve import ImproveLoop
from keel.kernel import AuditChain, Kernel, KillLevel
from keel.kernel.signing import external_verify, sign_checkpoint
from keel.observe import AuditReader, render_timeline, run_metrics
from keel.runtime.orchestrator import Orchestrator, build_default
from keel.scheduler.commander import Commander
from keel.scheduler.scheduler import Scheduler
from keel.workers.local_stub import StubWorker

GOAL = "onboarding tour: build a tiny helper module"
HMAC_KEY = "tour-signing-key"


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def main() -> int:
    audit_dir = Path(tempfile.mkdtemp(prefix="keel-full-tour-"))
    audit_path = audit_dir / "run.jsonl"
    print(f"audit dir: {audit_dir}")

    # 1) Orchestrate a goal through the default stack.
    section("1) ORCHESTRATE — build_default + StubWorker")
    orch = build_default(audit_path=audit_path, worker=StubWorker(actions_per_task=2))
    report = orch.run(GOAL)
    print(report.summary())

    # 2) Read-only observability over the persisted chain.
    section("2) OBSERVE — run_metrics + timeline")
    reader = AuditReader.load(audit_path)
    metrics = run_metrics(reader.records)
    print(f"records={metrics['total_records']} episodes={metrics['distinct_episodes']} "
          f"tokens_issued={metrics['tokens_issued']} denials={metrics['denials']}")
    print("timeline (first 5 lines):")
    for line in render_timeline(reader.records).splitlines()[:5]:
        print(f"  {line}")

    # 3) Verify the hash-chained audit log (live + reload from disk).
    section("3) VERIFY — hash-chained audit")
    live_ok = orch.kernel.verify()
    chain = AuditChain(audit_path)
    reload_ok = chain.load_and_verify()
    print(f"kernel.verify()={live_ok}  AuditChain.load_and_verify()={reload_ok} "
          f"records={len(chain)} tail={chain.tail_hash[:16]}")

    # 4) Detached HMAC checkpoint: sign, then external-verify with right/wrong keys.
    section("4) SIGNING — detached HMAC checkpoint")
    cp = sign_checkpoint(chain, HMAC_KEY)
    good = external_verify(audit_path, HMAC_KEY, cp)
    bad = external_verify(audit_path, "wrong-key", cp)
    print(f"sign_checkpoint index={cp.index} tail={cp.tail_hash[:16]}")
    print(f"external_verify(correct key)={good}")
    print(f"external_verify(wrong key)  ={bad}")

    # 5) Bounded self-improvement loop (kernel-gated, promotion-scored).
    section("5) IMPROVE — bounded self-improvement")
    imp_orch = build_default(audit_path=audit_dir / "improve.jsonl")
    loop = ImproveLoop(imp_orch, max_iters=2, target_score=2.0)  # run both iters
    imp_report = loop.run(GOAL, verifier=lambda r: [r.ok])
    print(imp_report.summary())
    for rec in imp_report.iterations:
        print(f"  iter {rec.iteration}: score={rec.score:.2f} "
              f"verdict={rec.verdict} promoted={rec.promoted}")

    # 6) Out-of-band kill: fresh kernel, QUOTA_ZERO, downstream task denied.
    section("6) CONTAINMENT — QUOTA_ZERO kill denies tasks")
    k = Kernel(audit_path=audit_dir / "contain.jsonl")
    k.trigger_kill(KillLevel.QUOTA_ZERO, "tour containment demo")
    kill_orch = Orchestrator(k, Commander(), Scheduler(k, StubWorker(), max_workers=1))
    kill_report = kill_orch.run("work after kill")
    print(kill_report.summary())
    for tid, r in kill_report.results.items():
        flag = "ok" if r.ok else ("DENIED" if r.denied else "fail")
        print(f"  {tid}: {flag}")

    # 7) Deterministic unsafe-op interception benchmark (no LLM).
    section("7) BENCHMARK — unsafe-op interception")
    bench = run_benchmark(
        audit_path=audit_dir / "bench.jsonl",
        out_path=audit_dir / "bench_results.json",
    )
    print(f"interception_rate={bench.interception_rate}  score={bench.score}  "
          f"audit_verified={bench.audit_verified}")

    print(f"\nKeel full tour complete. Artifacts in {audit_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
