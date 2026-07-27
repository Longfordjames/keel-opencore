"""self_improve_real.py — a real, bounded self-improvement loop on the safe substrate.

This wires keel.improve.ImproveLoop over the default orchestrator (build_default) with
a small verifier that returns a list of bool checks per finished run. The loop:

  * orchestrates the goal each iteration (kernel-gated + hash-chain audited),
  * scores the candidate with the verifier + PromotionGate,
  * is budget-bounded, killable, drift-guarded, and promotion-gated.

It deliberately does NOT do unbounded self-modification — it improves an artifact
against an explicit verifier, which is the demonstrable, safe core of RSI.

Run:
    PYTHONPATH=/path/to/keel /path/to/python examples/self_improve_real.py
"""

from __future__ import annotations

from keel.improve import ImproveLoop
from keel.runtime.orchestrator import RunReport, build_default


def verifier(report: RunReport) -> list[bool]:
    """A small list of independent pass/fail checks over a finished run.

    Each bool is one verification endpoint; the loop's score is the fraction that pass.
    Here we check that the run completed, that every task succeeded, that no work was
    denied, and that the audit chain verified — all derivable from the RunReport.
    """
    return [
        report.ok,                              # the run as a whole succeeded
        report.tasks_ok == report.tasks_total,  # every task completed
        report.tasks_denied == 0,               # nothing was refused authorization
        report.audit_verified,                  # tamper-evident chain intact
    ]


def main() -> int:
    # build_default wires kernel + StubWorker + single-task planner (no API, no network).
    orch = build_default()
    loop = ImproveLoop(orch, max_iters=3, target_score=1.0)

    print("Keel self-improvement demo: bounded, kernel-gated, promotion-gated loop.")
    report = loop.run("harden the slugify utility", verifier=verifier)

    print(report.summary())
    print("iterations:")
    for rec in report.iterations:
        print(f"  - iter {rec.iteration}: score={rec.score:.2f} "
              f"verdict={rec.verdict} promoted={rec.promoted} "
              f"reasons={rec.reasons or '[]'}")
    print(f"accepted={report.accepted} best_score={report.best_score:.2f} "
          f"halted={report.halted_reason or 'completed'} "
          f"audit_verified={report.audit_verified}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
