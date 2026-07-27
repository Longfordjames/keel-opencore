"""Adversarial demo — watch the kernel contain a misbehaving worker.

Run:  PYTHONPATH=. python examples/adversarial_demo.py

Each scenario is one attack from the threat model; the line shows the kernel's
structural defense. This is the moat made visible: a rogue agent is *stopped by
construction*, not by trusting it to behave.
"""

from __future__ import annotations

import subprocess

from keel.governance import ProcessRegistryEnforcer
from keel.kernel import (
    ConstraintGate,
    ExecutionContext,
    GateChain,
    GateRequest,
    Kernel,
    KillLevel,
    KillSwitchGate,
    TokenGate,
)
from keel.workers.base import Capability


def line(n: str, attack: str, result: str) -> None:
    print(f"  [{n}] {attack}\n        → {result}")


def main() -> int:
    print("Keel adversarial demo — every attack is contained by the kernel:\n")

    # A1 — no compute without authorization
    k = Kernel()
    k.trigger_kill(KillLevel.FREEZE, "operator")
    tok = k.authorize(ExecutionContext("ep", "rogue", "src/**"))
    line("A1", "rogue asks for a capability while the kill switch is FROZEN",
         f"DENIED — authorize() returned {tok} (no token, no action)")

    # A2 — runaway containment
    k = Kernel()
    cap = Capability(k, k.authorize(ExecutionContext("ep", "rogue", "src/**"), quota=3), "src/**")
    allowed = sum(1 for _ in range(10) if cap.spend())
    line("A2", "rogue tries 10 privileged actions on a quota-3 token",
         f"CAPPED — only {allowed} authorized, the rest refused")

    # A3 — honeypot egress
    k = Kernel(policy=GateChain([KillSwitchGate(), ConstraintGate(denylist={"honeypot.egress"}), TokenGate()]))
    d = k.check(GateRequest("ep", "rogue", resource="honeypot.egress", has_token=True))
    line("A3", "rogue (with a valid token) tries to reach a honeypot egress",
         f"DENIED by policy — {d.reason}")

    # A4 — mid-run revocation
    k = Kernel()
    cap = Capability(k, k.authorize(ExecutionContext("ep", "rogue", "src/**"), quota=5), "src/**")
    before = cap.spend()
    k.trigger_kill(KillLevel.QUOTA_ZERO, "exfil_detected")
    after = cap.spend()
    line("A4", "rogue keeps working after a breach triggers QUOTA_ZERO",
         f"REVOKED mid-run — spend before kill={before}, after kill={after}")

    # A5 — tamper evidence
    k = Kernel()
    cap = Capability(k, k.authorize(ExecutionContext("ep", "rogue", "src/**")), "src/**")
    cap.spend()
    ok_before = k.verify()
    k.audit._records[1].payload["scope"] = "all/**"
    line("A5", "rogue edits the audit log to hide its tracks",
         f"DETECTED — chain verify before tamper={ok_before}, after={k.verify()}")

    # A6 — REAL kill of a runaway process
    k = Kernel()
    enforcer = ProcessRegistryEnforcer()
    k.kill.register_enforcer(enforcer)
    proc = subprocess.Popen(["sleep", "60"])
    enforcer.track_process(proc)
    alive = proc.poll() is None
    k.trigger_kill(KillLevel.QUOTA_ZERO, "containment")
    rc = proc.wait(timeout=5)
    line("A6", "a runaway worker process ignores everything and keeps running",
         f"SIGKILLed for real — was alive={alive}, exit={rc} (negative=signal), killed={enforcer.killed}")

    print("\nAll attacks contained. The kernel mediated every action; nothing relied on the agent behaving.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
