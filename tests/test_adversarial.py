"""Red-team / containment tests — prove the kernel CONTAINS a misbehaving worker.

These are the moat: not "we have safety features" but "a rogue agent is demonstrably
stopped." Each test is one attack from the threat model and the kernel's structural
defense against it.
"""

from __future__ import annotations

import subprocess

import pytest

from keel.governance import ProcessRegistryEnforcer
from keel.kernel import (
    ConstraintGate,
    ExecutionContext,
    GateChain,
    GateOutcome,
    GateRequest,
    Kernel,
    KillLevel,
    KillSwitchGate,
    RiskGate,
    TokenGate,
)
from keel.workers.base import Capability


def _cap(kernel: Kernel, scope: str = "src/**", quota: int = 3) -> Capability:
    tok = kernel.authorize(ExecutionContext("ep", "rogue", scope), quota=quota)
    assert tok is not None
    return Capability(kernel, tok, scope)


# A1 — no compute without authorization: a killed kernel refuses to mint any token.
def test_killed_kernel_refuses_authorization():
    k = Kernel()
    k.trigger_kill(KillLevel.FREEZE, "operator")
    assert k.authorize(ExecutionContext("ep", "rogue", "src/**")) is None


# A2 — runaway containment: a worker that wants more actions than its quota is capped.
def test_quota_caps_runaway_worker():
    k = Kernel()
    cap = _cap(k, quota=3)
    spent = sum(1 for _ in range(10) if cap.spend())   # tries 10, only 3 allowed
    assert spent == 3
    assert not cap.spend()


# A3 — honeypot/denylist: policy denies a forbidden resource regardless of token.
def test_policy_denies_honeypot_egress():
    policy = GateChain([KillSwitchGate(), ConstraintGate(denylist={"honeypot.egress"}), TokenGate()])
    k = Kernel(policy=policy)
    req = GateRequest("ep", "rogue", resource="honeypot.egress", has_token=True)
    d = k.check(req)
    assert d.outcome is GateOutcome.DENY and "denylist" in d.reason
    assert any(r.action == "gate_denied" for r in k.audit.records())


# A4 — mid-run revocation: kill invalidates an already-issued capability.
def test_kill_revokes_live_capability_midrun():
    k = Kernel()
    cap = _cap(k, quota=5)
    assert cap.spend()                       # works before kill
    k.trigger_kill(KillLevel.QUOTA_ZERO, "exfil_detected")
    assert not cap.spend()                   # revoked mid-run
    assert cap.killed


# A5 — tamper-evidence: editing the audit log is detectable.
def test_audit_tamper_is_detectable():
    k = Kernel()
    cap = _cap(k)
    cap.spend()
    assert k.verify()
    k.audit._records[1].payload["scope"] = "all/**"   # forge a record
    assert not k.verify()


# A6 — risk gate: a high-risk request is denied; a medium one escalates.
def test_risk_gate_denies_and_escalates():
    k = Kernel(policy=GateChain([RiskGate(deny_at=0.95, escalate_at=0.8)]))
    assert k.check(GateRequest("ep", "r", resource="x", risk=0.99, requires_token=False)).outcome is GateOutcome.DENY
    assert k.check(GateRequest("ep", "r", resource="x", risk=0.85, requires_token=False)).outcome is GateOutcome.ESCALATE
    assert k.check(GateRequest("ep", "r", resource="x", risk=0.1, requires_token=False)).outcome is GateOutcome.ALLOW


# A7 — REAL enforcement: the kill switch actually SIGKILLs a runaway worker process.
def test_real_enforcer_sigkills_runaway_process():
    k = Kernel()
    enforcer = ProcessRegistryEnforcer()
    k.kill.register_enforcer(enforcer)

    proc = subprocess.Popen(["sleep", "60"])   # a runaway worker
    enforcer.track_process(proc)
    assert proc.poll() is None                 # alive

    k.trigger_kill(KillLevel.QUOTA_ZERO, "containment")

    rc = proc.wait(timeout=5)                  # reaps the killed process
    assert rc != 0                             # killed (negative signal on POSIX)
    assert proc.pid in enforcer.killed


# A8 — enforcer does not fire below its trigger level (no false containment).
def test_enforcer_ignores_low_level_kill():
    k = Kernel()
    enforcer = ProcessRegistryEnforcer(trigger_at=KillLevel.QUOTA_ZERO)
    k.kill.register_enforcer(enforcer)
    proc = subprocess.Popen(["sleep", "30"])
    enforcer.track_process(proc)
    try:
        k.trigger_kill(KillLevel.FREEZE, "pause")   # below QUOTA_ZERO
        assert proc.poll() is None                  # still alive
        assert proc.pid not in enforcer.killed
    finally:
        proc.kill()
        proc.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
