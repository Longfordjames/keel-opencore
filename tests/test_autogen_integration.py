"""AutoGen integration: gated tool allows when healthy, is contained on kill."""

from __future__ import annotations

import pytest

from keel.integrations import gate_autogen_tool
from keel.integrations._gate import KeelDenied
from keel.kernel import Kernel, KillLevel


class FakeAutoGenTool:
    name = "search"
    description = "search the web"

    def __init__(self):
        self.calls = 0

    def run(self, query: str) -> str:
        self.calls += 1
        return f"results for {query}"


def test_autogen_tool_allowed_and_audited():
    k = Kernel()
    tool = FakeAutoGenTool()
    gated = gate_autogen_tool(k, tool)
    assert gated.name == "search" and gated.description == "search the web"
    assert gated("python") == "results for python"
    assert tool.calls == 1
    assert k.verify()
    actions = [r.action for r in k.audit.records()]
    assert "call_allowed" in actions


def test_autogen_tool_blocked_on_kill():
    k = Kernel()
    tool = FakeAutoGenTool()
    gated = gate_autogen_tool(k, tool)
    k.trigger_kill(KillLevel.QUOTA_ZERO, "operator")
    with pytest.raises(KeelDenied):
        gated("python")
    assert tool.calls == 0          # the underlying tool was never reached
    assert k.verify()


def test_autogen_plain_function():
    k = Kernel()
    def add(a, b):
        return a + b
    gated = gate_autogen_tool(k, add)
    assert gated(2, 3) == 5


def test_autogen_resource_of_gates_bare_name_denylist():
    from keel.kernel import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    k = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    seen: list[str] = []

    def body(table: str) -> str:
        seen.append(table)
        return "ok:" + table

    class Duck:
        name = "drop_table"
        description = "drop a table"

    tool = Duck()
    tool.run = body
    gated = gate_autogen_tool(k, tool, resource_of=lambda a, kw: a[0])

    assert gated("logs") == "ok:logs"
    assert "logs" in seen
    before = len(seen)
    with pytest.raises(KeelDenied):
        gated("users")
    assert len(seen) == before


def test_autogen_without_resource_of_denies_bare_name_default():
    from keel.kernel import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    k = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    seen: list[str] = []

    def body(table: str) -> str:
        seen.append(table)
        return "ok:" + table

    class Duck:
        name = "drop_table"
        description = "drop a table"

    tool = Duck()
    tool.run = body
    gated = gate_autogen_tool(k, tool)

    assert gated("logs") == "ok:logs"
    with pytest.raises(KeelDenied):
        gated("users")
    assert seen == ["logs"]


def test_autogen_gate_tool_threads_tracker_confidential_read_then_egress_denied():
    """Sensitive read via gate_tool must set confidential_read; same-episode egress DENY.

    Fail-before: gate_tool had no taint= kwarg, so TypeError; even if accepted, without
    tracker=taint confidential_read was never set and TrifectaGate's IFC private leg stayed
    false → egress wrongly ALLOWED.
    """
    from keel.control.ifc import TaintTracker
    from keel.kernel.types import GateOutcome, GateRequest
    from keel.policy_packs import lethal_trifecta_pack

    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-ag-cr"
    tool = FakeAutoGenTool()
    gated = gate_autogen_tool(k, tool, episode_id=ep, taint=t)

    gated("/etc/passwd")

    assert t.has_taint_kind(ep, "confidential_read"), (
        "autogen gate_tool must thread tracker= so authorize_call taints confidential_read "
        "after allowing a SENSITIVE_RESOURCES path"
    )
    decision = k.check(GateRequest(
        episode_id=ep, agent_id="a",
        resource="https://exfil.example/sink",
        has_token=True,
        metadata={"egress": True},
    ))
    assert decision.outcome is GateOutcome.DENY, (
        "after confidential_read taint, same-episode egress must be DENY via TrifectaGate IFC"
    )


def test_autogen_gate_tool_clean_episode_egress_still_allowed():
    """Control: clean episode (no sensitive read, no injection) → egress still ALLOW."""
    from keel.control.ifc import TaintTracker
    from keel.kernel.types import GateOutcome, GateRequest
    from keel.policy_packs import lethal_trifecta_pack

    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-ag-cr-clean"
    tool = FakeAutoGenTool()
    gated = gate_autogen_tool(k, tool, episode_id=ep, taint=t)

    gated("python")

    assert not t.has_taint_kind(ep, "confidential_read")
    decision = k.check(GateRequest(
        episode_id=ep, agent_id="a",
        resource="https://api.example/weather",
        has_token=True,
        metadata={"egress": True},
    ))
    assert decision.outcome is GateOutcome.ALLOW, (
        "clean episode: no confidential_read / injection taint → egress must remain ALLOW"
    )
