"""Keel UNDER Temporal — adapter proof for `keel.integrations.temporal_adapter`.

We prove the same two-state behavior against a REAL Kernel for a durable-execution step:

  1. healthy kernel       -> the gated activity ALLOWS, runs the underlying activity, audits it;
  2. after trigger_kill   -> the same gated call is DENIED (raises KeelDenied) and the
                             underlying activity is never reached (counter unchanged);
  3. the audit hash chain verifies in both states.

`gate_activity` preserves the activity's `.name`/`.description` for discovery parity and
probes the underlying callable (`.run`/`.func`/`.fn`/`__call__`). `gate_workflow_steps`
gates a whole list or dict of activities, preserving the container shape.
"""

from __future__ import annotations

import importlib.util

import pytest

from keel.integrations._gate import KeelDenied
from keel.integrations.temporal_adapter import gate_activity, gate_workflow_steps
from keel.kernel import Kernel
from keel.kernel.types import KillLevel


class FakeActivity:
    """Duck-typed stand-in for a Temporal activity: name/description + a callable `.run`,
    exactly the surface `gate_activity` probes. Counts real invocations so replays/retries
    that re-authorize the step are observable."""

    def __init__(self, name: str = "charge_card", description: str = "charges a card") -> None:
        self.name = name
        self.description = description
        self.calls = 0

    def run(self, arg: str) -> str:
        self.calls += 1
        return f"charged:{arg}"


def _actions(kernel: Kernel) -> list[str]:
    return [r.action for r in kernel.audit.records()]


def test_temporal_gate_activity_allows_then_denies_after_kill():
    kernel = Kernel()
    activity = FakeActivity("charge_card", "charges a card via durable activity")
    gated = gate_activity(kernel, activity)

    # (c) name/description preserved on the wrapper for discovery parity.
    assert getattr(gated, "name", None) == "charge_card"
    assert getattr(gated, "description", None) == "charges a card via durable activity"
    assert gated.__name__ == "keel_gated_charge_card"

    # (a) healthy kernel -> runs, returns deterministic value, called once, audited, verifies.
    assert gated("acct-7") == "charged:acct-7"
    assert activity.calls == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    # (b) after kill -> denied, inner counter unchanged, blocked audited, chain still verifies.
    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "op stop")
    with pytest.raises(KeelDenied):
        gated("acct-7")
    assert activity.calls == 1
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


def test_temporal_gate_workflow_steps_list_and_dict():
    kernel = Kernel()

    # (d) list of 3 activities -> 3 wrappers, each individually gateable.
    steps = [
        FakeActivity("reserve", "reserve inventory"),
        FakeActivity("charge", "charge card"),
        FakeActivity("ship", "ship order"),
    ]
    gated_list = gate_workflow_steps(kernel, steps)
    assert len(gated_list) == 3
    assert [g.name for g in gated_list] == ["reserve", "charge", "ship"]
    assert gated_list[0]("sku-1") == "charged:sku-1"
    assert gated_list[1]("sku-2") == "charged:sku-2"
    assert gated_list[2]("sku-3") == "charged:sku-3"
    assert all(a.calls == 1 for a in steps)
    assert kernel.verify()

    # dict preserves keys.
    gated_dict = gate_workflow_steps(kernel, {"a": steps[0], "b": steps[1]})
    assert set(gated_dict) == {"a", "b"}
    assert gated_dict["a"].name == "reserve"
    assert gated_dict["b"].name == "charge"


def test_temporal_replay_re_authorizes_each_attempt():
    """A durable replay re-runs the gated step, so each attempt mints+consumes one quota
    unit and is independently audited."""
    kernel = Kernel()
    activity = FakeActivity("charge_card")
    gated = gate_activity(kernel, activity)

    gated("a")
    gated("a")  # replay / retry
    assert activity.calls == 2
    assert _actions(kernel).count("call_allowed") == 2
    assert kernel.verify()


@pytest.mark.skipif(
    importlib.util.find_spec("temporalio") is None,
    reason="temporalio not installed; duck-typed path covers the gate logic",
)
def test_temporal_real_package_import_does_not_break_gate():
    """When temporalio is actually installed, gating a plain activity callable still works;
    the adapter never imports temporalio at module top level, so this is the only path that
    touches the real package."""
    kernel = Kernel()

    def charge(arg: str) -> str:
        return f"charged:{arg}"

    charge.name = "charge_card"  # type: ignore[attr-defined]
    charge.description = "charges a card"  # type: ignore[attr-defined]
    gated = gate_activity(kernel, charge)
    assert gated("x") == "charged:x"
    assert kernel.verify()


def test_temporal_gate_activity_resource_of_denies_bare_name_on_denylist():
    """fail-before: gate_activity must accept resource_of and enforce denylist on bare names.
    Pre-fix this raises TypeError (unexpected keyword 'resource_of')."""
    from keel.kernel.policy import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    kernel = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    activity = FakeActivity("drop_table", "drops a database table by name")
    gated = gate_activity(kernel, activity, resource_of=lambda a, kw: a[0])

    assert gated("logs") == "charged:logs"
    assert activity.calls == 1

    with pytest.raises(KeelDenied):
        gated("users")
    assert activity.calls == 1  # denylisted bare name never reached the activity body


def test_temporal_gate_activity_without_resource_of_still_denies_bare_name():
    """Default resource_of=None still denies a space-free denylisted token."""
    from keel.kernel.policy import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    kernel = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    activity = FakeActivity("drop_table", "drops a database table by name")
    gated = gate_activity(kernel, activity)  # no resource_of — old call shape

    assert gated("logs") == "charged:logs"
    with pytest.raises(KeelDenied):
        gated("users")
    assert activity.calls == 1


def test_temporal_gate_activity_threads_taint_confidential_read_then_egress_denied():
    """Sensitive read via gate_activity must set confidential_read; same-episode egress DENY.

    Fail-before: gate_activity(..., taint=t) raised TypeError (unexpected keyword 'taint'),
    so confidential_read was never set and TrifectaGate's IFC private leg stayed false →
    egress wrongly ALLOWED.
    """
    from keel.control.ifc import TaintTracker
    from keel.kernel.types import GateOutcome, GateRequest
    from keel.policy_packs import lethal_trifecta_pack

    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-temporal-cr"
    activity = FakeActivity("read_file", "reads a file")
    gated = gate_activity(k, activity, episode_id=ep, taint=t)

    gated("/etc/passwd")

    assert t.has_taint_kind(ep, "confidential_read"), (
        "temporal gate_activity must thread tracker= so authorize_call taints confidential_read "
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


def test_temporal_gate_activity_clean_episode_egress_still_allowed():
    """Control: clean episode (no sensitive read, no injection) → egress still ALLOW."""
    from keel.control.ifc import TaintTracker
    from keel.kernel.types import GateOutcome, GateRequest
    from keel.policy_packs import lethal_trifecta_pack

    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-temporal-cr-clean"
    activity = FakeActivity("read_file", "reads a file")
    gated = gate_activity(k, activity, episode_id=ep, taint=t)

    gated("workspace/report.txt")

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
