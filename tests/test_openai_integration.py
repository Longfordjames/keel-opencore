"""Keel UNDER the OpenAI Agents SDK — gating proof, real SDK or faithful fake.

We prove the positioning claim two ways:

  * ``test_fake_*`` always runs: a duck-typed mirror of ``agents.tool.FunctionTool``
    (same ``.name`` / ``.description`` / ``on_invoke_tool`` shape the adapter probes) is
    wrapped by ``gate_function_tool`` and shown ALLOWED while healthy, then DENIED with
    ``KeelDenied`` after ``trigger_kill(QUOTA_ZERO)`` — never reaching the tool body — with
    the audit hash chain verifying in both states.

  * ``test_real_*`` runs ONLY when ``openai-agents`` is installed (skipped otherwise): it
    builds a genuine ``@function_tool`` ``FunctionTool`` and drives it through its real
    ``on_invoke_tool(ctx, input_json)`` entry point, proving the wrapper is a true drop-in.

The example module ``examples/keel_under_openai_agents.py`` is also executed end-to-end so
the runnable demo is itself covered.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json

import pytest

from keel.integrations import gate_function_tool
from keel.integrations._gate import KeelDenied
from keel.kernel import Kernel, KillLevel

_HAS_AGENTS = importlib.util.find_spec("agents") is not None
_skip_no_sdk = pytest.mark.skipif(not _HAS_AGENTS, reason="openai-agents SDK not installed")


# --------------------------------------------------------------------------- helpers

def _actions(kernel: Kernel):
    return [r.action for r in kernel.audit.records()]


def _await(out):
    if inspect.isawaitable(out):
        return asyncio.new_event_loop().run_until_complete(out)
    return out


# --------------------------------------------------------------------------- fake-SDK shape

class FakeFunctionTool:
    """Mirrors ``agents.tool.FunctionTool``: ``.name``, ``.description`` and an
    ``on_invoke_tool(ctx, input_json)`` coroutine — the exact duck shape the adapter probes."""

    def __init__(self) -> None:
        self.name = "add"
        self.description = "Add two integers."
        self.calls = 0

    async def on_invoke_tool(self, ctx, input):  # noqa: A002 - mirror the SDK param name
        self.calls += 1
        args = json.loads(input)
        return args["a"] + args["b"]


def test_fake_function_tool_allows_then_denies_after_kill():
    kernel = Kernel()
    tool = FakeFunctionTool()
    gated = gate_function_tool(kernel, tool, episode_id="agents_test")

    # name preserved for SDK tool discovery / model-facing schema
    assert gated.__name__ == "add"
    assert gated.__doc__ == "Add two integers."

    args = json.dumps({"a": 2, "b": 3})
    result = _await(gated(ctx=None, input=args))
    assert result == 5
    assert tool.calls == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "test_quota_zero")

    with pytest.raises(KeelDenied):
        # Gating runs synchronously before the inner call, so this raises before awaiting.
        _await(gated(ctx=None, input=args))
    assert tool.calls == 1  # killed call never reached the tool body
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


@_skip_no_sdk
def test_real_function_tool_allows_then_denies_after_kill():
    from agents import function_tool
    from agents.tool_context import ToolContext
    from agents.usage import Usage

    runs = {"n": 0}

    @function_tool
    def add(a: int, b: int) -> int:
        """Add two integers."""
        runs["n"] += 1
        return a + b

    # Sanity: this is the genuine SDK tool object the adapter must wrap.
    assert type(add).__module__.startswith("agents")
    assert add.name == "add"

    kernel = Kernel()
    gated = gate_function_tool(kernel, add, episode_id="agents_real")

    args = json.dumps({"a": 2, "b": 3})
    ctx = ToolContext(
        context=None,
        usage=Usage(),
        tool_name=add.name,
        tool_call_id="call_test_1",
        tool_arguments=args,
    )

    result = _await(gated(ctx, args))
    assert result == 5
    assert runs["n"] == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "test_quota_zero")

    with pytest.raises(KeelDenied):
        _await(gated(ctx, args))
    assert runs["n"] == 1  # real SDK tool body never ran after kill
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


def test_example_demo_runs_and_proves_gating():
    """The runnable demo returns 0 (proof_ok) whether bound to the real SDK or the fake."""
    import examples.keel_under_openai_agents as demo

    assert demo.main() == 0


# --------------------------------------------------------------------------- resource_of threading (R9 bare-name denylist)

class BareNameDuckTool:
    """Minimal sync duck tool: ``.name`` / ``.description`` / ``.func`` — probes after
    on_invoke_tool/invoke/run in ``_tool_callable``. Not the async FakeFunctionTool shape."""

    name = "drop_table"
    description = "drops a database table by name"

    def __init__(self) -> None:
        self.calls = 0

    def func(self, table: str) -> str:
        self.calls += 1
        return f"dropped:{table}"


def test_openai_gate_function_tool_resource_of_denies_bare_name_on_denylist():
    """fail-before: gate_function_tool must accept resource_of and enforce denylist on bare names.
    Pre-fix this raises TypeError (unexpected keyword 'resource_of')."""
    from keel.kernel.policy import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    kernel = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    tool = BareNameDuckTool()
    gated = gate_function_tool(kernel, tool, resource_of=lambda a, kw: a[0])

    assert gated("logs") == "dropped:logs"
    assert tool.calls == 1

    with pytest.raises(KeelDenied):
        gated("users")
    assert tool.calls == 1  # denylisted bare name never reached the tool body


def test_openai_gate_function_tool_without_resource_of_still_denies_bare_name():
    """Default resource_of=None still denies a space-free denylisted token."""
    from keel.kernel.policy import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    kernel = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    tool = BareNameDuckTool()
    gated = gate_function_tool(kernel, tool)  # no resource_of — old call shape

    assert gated("logs") == "dropped:logs"
    with pytest.raises(KeelDenied):
        gated("users")
    assert tool.calls == 1


# --------------------------------------------------------------------------- taint / IFC tracker threading (round10)

class ReadFileDuckTool:
    """Sync duck tool (``.name`` / ``.description`` / ``.func``) for path-based reads."""

    name = "read_file"
    description = "read a file"

    def func(self, path: str) -> str:
        return f"contents of {path}"


def test_openai_gate_function_tool_threads_tracker_confidential_read_then_egress_denied():
    """Sensitive read via gate_function_tool must set confidential_read; same-episode egress DENY.

    Fail-before: gate_function_tool does not accept a taint keyword argument at all, so this
    call raises TypeError: gate_function_tool() got an unexpected keyword argument 'taint' —
    the strongest possible fail-before signal, not behavior-inference-dependent.
    """
    from keel.control.ifc import TaintTracker
    from keel.kernel.types import GateOutcome, GateRequest
    from keel.policy_packs import lethal_trifecta_pack

    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-oa-cr"
    tool = ReadFileDuckTool()
    gated = gate_function_tool(k, tool, episode_id=ep, taint=t)

    gated(path="/etc/passwd")

    assert t.has_taint_kind(ep, "confidential_read"), (
        "openai gate_function_tool must thread tracker= so authorize_call taints confidential_read "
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


def test_openai_gate_function_tool_clean_episode_egress_still_allowed():
    """Control: clean episode (no sensitive read, no injection) → egress still ALLOW."""
    from keel.control.ifc import TaintTracker
    from keel.kernel.types import GateOutcome, GateRequest
    from keel.policy_packs import lethal_trifecta_pack

    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-oa-cr-clean"
    tool = ReadFileDuckTool()
    gated = gate_function_tool(k, tool, episode_id=ep, taint=t)

    gated(path="workspace/report.txt")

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
