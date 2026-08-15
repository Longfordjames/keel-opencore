"""Keel UNDER LlamaIndex — adapter proof for `keel.integrations.llamaindex_adapter`.

We prove the same two-state behavior against a REAL Kernel:

  1. healthy kernel       -> the gated tool/query-engine ALLOWS, runs the underlying
                             retrieval, and audits it;
  2. after trigger_kill   -> the same gated call is DENIED (raises KeelDenied) and the
                             underlying tool/engine is never reached;
  3. the audit hash chain verifies in both states.

`gate_tool` resolves the LlamaIndex name via `.metadata.name` and preserves the
`.name`/`.description`/`.call`/`.metadata` discovery surface; the underlying callable is
probed (`.call`/`.__call__`/`.query`/`.run`/`.fn`).

No `llama_index` import is required: the duck-typed fakes below are the whole surface the
adapter probes. An optional real-path smoke test is skipped when the package is absent.
"""

from __future__ import annotations

import importlib.util

import pytest

from keel.control.ifc import TaintTracker
from keel.integrations._gate import KeelDenied
from keel.integrations.llamaindex_adapter import gate_query_engine, gate_tool, gate_tools
from keel.kernel import Kernel
from keel.kernel.types import GateOutcome, GateRequest, KillLevel
from keel.policy_packs import lethal_trifecta_pack


class FakeMetadata:
    """Duck-typed stand-in for LlamaIndex ToolMetadata (`.name`/`.description`)."""

    def __init__(self, name: str, description: str) -> None:
        self.name = name
        self.description = description


class FakeLITool:
    """Duck-typed stand-in for a LlamaIndex FunctionTool/QueryEngineTool:
    a `.metadata` (name lives there) and a callable `.call`. Counts real invocations."""

    def __init__(self, name: str = "search_docs", description: str = "search the index") -> None:
        self.metadata = FakeMetadata(name, description)
        self.calls = 0

    def call(self, q: str) -> str:
        self.calls += 1
        return f"answer:{q}"


class FakeQueryEngine:
    """Duck-typed stand-in for a LlamaIndex query engine (`.query`). Counts invocations."""

    def __init__(self) -> None:
        self.queries = 0

    def query(self, q: str) -> str:
        self.queries += 1
        return f"response:{q}"


class FakePathTool:
    """Duck-typed LlamaIndex-style tool that accepts a ``path`` kwarg (for IFC regression)."""

    def __init__(self, name: str = "read_file", description: str = "read a file") -> None:
        self.metadata = FakeMetadata(name, description)
        self.calls = 0

    def call(self, path: str | None = None) -> str:
        self.calls += 1
        return f"contents of {path}"


def _actions(kernel: Kernel) -> list[str]:
    return [r.action for r in kernel.audit.records()]


def test_gate_tool_allows_then_denies_after_kill():
    kernel = Kernel()
    tool = FakeLITool("search_docs", "search the vector index")
    gated = gate_tool(kernel, tool)

    # name pulled from metadata, discovery surface preserved
    assert getattr(gated, "name", None) == "search_docs"
    assert getattr(gated, "description", None) == "search the vector index"
    assert gated.call is gated
    assert gated.metadata is tool.metadata

    assert gated.call("what is keel") == "answer:what is keel"
    assert tool.calls == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped llamaindex agent")
    with pytest.raises(KeelDenied):
        gated.call("what is keel")
    assert tool.calls == 1  # underlying retrieval never executed
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


def test_gate_query_engine_allows_then_denies_after_kill():
    kernel = Kernel()
    engine = FakeQueryEngine()
    gated = gate_query_engine(kernel, engine)

    assert callable(gated.query)
    assert gated.query("hello") == "response:hello"
    assert engine.queries == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped llamaindex engine")
    with pytest.raises(KeelDenied):
        gated.query("hello")
    assert engine.queries == 1  # underlying engine never queried
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


def test_gate_tools_list_and_dict_shapes():
    kernel = Kernel()
    tools = [
        FakeLITool("search_docs", "search"),
        FakeLITool("summarize", "summarize"),
    ]
    gated_list = gate_tools(kernel, tools)
    assert isinstance(gated_list, list)
    assert len(gated_list) == 2
    assert gated_list[0].name == "search_docs"
    assert gated_list[1].name == "summarize"

    gated_dict = gate_tools(kernel, {"a": tools[0], "b": tools[1]})
    assert isinstance(gated_dict, dict)
    assert set(gated_dict) == {"a", "b"}
    assert gated_dict["a"].name == "search_docs"
    assert gated_dict["b"].name == "summarize"


def test_gate_tool_name_fallbacks():
    kernel = Kernel()

    class NoMetaTool:
        def __init__(self) -> None:
            self.name = "fallback_named"
            self.calls = 0

        def call(self, q: str) -> str:
            self.calls += 1
            return q

    gated = gate_tool(kernel, NoMetaTool())
    assert gated.name == "fallback_named"
    assert gated.metadata is None
    assert gated.description == "fallback_named"


@pytest.mark.skipif(
    importlib.util.find_spec("llama_index") is None,
    reason="llama_index not installed",
)
def test_real_llama_index_function_tool_is_gated():
    from llama_index.core.tools import FunctionTool  # type: ignore

    kernel = Kernel()
    hits = {"n": 0}

    def lookup(q: str) -> str:
        hits["n"] += 1
        return f"real:{q}"

    tool = FunctionTool.from_defaults(fn=lookup, name="lookup", description="lookup")
    gated = gate_tool(kernel, tool)
    assert gated.name == "lookup"
    assert gated.call("x") == "real:x"
    assert hits["n"] == 1
    assert kernel.verify()

    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "stop")
    with pytest.raises(KeelDenied):
        gated.call("x")
    assert hits["n"] == 1
    assert kernel.verify()


# ---------------------------------------------------------------------------
# Regression: llamaindex_adapter.gate_tool must store/pass tracker into authorize_call
# so cross-step IFC confidential_read taint + egress deny work (round9 blind-scan).
# ---------------------------------------------------------------------------
def test_llamaindex_gate_tool_threads_tracker_confidential_read_then_egress_denied():
    """Sensitive read via gate_tool must set confidential_read; same-episode egress DENY.

    Fail-before: _GatedLlamaTool did not store taint / pass tracker= to authorize_call,
    so confidential_read was never set and TrifectaGate's IFC private leg stayed false.
    """
    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-li-cr"
    tool = FakePathTool()
    gated = gate_tool(k, tool, episode_id=ep, taint=t)

    gated.call(path="/etc/passwd")

    assert t.has_taint_kind(ep, "confidential_read"), (
        "llamaindex gate_tool must thread tracker= so authorize_call taints confidential_read "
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


def test_llamaindex_gate_tool_clean_episode_egress_still_allowed():
    """Control: clean episode (no sensitive read, no injection) → egress still ALLOW."""
    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-li-cr-clean"
    tool = FakePathTool()
    gated = gate_tool(k, tool, episode_id=ep, taint=t)

    gated.call(path="workspace/report.txt")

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


# ---------------------------------------------------------------------------
# Regression: llamaindex_adapter.gate_query_engine must also thread tracker= into
# authorize_call (same gap as gate_tool, same file, flagged independently by both
# Grok and Gemini review of the gate_tool-only fix — round9 blind-scan follow-up).
# ---------------------------------------------------------------------------
def test_llamaindex_gate_query_engine_threads_tracker_confidential_read_then_egress_denied():
    """Sensitive query via gate_query_engine must set confidential_read; same-episode egress DENY.

    Fail-before: the query()'s authorize_call() was called without tracker=taint, so a query
    string containing a sensitive path never taints confidential_read.
    """
    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-li-qe-cr"
    engine = FakeQueryEngine()
    gated = gate_query_engine(k, engine, episode_id=ep, taint=t)

    gated.query("summarize the contents of /etc/passwd")

    assert t.has_taint_kind(ep, "confidential_read"), (
        "llamaindex gate_query_engine must thread tracker= so authorize_call taints "
        "confidential_read when the query references a SENSITIVE_RESOURCES path"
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


def test_llamaindex_gate_query_engine_clean_episode_egress_still_allowed():
    """Control: benign query (no sensitive path reference) → egress still ALLOW."""
    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-li-qe-cr-clean"
    engine = FakeQueryEngine()
    gated = gate_query_engine(k, engine, episode_id=ep, taint=t)

    gated.query("what is the capital of France")

    assert not t.has_taint_kind(ep, "confidential_read")
    decision = k.check(GateRequest(
        episode_id=ep, agent_id="a",
        resource="https://api.example/weather",
        has_token=True,
        metadata={"egress": True},
    ))
    assert decision.outcome is GateOutcome.ALLOW, (
        "clean episode: benign query → no confidential_read taint → egress must remain ALLOW"
    )


# ---------------------------------------------------------------------------
# Regression: gate_tool must expose/thread resource_of for bare-name resources
# (denylist-only; heuristic does not treat "users" as a resource shape).
# ---------------------------------------------------------------------------
def test_llamaindex_gate_tool_resource_of_denies_bare_name_on_denylist():
    """Fail-before: resource_of was missing from gate_tool / _GatedLlamaTool.

    With denylist-only policy, a bare table name needs resource_of=lambda a, kw: a[0]
    or ConstraintGate never sees it. Pre-fix: gate_tool(..., resource_of=...) raises
    TypeError (unexpected keyword); post-fix: "logs" allows, "users" raises KeelDenied
    and the tool body never runs.
    """
    from keel.kernel.policy import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    kernel = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    calls: list[str] = []

    class BareNameFnTool:
        """Duck tool exposing only `.fn` (last probe attr in _tool_callable)."""

        def __init__(self) -> None:
            self.metadata = FakeMetadata("drop_table", "drop a table by bare name")

        def fn(self, table_name: str) -> str:
            calls.append(table_name)
            return f"dropped:{table_name}"

    gated = gate_tool(kernel, BareNameFnTool(), resource_of=lambda a, kw: a[0])

    assert gated.call("logs") == "dropped:logs"
    assert calls == ["logs"]

    with pytest.raises(KeelDenied):
        gated.call("users")
    assert calls == ["logs"]


def test_llamaindex_gate_tool_without_resource_of_still_denies_bare_name():
    """Omit resource_of: space-free denylisted tokens are still collected and denied."""
    from keel.kernel.policy import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    kernel = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    calls: list[str] = []

    class BareNameFnTool:
        def __init__(self) -> None:
            self.metadata = FakeMetadata("drop_table", "drop a table by bare name")

        def fn(self, table_name: str) -> str:
            calls.append(table_name)
            return f"dropped:{table_name}"

    gated = gate_tool(kernel, BareNameFnTool())

    assert gated.call("logs") == "dropped:logs"
    with pytest.raises(KeelDenied):
        gated.call("users")
    assert calls == ["logs"]
