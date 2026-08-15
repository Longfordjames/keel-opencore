"""Integration adapters: "Keel slides UNDER your framework."

For each adapter (LangGraph/LangChain, OpenAI Agents SDK, CrewAI) we prove the same
two-state behavior against a REAL Kernel with FAKE framework objects (no framework
installed):

  1. healthy kernel  -> the gated call ALLOWS, runs the underlying fn, and audits it;
  2. after kernel.trigger_kill(QUOTA_ZERO) -> the same call is DENIED/blocked;
  3. the audit hash chain verifies in both states.

The fakes are tiny duck-typed shims standing in for a LangChain tool, an OpenAI Agents
function tool / agent, and a CrewAI tool — the adapters only rely on these duck shapes.
"""

from __future__ import annotations

import pytest

from keel.integrations._gate import KeelDenied
from keel.integrations.crewai_adapter import gate_tool as crewai_gate_tool
from keel.integrations.langgraph_adapter import gate_tool as lc_gate_tool
from keel.integrations.langgraph_adapter import keel_node
from keel.integrations.openai_agents_adapter import gate_function_tool, keel_guardrail
from keel.kernel import Kernel
from keel.kernel.types import KillLevel


# --------------------------------------------------------------------------- fakes

class FakeTool:
    """Duck-typed stand-in for a framework tool (LangChain/OpenAI/CrewAI all probe these
    attributes). Records how many times the underlying impl actually ran."""

    def __init__(self, name: str = "search", description: str = "a tool") -> None:
        self.name = name
        self.description = description
        self.calls = 0

    def run(self, *args, **kwargs):
        self.calls += 1
        return f"ran {self.name}({args},{kwargs})"

    # CrewAI / LangChain commonly expose .invoke too; alias to run.
    invoke = run


class FakeAgent:
    def __init__(self, name: str = "researcher") -> None:
        self.name = name


def _actions(kernel: Kernel):
    return [r.action for r in kernel.audit.records()]


def _kill(kernel: Kernel) -> None:
    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "test_quota_zero")


# --------------------------------------------------------------------------- LangGraph node

def test_langgraph_node_allows_then_blocks_after_kill():
    kernel = Kernel()
    ran = {"n": 0}

    def impl(state):
        ran["n"] += 1
        return {**state, "done": True}

    node = keel_node(kernel, "plan", impl)

    out = node({"episode_id": "ep1"})
    assert out.get("done") is True and ran["n"] == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    _kill(kernel)

    out2 = node({"episode_id": "ep1"})
    assert out2.get("keel_blocked") is True
    assert out2.get("keel_blocked_node") == "plan"
    assert ran["n"] == 1  # impl NOT run while killed
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


def test_kill_blocks_every_keel_node_body_but_callables_remain_invocable():
    """Pins the ADAPTER's contract after kill, over the three callables built below: each
    remains invocable and soft-returns a blocked marker naming its own node; no body runs.

    HONEST SCOPE — read this before citing the test:
      * It pins the ADAPTER's per-call contract ONLY. No ``StateGraph`` is built and
        LangGraph is not installed here, so this establishes NOTHING about LangGraph's
        own traversal, scheduling or state-reducer behaviour.
      * It is a CHARACTERIZATION test, not a bug-fix regression: it passes on the code
        both before and after the commit that added it. The soft-return behaviour is
        intentional and already documented in docs/REVIEW_INTEGRATIONS.md; what was
        wrong was docs/GETTING_STARTED.md, which claimed a kill meant "no further
        keel_node calls dispatched". Do not cite this test as fail-before evidence.
      * It is not evidence that soft-blocking is the right default; ``raise_on_deny``
        is pinned below purely as the available alternative.
    """
    kernel = Kernel()
    ran = {"a": 0, "b": 0, "c": 0}

    def make_impl(name):
        def impl(state):
            ran[name] += 1
            return {**state, "done": name}

        return impl

    nodes = {n: keel_node(kernel, n, make_impl(n)) for n in ("a", "b", "c")}

    _kill(kernel)

    # Each node is invoked directly, the way a caller (or a framework) would invoke it.
    # That all three RETURN rather than raise is what makes the old doc wording false;
    # the per-node marker below is what shows each call was individually evaluated.
    outs = {name: nodes[name]({"episode_id": "ep1"}) for name in ("a", "b", "c")}

    assert ran == {"a": 0, "b": 0, "c": 0}, "kill must stop every wrapped body"
    for name in ("a", "b", "c"):
        assert outs[name].get("keel_blocked") is True
        assert outs[name].get("keel_blocked_node") == name

    # NOTE (deliberately NOT asserted): a state merge that is last-writer-wins on flat
    # keys would leave `keel_blocked_node` naming only the last blocked node. An earlier
    # draft of this test "pinned" that with a local dict.update() loop — two verify legs
    # independently called it out as tautological (it asserts Python's dict semantics,
    # which the test itself set up, not any reducer this repo owns). The caveat belongs
    # in the docs, where it is stated conditionally; it is not pinnable here.

    assert kernel.verify()

    hard_ran = {"n": 0}

    def hard_impl(state):
        hard_ran["n"] += 1
        return state

    hard = keel_node(kernel, "hard", hard_impl, raise_on_deny=True)
    with pytest.raises(KeelDenied):
        hard({"episode_id": "ep1"})
    assert hard_ran["n"] == 0


# --------------------------------------------------------------------------- LangChain tool

def test_langchain_gate_tool_allows_then_denies_after_kill():
    kernel = Kernel()
    tool = FakeTool("web_search")
    gated = lc_gate_tool(kernel, tool)

    assert gated("hello") == "ran web_search(('hello',),{})"
    assert tool.calls == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    _kill(kernel)

    with pytest.raises(KeelDenied):
        gated("again")
    assert tool.calls == 1  # underlying tool never reached
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


# --------------------------------------------------------------------------- OpenAI Agents function tool

def test_openai_function_tool_allows_then_denies_after_kill():
    kernel = Kernel()
    tool = FakeTool("lookup")
    gated = gate_function_tool(kernel, tool)

    assert gated.__name__ == "lookup"
    assert gated(42) == "ran lookup((42,),{})"
    assert tool.calls == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    _kill(kernel)

    with pytest.raises(KeelDenied):
        gated(43)
    assert tool.calls == 1
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


# --------------------------------------------------------------------------- OpenAI Agents guardrail

def test_openai_guardrail_passes_then_trips_after_kill():
    kernel = Kernel()
    guard = keel_guardrail(kernel)
    agent = FakeAgent("planner")

    res = guard(agent=agent)
    assert res.tripwire_triggered is False
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    _kill(kernel)

    res2 = guard(agent=agent)
    assert res2.tripwire_triggered is True
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


# --------------------------------------------------------------------------- CrewAI tool

def test_crewai_gate_tool_allows_then_denies_after_kill():
    kernel = Kernel()
    tool = FakeTool("file_read", "reads a file")
    gated = crewai_gate_tool(kernel, tool)

    # name/description preserved for agent tool discovery
    assert getattr(gated, "name", None) == "file_read"
    assert gated("/etc/hosts") == "ran file_read(('/etc/hosts',),{})"
    assert tool.calls == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    _kill(kernel)

    with pytest.raises(KeelDenied):
        gated("/etc/hosts")
    assert tool.calls == 1
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


# --------------------------------------------------------------------------- package import safety

def test_integrations_import_without_any_framework():
    # Importing the package must not require langgraph / openai-agents / crewai.
    import importlib
    import keel.integrations as integ

    importlib.reload(integ)
    assert set(integ.__all__) >= {
        "keel_node", "gate_langgraph_tool", "keel_guardrail",
        "gate_function_tool", "gate_crewai_tool",
    }


def test_integrations_all_names_are_importable():
    """Package-export guard (the PACKAGE side of the keel_bugs deep-pass #16 drift): every name
    in ``keel.integrations.__all__`` must actually be BOUND on the package (resolve as
    ``keel.integrations.<name>`` — the target of ``from keel.integrations import <name>``) and
    not be ``None``. Blocks an ``__all__`` that advertises a PHANTOM (advertised-but-unbound)
    export. The DOC side (docs advertising a non-export) is guarded separately by
    ``test_docs_only_advertise_real_integration_exports``."""
    import keel.integrations as integ

    for name in integ.__all__:
        assert hasattr(integ, name), (
            f"__all__ advertises {name!r} but it is not bound on keel.integrations"
        )
        mod = __import__("keel.integrations", fromlist=[name])
        assert getattr(mod, name, None) is not None, (
            f"from keel.integrations import {name} resolves to None"
        )


def test_no_bare_gate_tool_export():
    """Package-invariant guard (NOT a doc guard): ``gate_tool`` is NOT a bare
    ``keel.integrations`` package export (this test fails if a future change re-adds one).
    FOUR adapters each define a function literally named ``gate_tool`` (langgraph / crewai /
    autogen / llamaindex); the package re-exports the three framework adapters under DISTINCT
    names (``gate_langgraph_tool`` / ``gate_crewai_tool`` / ``gate_autogen_tool``) to avoid a
    silent name collision, so a bare package-level ``gate_tool`` would be ambiguous. This pins
    that intentional split. It does NOT read the docs — a doc surface that re-advertises
    ``gate_tool`` on the two scanned surfaces (README ``keel.integrations`` python fences /
    ARCHITECTURE.md symbol rows) is caught by
    ``test_docs_only_advertise_real_integration_exports``."""
    import keel.integrations as integ

    assert not hasattr(integ, "gate_tool"), (
        "gate_tool must NOT be a bare keel.integrations export (ambiguous across adapters) — "
        "use gate_langgraph_tool / gate_crewai_tool / gate_autogen_tool"
    )
    assert "gate_tool" not in integ.__all__


def test_docs_only_advertise_real_integration_exports():
    """Doc/code drift guard — the DIRECT regression lock for keel_bugs deep-pass #16 (docs
    advertised ``gate_tool``, which raises ImportError). Scope = the two doc surfaces the
    regression appeared on: README.md ``python`` fences that import ``keel.integrations``, and
    ARCHITECTURE.md lines that BOTH contain the literal ``keel.integrations`` AND list a
    symbol. On THOSE surfaces (NOT every prose mention — a bare ``gate_tool`` in prose, or on
    an ARCHITECTURE.md line that does not itself contain ``keel.integrations``, is OUT of
    scope), each token matching the integration-symbol pattern (``gate_*`` / ``keel_node`` /
    ``keel_guardrail``) must be a ``keel.integrations`` export. (The ``gate_*`` pattern is
    deliberately broad so a re-advertised bare ``gate_tool`` is caught; a stray non-export
    ``gate_<x>`` token in one of these narrow surfaces would also be flagged.)"""
    import pathlib
    import re

    import keel.integrations as integ

    real = set(integ.__all__)
    root = pathlib.Path(__file__).resolve().parents[1]   # keel/
    sym = re.compile(r"\b(gate_\w+|keel_node|keel_guardrail)\b")

    def _check(where, text):
        for tok in sym.findall(text):
            assert tok in real, (
                f"{where} advertises integration symbol {tok!r}, which is NOT a "
                f"keel.integrations export {sorted(real)} (would ImportError on copy-paste)"
            )

    # README.md: every ```python fence that imports keel.integrations (the copy-paste surface)
    readme = (root / "README.md").read_text(encoding="utf-8")
    readme_blocks = [b for b in re.findall(r"```python\s*\n(.*?)```", readme, re.DOTALL)
                     if "keel.integrations" in b]
    assert readme_blocks, "expected >=1 README python block importing keel.integrations"
    for block in readme_blocks:
        _check("README.md keel.integrations code block", block)

    # ARCHITECTURE.md: every LINE referencing keel.integrations that lists symbols (the table row)
    arch = (root / "ARCHITECTURE.md").read_text(encoding="utf-8")
    arch_lines = [ln for ln in arch.splitlines() if "keel.integrations" in ln and sym.search(ln)]
    assert arch_lines, "expected >=1 ARCHITECTURE.md line listing keel.integrations symbols"
    for line in arch_lines:
        _check("ARCHITECTURE.md keel.integrations row", line)


# --------------------------------------------------------------------------- langgraph gate_tool resource_of (round9)

def test_langgraph_gate_tool_resource_of_denies_bare_name():
    """fail-before: resource_of must be accepted and gate bare-name resources under denylist-only."""
    from keel.kernel.policy import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    kernel = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    tool = FakeTool("drop_table")
    gated = lc_gate_tool(kernel, tool, resource_of=lambda a, kw: a[0])

    assert gated("logs") == "ran drop_table(('logs',),{})"
    assert tool.calls == 1

    with pytest.raises(KeelDenied):
        gated("users")
    assert tool.calls == 1  # denylisted bare name never reached the tool body


def test_langgraph_gate_tool_without_resource_of_denies_bare_name():
    """omitting resource_of still denies a space-free denylisted token (heuristic collects it)."""
    from keel.kernel.policy import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    kernel = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    tool = FakeTool("drop_table")
    gated = lc_gate_tool(kernel, tool)  # resource_of defaults to None

    assert gated("logs") == "ran drop_table(('logs',),{})"
    with pytest.raises(KeelDenied):
        gated("users")
    assert tool.calls == 1
