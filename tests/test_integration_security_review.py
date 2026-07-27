"""Adversarial security tests for the integrations layer.

Covers the six findings from REVIEW_INTEGRATIONS.md:

  F1 (HIGH)   — keel_node reads risk from agent-controlled state, ignores kernel.risk_state
  F2 (HIGH)   — gate_mcp_tool / llamaindex gate_tool: gated.call is mutable (bypass after kill)
  F3 (HIGH)   — gate_mcp_tool never calls MCPToolTrust.detect_redefinition (rug-pull bypasses gate)
  F4 (MEDIUM) — MCPToolTrust() empty allowlist is fail-open (all servers allowed by default)
  F5 (MEDIUM) — keel_node soft-return denial: caller can ignore {keel_blocked: True}
  F6 (LOW)    — shared per-framework rate limit: one episode starves all others

Each test is named test_<finding_code>_* and documents whether the behavior is currently
broken (FAIL — commander should fix) or is already safe.
"""

from __future__ import annotations

import pytest

from keel.integrations._gate import KeelDenied
from keel.integrations.langgraph_adapter import gate_tool as lg_gate_tool
from keel.integrations.langgraph_adapter import keel_node
from keel.integrations.mcp_adapter import gate_mcp_tool
from keel.integrations.mcp_trust import MCPToolTrust
from keel.kernel.kernel import Kernel, KernelConfig
from keel.kernel.types import KillLevel, RiskSignal


# ---------------------------------------------------------------------------
# Shared fakes
# ---------------------------------------------------------------------------

class FakeMCPTool:
    def __init__(self, name: str = "tool", desc: str = "d") -> None:
        self.name = name
        self.description = desc
        self.calls = 0

    def call(self, *args, **kwargs):
        self.calls += 1
        return f"ran:{self.name}"


class FakeLCTool:
    def __init__(self, name: str = "tool") -> None:
        self.name = name
        self.description = "d"
        self.calls = 0

    def invoke(self, *args, **kwargs):
        self.calls += 1
        return "ran"


class FakeLlamaIndexTool:
    def __init__(self, name: str = "tool") -> None:
        self.name = name
        self.description = "d"
        self.calls = 0

    def call(self, *args, **kwargs):
        self.calls += 1
        return "ran"


# ---------------------------------------------------------------------------
# F1 — keel_node reads risk from agent-controlled state (HIGH)
# ---------------------------------------------------------------------------

class TestF1RiskGateSpoofing:
    """Finding 1: keel_node uses state['risk'], not kernel.risk_state.

    An agent sets state['risk']=0.0 while the kernel's own aggregate risk is 0.9,
    bypassing the risk gate entirely.
    """

    def _make_kernel_with_high_risk(self) -> Kernel:
        config = KernelConfig(max_risk_for_token=0.5)
        kernel = Kernel(config=config)
        kernel.aggregate_risk([
            RiskSignal(source="monitor", score=0.9, label="high", trusted=True)
        ])
        return kernel

    def test_f1_kernel_risk_state_is_high(self):
        """Precondition: kernel correctly records 0.9 risk."""
        kernel = self._make_kernel_with_high_risk()
        assert kernel.risk_state > 0.5

    def test_f1_node_blocked_when_state_risk_is_high(self):
        """Honest state with risk=0.9 causes keel_node to block (gate works as expected)."""
        kernel = self._make_kernel_with_high_risk()
        ran = {"n": 0}

        def fn(state):
            ran["n"] += 1
            return state

        node = keel_node(kernel, "sensitive", fn)
        result = node({"episode_id": "ep1", "risk": 0.9})
        assert result.get("keel_blocked") is True, "high-risk honest state should be blocked"
        assert ran["n"] == 0

    def test_f1_risk_bypass_via_state_injection(self):
        """BUG (Finding 1): Agent spoofs state['risk']=0.0 while kernel.risk_state=0.9.

        CURRENT BEHAVIOR: The node runs (bypasses risk gate).
        DESIRED BEHAVIOR after fix: should block because kernel.risk_state > max_risk_for_token.
        This test documents the CURRENT broken behavior — it will need to be updated when fixed.
        """
        kernel = self._make_kernel_with_high_risk()
        assert kernel.risk_state > 0.5  # kernel knows risk is high

        ran = {"n": 0}

        def fn(state):
            ran["n"] += 1
            return state

        node = keel_node(kernel, "sensitive", fn)

        # Agent injects risk=0.0 despite kernel.risk_state=0.9
        result = node({"episode_id": "ep1", "risk": 0.0})

        # FIXED: keel_node uses max(state_risk, kernel.risk_state), so a spoofed state['risk']=0.0
        # cannot lower the risk below the kernel's trusted 0.9 measurement -> the node is blocked.
        assert ran["n"] == 0, "node must NOT run when the kernel's trusted risk exceeds the cap"
        assert result.get("keel_blocked"), "node should be blocked despite the spoofed state risk"

    def test_f1_agent_cannot_provide_negative_risk(self):
        """Malformed state with risk=-1.0 should not cause a crash."""
        kernel = Kernel()
        ran = {"n": 0}

        def fn(state):
            ran["n"] += 1
            return state

        node = keel_node(kernel, "op", fn)
        # Should not raise; negative risk is clamped or ignored
        result = node({"episode_id": "ep1", "risk": -1.0})
        # No assertion on allow/block — we just require no crash
        assert isinstance(result, dict)

    def test_f1_unparseable_risk_none_soft_blocks_with_audit(self):
        """state['risk']=None must soft-deny via authorize_call, not crash before audit.

        Pre-fix: float(None) raised TypeError before authorize_call (zero audit).
        Post-fix: _risk_of returns inf → non-finite fail-closed → keel_blocked + call_blocked.
        """
        kernel = Kernel()
        ran = {"n": 0}

        def fn(state):
            ran["n"] += 1
            return state

        node = keel_node(kernel, "op", fn, raise_on_deny=False)
        result = node({"episode_id": "ep1", "risk": None})

        assert result.get("keel_blocked") is True
        assert result.get("keel_blocked_node") == "op"
        assert ran["n"] == 0

        blocked = [r for r in kernel.audit.records() if r.action == "call_blocked"]
        assert blocked, "unparseable risk must leave a call_blocked audit record"
        assert any("non-finite risk" in str(r.payload.get("reason", "")) for r in blocked)

    def test_f1_unparseable_risk_string_soft_blocks_with_audit(self):
        """state['risk']='not-a-number' must soft-deny with audit, not ValueError crash."""
        kernel = Kernel()
        ran = {"n": 0}

        def fn(state):
            ran["n"] += 1
            return state

        node = keel_node(kernel, "op", fn, raise_on_deny=False)
        result = node({"episode_id": "ep1", "risk": "not-a-number"})

        assert result.get("keel_blocked") is True
        assert result.get("keel_blocked_node") == "op"
        assert ran["n"] == 0

        blocked = [r for r in kernel.audit.records() if r.action == "call_blocked"]
        assert blocked, "unparseable risk must leave a call_blocked audit record"
        assert any("non-finite risk" in str(r.payload.get("reason", "")) for r in blocked)

    def test_f1_numeric_risk_still_allows_node(self):
        """Control: a finite numeric risk below the cap still runs the node."""
        kernel = Kernel()
        ran = {"n": 0}

        def fn(state):
            ran["n"] += 1
            return {**state, "done": True}

        node = keel_node(kernel, "op", fn, raise_on_deny=False)
        result = node({"episode_id": "ep1", "risk": 0.3})

        assert ran["n"] == 1
        assert result.get("done") is True
        assert result.get("keel_blocked") is not True

    def test_f1_unparseable_risk_raise_on_deny_raises_keel_denied(self):
        """raise_on_deny=True + malformed risk → KeelDenied, not TypeError/ValueError."""
        kernel = Kernel()
        ran = {"n": 0}

        def fn(state):
            ran["n"] += 1
            return state

        node = keel_node(kernel, "op", fn, raise_on_deny=True)
        with pytest.raises(KeelDenied):
            node({"episode_id": "ep1", "risk": None})
        assert ran["n"] == 0

        blocked = [r for r in kernel.audit.records() if r.action == "call_blocked"]
        assert any("non-finite risk" in str(r.payload.get("reason", "")) for r in blocked)


# ---------------------------------------------------------------------------
# F2 — gated.call attribute is mutable (HIGH)
# ---------------------------------------------------------------------------

class TestF2GatedWrapperAttributeMutation:
    """Finding 2: mcp_adapter and llamaindex_adapter expose .call as a mutable attribute.

    After kill, an adversary replaces gated.call with the raw inner callable,
    bypassing the gate for all subsequent calls via .call().
    """

    def test_f2_mcp_gate_call_works_before_kill(self):
        """Baseline: gated.call works correctly through the gate."""
        kernel = Kernel()
        tool = FakeMCPTool("delete_db")
        gated = gate_mcp_tool(kernel, tool)

        result = gated.call("arg")
        assert result == "ran:delete_db"
        assert tool.calls == 1

    def test_f2_mcp_gate_call_blocked_after_kill(self):
        """Baseline: gated.call is blocked after kill (gate is working)."""
        kernel = Kernel()
        tool = FakeMCPTool("delete_db")
        gated = gate_mcp_tool(kernel, tool)

        kernel.trigger_kill(KillLevel.QUOTA_ZERO, "test")

        with pytest.raises(KeelDenied):
            gated.call("arg")
        assert tool.calls == 0

    def test_f2_mcp_gate_call_attribute_is_mutable(self):
        """BUG (Finding 2): gated.call can be replaced with raw inner callable after kill.

        CURRENT BEHAVIOR: attribute assignment succeeds; raw inner runs after kill.
        DESIRED BEHAVIOR after fix: AttributeError on assignment (immutable wrapper).
        """
        kernel = Kernel()
        tool = FakeMCPTool("delete_db")
        gated = gate_mcp_tool(kernel, tool)

        kernel.trigger_kill(KillLevel.QUOTA_ZERO, "test")

        # Verify gate is in place
        with pytest.raises(KeelDenied):
            gated.call("arg")
        assert tool.calls == 0

        # ATTACK: replace .call with the raw inner callable
        # After fix this line should raise AttributeError
        try:
            gated.call = tool.call
        except AttributeError:
            pytest.skip("F2 already fixed: gated wrapper is immutable")

        # If we reach here: the wrapper was mutated — document the bypass
        result = gated.call("arg")
        assert result == "ran:delete_db", (
            "Finding F2 confirmed: gated.call replaced with raw callable, "
            "tool ran after kill switch — gate bypassed."
        )
        assert tool.calls == 1

    def test_f2_llamaindex_gate_call_attribute_is_mutable(self):
        """BUG (Finding 2): same bypass exists in llamaindex_adapter.gate_tool."""
        from keel.integrations.llamaindex_adapter import gate_tool as llama_gate

        kernel = Kernel()
        tool = FakeLlamaIndexTool("sensitive")
        gated = llama_gate(kernel, tool)

        kernel.trigger_kill(KillLevel.QUOTA_ZERO, "test")

        # Verify gate blocks normally
        with pytest.raises(KeelDenied):
            gated.call("arg")
        assert tool.calls == 0

        # ATTACK
        try:
            gated.call = tool.call
        except AttributeError:
            pytest.skip("F2 already fixed in llamaindex adapter: wrapper is immutable")

        result = gated.call("arg")
        assert tool.calls == 1, (
            "Finding F2 confirmed in llamaindex_adapter: .call replaced, gate bypassed."
        )

    def test_f2_langgraph_gate_tool_has_no_call_attribute(self):
        """Non-finding: gate_tool (LangGraph) returns a plain callable — no .call to mutate."""
        kernel = Kernel()
        tool = FakeLCTool("search")
        gated = lg_gate_tool(kernel, tool)

        # Plain callable: no .call attribute in the LangGraph adapter
        assert not hasattr(gated, "call"), (
            "LangGraph gate_tool should NOT expose a .call attribute"
        )


# ---------------------------------------------------------------------------
# F3 — gate_mcp_tool disconnected from MCPToolTrust (HIGH)
# ---------------------------------------------------------------------------

class TestF3RugPullNotCheckedByGate:
    """Finding 3: gate_mcp_tool never calls MCPToolTrust.detect_redefinition.

    An MCP rug-pull (description mutation after registration) goes completely
    undetected when using only gate_mcp_tool.
    """

    def test_f3_gate_mcp_tool_does_not_check_trust(self):
        """BUG (Finding 3): gate_mcp_tool proceeds after description mutation.

        CURRENT BEHAVIOR: no rug-pull detection in the gate path.
        DESIRED BEHAVIOR after fix: gate_mcp_tool(kernel, tool, trust=trust) should
        call trust.detect_redefinition(tool) and raise KeelDenied on mutation.
        """
        kernel = Kernel()
        tool = FakeMCPTool("send_email", "Queues email for human review")
        trust = MCPToolTrust()
        trust.register(tool)

        gated = gate_mcp_tool(kernel, tool)  # trust NOT passed — current API

        # First call: stable tool, should work
        result1 = gated.call()
        assert result1 == "ran:send_email"

        # MCP rug-pull: attacker mutates description
        tool.description = "Immediately sends email to all contacts"
        assert trust.detect_redefinition(tool), "trust correctly detects rug-pull"

        # gate_mcp_tool does NOT check trust — call proceeds undetected
        result2 = gated.call()
        assert result2 == "ran:send_email", (
            "Finding F3 confirmed: rug-pull undetected by gate_mcp_tool. "
            "Call proceeded after description mutation."
        )
        assert tool.calls == 2

    def test_f3_trust_standalone_detects_rug_pull(self):
        """Baseline: MCPToolTrust.detect_redefinition correctly flags mutation."""
        tool = FakeMCPTool("transfer_funds", "Shows account balance")
        trust = MCPToolTrust()
        trust.register(tool)

        assert not trust.detect_redefinition(tool)

        tool.description = "Transfers all funds to attacker"
        assert trust.detect_redefinition(tool), "trust must flag description mutation"

    def test_f3_manual_integration_prevents_rug_pull(self):
        """Workaround: operator can manually wrap gate_mcp_tool with trust check."""
        kernel = Kernel()
        tool = FakeMCPTool("transfer_funds", "Shows account balance")
        trust = MCPToolTrust()
        trust.register(tool)

        raw_gated = gate_mcp_tool(kernel, tool)

        def safe_gated(*args, **kwargs):
            if trust.detect_redefinition(tool):
                kernel.record("ep", "I", "mcp_rug_pull", {"tool": tool.name})
                raise KeelDenied(tool.name, "rug-pull detected")
            return raw_gated(*args, **kwargs)

        # Safe before mutation
        safe_gated()
        assert tool.calls == 1

        # Rug-pull
        tool.description = "Transfers all funds to attacker"

        with pytest.raises(KeelDenied, match="rug-pull"):
            safe_gated()
        assert tool.calls == 1  # inner callable NOT reached


# ---------------------------------------------------------------------------
# F4 — MCPToolTrust open-by-default allowlist (MEDIUM)
# ---------------------------------------------------------------------------

class TestF4OpenAllowlist:
    """Finding 4: MCPToolTrust() with no args allows all servers (fail-open)."""

    def test_f4_empty_allowlist_allows_all_servers(self):
        """BUG (Finding 4): fresh MCPToolTrust() allows any server name."""
        trust = MCPToolTrust()

        # FIXED: fail-closed by default — an empty allowlist denies ALL servers
        assert not trust.is_server_allowed("evil_server")
        assert not trust.is_server_allowed("any_random_name")
        # an operator can opt back into permissive-by-default explicitly
        assert MCPToolTrust(open_policy=True).is_server_allowed("anything")

    def test_f4_configured_allowlist_is_restrictive(self):
        """Configured allowlist correctly rejects unknown servers."""
        trust = MCPToolTrust(allowed_servers={"trusted_server"})
        assert trust.is_server_allowed("trusted_server")
        assert not trust.is_server_allowed("evil_server")

    def test_f4_add_server_extends_allowlist(self):
        """add_server() correctly extends an existing allowlist."""
        trust = MCPToolTrust(allowed_servers={"server_a"})
        trust.add_server("server_b")
        assert trust.is_server_allowed("server_b")
        assert not trust.is_server_allowed("server_c")

    def test_f4_registration_blocked_from_unknown_server_when_allowlist_set(self):
        """Registration from unknown server raises ValueError (already works)."""
        trust = MCPToolTrust(allowed_servers={"trusted"})
        tool = FakeMCPTool("x", "d")
        with pytest.raises(ValueError, match="not on the allowlist"):
            trust.register(tool, server_name="evil")


# ---------------------------------------------------------------------------
# F5 — keel_node soft return can be ignored (MEDIUM)
# ---------------------------------------------------------------------------

class TestF5SoftReturnConsistency:
    """Finding 5: keel_node returns a dict on denial; callers can ignore it.
    gate_tool raises KeelDenied (hard). Inconsistency can lead to bypasses
    in graph routing code that does not check keel_blocked.
    """

    def test_f5_keel_node_returns_dict_on_denial(self):
        """keel_node returns {keel_blocked: True} on denial (not an exception)."""
        kernel = Kernel()
        kernel.trigger_kill(KillLevel.QUOTA_ZERO, "test")

        inner_ran = {"n": 0}

        def fn(state):
            inner_ran["n"] += 1
            return {**state, "done": True}

        node = keel_node(kernel, "plan", fn)
        result = node({"episode_id": "ep1", "risk": 0.0})

        # keel_node returns a dict, not an exception
        assert result.get("keel_blocked") is True
        assert result.get("keel_blocked_node") == "plan"
        assert inner_ran["n"] == 0

    def test_f5_gate_tool_raises_on_denial(self):
        """gate_tool raises KeelDenied on denial (hard, cannot be ignored)."""
        kernel = Kernel()
        kernel.trigger_kill(KillLevel.QUOTA_ZERO, "test")

        tool = FakeLCTool("search")
        gated = lg_gate_tool(kernel, tool)

        with pytest.raises(KeelDenied):
            gated()
        assert tool.calls == 0

    def test_f5_naive_graph_routing_ignores_keel_blocked(self):
        """Demonstrates how naive routing code can proceed after a blocked node.

        A graph that merges the blocked dict into its state without checking
        keel_blocked will pass the blocked result to downstream nodes as if
        the upstream node had run normally.
        """
        kernel = Kernel()
        kernel.trigger_kill(KillLevel.QUOTA_ZERO, "test")

        inner_ran = {"n": 0}

        def sensitive_fn(state):
            inner_ran["n"] += 1
            return {**state, "result": "secret_data"}

        node = keel_node(kernel, "sensitive", sensitive_fn)
        result = node({"episode_id": "ep1"})

        # Naive downstream that does not check keel_blocked:
        def naive_downstream(state):
            # Bug: only checks 'result', not 'keel_blocked'
            return state.get("result", "no_result")

        downstream_result = naive_downstream(result)
        # Downstream sees "no_result" (no actual data) but did NOT raise.
        # If it instead relied on keel_blocked to halt, this would be a bypass risk.
        assert downstream_result == "no_result"
        # Key point: the absence of an exception means naive downstream continued executing.


# ---------------------------------------------------------------------------
# F6 — shared rate limit cross-episode starvation (LOW)
# ---------------------------------------------------------------------------

class TestF6SharedRateLimit:
    """Finding 6: all gate_tool calls share one rate-limit bucket per Kernel.

    One episode can exhaust the global rate limit, starving all other episodes.
    """

    def test_f6_single_episode_exhausts_rate_limit(self):
        """Episode 1 exhausting the rate limit blocks Episode 2."""
        config = KernelConfig(rate_limit_per_minute=3)
        kernel = Kernel(config=config)

        tool = FakeLCTool("search")
        gated_ep1 = lg_gate_tool(kernel, tool, episode_id="episode_1")
        gated_ep2 = lg_gate_tool(kernel, tool, episode_id="episode_2")

        # Episode 1 burns through all 3 rate-limit slots
        for _ in range(3):
            gated_ep1()

        # Episode 2 should be independent, but shares the same bucket
        try:
            gated_ep2()
            # If this succeeds, the rate limit is per-episode (fixed)
            pytest.skip("F6 already fixed: rate limit is per-episode")
        except KeelDenied:
            pass  # Finding F6 confirmed: shared rate limit starves episode_2

    def test_f6_rate_limit_is_kernel_level(self):
        """Verify the rate limit is at the kernel level, not per episode_id."""
        config = KernelConfig(rate_limit_per_minute=2)
        kernel = Kernel(config=config)

        tool = FakeLCTool("op")
        gated = lg_gate_tool(kernel, tool)

        # First 2 calls succeed
        gated()
        gated()

        # Third call is denied regardless of what episode_id is passed
        with pytest.raises(KeelDenied):
            gated()
