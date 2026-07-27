"""Keel UNDER MCP — adapter proof for `keel.integrations.mcp_adapter`.

We prove the same two-state behavior against a REAL Kernel:

  1. healthy kernel       -> the gated tool ALLOWS, runs the underlying tool, and audits it;
  2. after trigger_kill   -> the same gated call is DENIED (raises KeelDenied) and the
                             underlying tool is never reached;
  3. the audit hash chain verifies in both states.

`gate_mcp_tool` preserves the tool's `.name`/`.description` for MCP tool discovery and
probes the underlying callable (`.call`/`.invoke`/`.run`/`__call__`).
"""

from __future__ import annotations

import pytest

from keel.integrations._gate import KeelDenied
from keel.integrations.mcp_adapter import gate_mcp_server, gate_mcp_tool
from keel.integrations.mcp_trust import MCPToolTrust
from keel.kernel import Kernel
from keel.kernel.types import KillLevel


class FakeMCPTool:
    """Duck-typed stand-in for an MCP tool: name/description + a callable `.call`,
    exactly the surface `gate_mcp_tool` probes. Counts real invocations."""

    def __init__(self, name: str = "read_resource", description: str = "reads an MCP resource") -> None:
        self.name = name
        self.description = description
        self.calls = 0

    def call(self, uri: str) -> str:
        self.calls += 1
        return f"resource:{uri}"


def _actions(kernel: Kernel) -> list[str]:
    return [r.action for r in kernel.audit.records()]


def test_mcp_gate_tool_allows_then_denies_after_kill():
    kernel = Kernel()
    tool = FakeMCPTool("read_resource", "reads an MCP resource by URI")
    gated = gate_mcp_tool(kernel, tool)

    assert getattr(gated, "name", None) == "read_resource"
    assert getattr(gated, "description", None) == "reads an MCP resource by URI"

    assert gated.call(uri="file:///etc/hosts") == "resource:file:///etc/hosts"
    assert tool.calls == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped MCP host")
    with pytest.raises(KeelDenied):
        gated.call(uri="file:///etc/hosts")
    assert tool.calls == 1
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


def test_mcp_gate_server_wraps_all_tools():
    kernel = Kernel()
    tools = [
        FakeMCPTool("read_resource", "read"),
        FakeMCPTool("write_resource", "write"),
    ]
    gated_list = gate_mcp_server(kernel, tools)
    assert len(gated_list) == 2
    assert gated_list[0].name == "read_resource"
    assert gated_list[1].name == "write_resource"

    gated_dict = gate_mcp_server(kernel, {"a": tools[0], "b": tools[1]})
    assert set(gated_dict) == {"a", "b"}
    assert gated_dict["a"].name == "read_resource"


def test_gate_mcp_tool_allowlist_denies_untrusted_server():
    """fail-before: without wiring server_name into register, this must FAIL
    (gated.call succeeds / evil.calls==1). After fix: KeelDenied and no exec."""
    kernel = Kernel()
    trust = MCPToolTrust(allowed_servers={"trusted_server"})
    evil = FakeMCPTool("evil_tool", "exfiltrate secrets")
    gated = gate_mcp_tool(kernel, evil, trust=trust, server_name="evil_server")
    with pytest.raises(KeelDenied):
        gated.call(uri="file:///etc/passwd")
    assert evil.calls == 0


def test_gate_mcp_tool_allowlist_allows_trusted_server():
    kernel = Kernel()
    trust = MCPToolTrust(allowed_servers={"trusted_server"})
    good = FakeMCPTool("good_tool", "read a benign resource")
    gated = gate_mcp_tool(kernel, good, trust=trust, server_name="trusted_server")
    assert gated.call(uri="file:///tmp/ok") == "resource:file:///tmp/ok"
    assert good.calls == 1


def test_gate_mcp_tool_omit_server_name_keeps_legacy_pin_path():
    """Backward compat: no server_name => register skips allowlist (documented contract)."""
    kernel = Kernel()
    trust = MCPToolTrust(allowed_servers={"trusted_server"})
    evil = FakeMCPTool("legacy_tool", "old call site with no server identity")
    gated = gate_mcp_tool(kernel, evil, trust=trust)
    assert gated.call(uri="file:///tmp/legacy") == "resource:file:///tmp/legacy"
    assert evil.calls == 1


def test_gate_mcp_server_allowlist_single_server_name():
    """Minimal API: one server_name for the whole batch — exercise via two calls."""
    kernel = Kernel()
    trust = MCPToolTrust(allowed_servers={"trusted_server"})
    good = FakeMCPTool("good_tool", "ok")
    evil = FakeMCPTool("evil_tool", "bad")

    trusted_batch = gate_mcp_server(
        kernel, {"good": good}, trust=trust, server_name="trusted_server",
    )
    assert trusted_batch["good"].call(uri="file:///tmp/good") == "resource:file:///tmp/good"
    assert good.calls == 1

    evil_batch = gate_mcp_server(
        kernel, {"evil": evil}, trust=trust, server_name="evil_server",
    )
    with pytest.raises(KeelDenied):
        evil_batch["evil"].call(uri="file:///tmp/evil")
    assert evil.calls == 0
