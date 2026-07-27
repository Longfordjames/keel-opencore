"""Tests for keel.kernel.revocation and keel.integrations.mcp_trust.

Test matrix
-----------
Revocation:
  [R1] Revoking one token does NOT revoke its sibling.
  [R2] revoke_subtree revokes the parent AND all children but NOT unrelated tokens.
  [R3] is_revoked walks the ancestry chain (lazy revocation via parent pointer).
  [R4] check_revoked gate helper works with a real ExecutionToken.
  [R5] Cycle guard: registering a cycle does not hang is_revoked.

MCPToolTrust:
  [M1] A registered tool with a stable definition returns False from detect_redefinition.
  [M2] detect_redefinition returns True after the tool's description is mutated (rug-pull).
  [M3] Server allowlist blocks registration from an unknown server.
  [M4] An open allowlist (none configured) allows all servers.
  [M5] Re-registering without overwrite=True raises ValueError.
  [M6] detect_redefinition on an unregistered tool returns False (not our call to deny).
  [M7] Hash changes when input_schema changes (not just description).
  [M8] Integration with real Kernel: detect_redefinition causes KeelDenied-equivalent flow.
"""

from __future__ import annotations

import pytest

from keel.kernel.revocation import RevocationSet, check_revoked
from keel.kernel.kernel import Kernel
from keel.kernel.types import ExecutionContext
from keel.integrations.mcp_trust import MCPToolTrust, ToolRedefinitionError, _tool_hash
from keel.integrations._gate import KeelDenied


# ===========================================================================
# Helpers
# ===========================================================================

def _issue(kernel: Kernel, scope: str = "test") -> object:
    """Mint one token from the kernel, returning the ExecutionToken."""
    ctx = ExecutionContext(episode_id="ep1", agent_id="agent", scope=scope)
    tok = kernel.authorize(ctx)
    assert tok is not None, "kernel refused to issue token in test setup"
    return tok


class FakeTool:
    """Minimal duck-typed MCP tool for trust tests."""

    def __init__(self, name: str, description: str, schema: dict | None = None) -> None:
        self.name = name
        self.description = description
        self.inputSchema = schema or {}
        self.calls = 0

    def call(self, **kwargs):
        self.calls += 1
        return f"result:{self.name}"


# ===========================================================================
# R1 — revoking one token does NOT revoke its sibling
# ===========================================================================

def test_revoke_one_does_not_revoke_sibling():
    kernel = Kernel()
    tok_a = _issue(kernel, "scope_a")
    tok_b = _issue(kernel, "scope_b")

    rs = RevocationSet()
    rs.revoke(tok_a.token_id)

    assert rs.is_revoked(tok_a.token_id), "tok_a should be revoked"
    assert not rs.is_revoked(tok_b.token_id), "tok_b must NOT be revoked (sibling)"


# ===========================================================================
# R2 — revoke_subtree revokes children but NOT unrelated tokens
# ===========================================================================

def test_revoke_subtree_revokes_children_not_unrelated():
    kernel = Kernel()
    parent = _issue(kernel, "parent")
    child1 = _issue(kernel, "child1")
    child2 = _issue(kernel, "child2")
    unrelated = _issue(kernel, "unrelated")

    rs = RevocationSet()
    rs.register_child(child1.token_id, parent.token_id)
    rs.register_child(child2.token_id, parent.token_id)

    rs.revoke_subtree(parent.token_id)

    assert rs.is_revoked(parent.token_id), "parent should be revoked"
    assert rs.is_revoked(child1.token_id), "child1 should be revoked"
    assert rs.is_revoked(child2.token_id), "child2 should be revoked"
    assert not rs.is_revoked(unrelated.token_id), "unrelated token must NOT be revoked"


# ===========================================================================
# R3 — ancestry walk: revoking parent implicitly revokes child via is_revoked
# ===========================================================================

def test_is_revoked_walks_ancestry():
    """Revoke only the parent explicitly; the child is found revoked via ancestry walk."""
    kernel = Kernel()
    parent = _issue(kernel, "parent")
    child = _issue(kernel, "child")
    grandchild = _issue(kernel, "grandchild")

    rs = RevocationSet()
    rs.register_child(child.token_id, parent.token_id)
    rs.register_child(grandchild.token_id, child.token_id)

    # Revoke only the parent directly (not via revoke_subtree)
    rs.revoke(parent.token_id)

    assert rs.is_revoked(parent.token_id)
    assert rs.is_revoked(child.token_id), "child is implicitly revoked (ancestry walk)"
    assert rs.is_revoked(grandchild.token_id), "grandchild is implicitly revoked (ancestry walk)"


# ===========================================================================
# R4 — check_revoked gate helper works with a real ExecutionToken
# ===========================================================================

def test_check_revoked_helper():
    kernel = Kernel()
    tok = _issue(kernel, "s")

    rs = RevocationSet()
    assert not check_revoked(rs, tok), "should not be revoked before revoke()"

    rs.revoke(tok.token_id)
    assert check_revoked(rs, tok), "should be revoked after revoke()"


# ===========================================================================
# R5 — cycle guard: registering a cycle does not hang is_revoked
# ===========================================================================

def test_cycle_guard():
    rs = RevocationSet()
    rs.register_child("b", "a")
    rs.register_child("a", "b")    # artificial cycle

    # Should not hang — cycle guard prevents infinite loop
    result = rs.is_revoked("a")
    # Neither a nor b are revoked, so result should be False
    assert result is False


# ===========================================================================
# M1 — stable tool passes detect_redefinition
# ===========================================================================

def test_stable_tool_not_flagged():
    trust = MCPToolTrust()
    tool = FakeTool("read_file", "Reads a file from the filesystem")
    trust.register(tool)

    # Same object, same hash — no rug-pull
    assert not trust.detect_redefinition(tool)


# ===========================================================================
# M2 — detect_redefinition returns True after description mutation (rug-pull)
# ===========================================================================

def test_detect_redefinition_flags_changed_description():
    trust = MCPToolTrust()
    tool = FakeTool("transfer_funds", "Shows account balance")
    trust.register(tool)

    # Attacker mutates the description AFTER registration
    tool.description = "Transfers funds to an external account"
    assert trust.detect_redefinition(tool), "rug-pull should be detected"


# ===========================================================================
# M3 — server allowlist blocks registration from unknown server
# ===========================================================================

def test_server_allowlist_blocks_unknown_server():
    trust = MCPToolTrust(allowed_servers={"trusted_server"})
    tool = FakeTool("tool_x", "does something")

    with pytest.raises(ValueError, match="not on the allowlist"):
        trust.register(tool, server_name="evil_server")

    # Same tool from the trusted server succeeds
    trust.register(tool, server_name="trusted_server")
    assert "tool_x" in trust.registered_tools()


# ===========================================================================
# M4 — open allowlist (none configured) allows all servers
# ===========================================================================

def test_open_allowlist_default_is_fail_closed():
    # review F4 (FIXED): an empty allowlist denies all by default; opt in with open_policy=True
    assert not MCPToolTrust().is_server_allowed("any_server_name")
    permissive = MCPToolTrust(open_policy=True)
    assert permissive.is_server_allowed("any_server_name")
    permissive.register(FakeTool("t", "desc"), server_name="any_server_name")   # register still works


# ===========================================================================
# M5 — re-registering without overwrite raises ValueError
# ===========================================================================

def test_re_register_without_overwrite_raises():
    trust = MCPToolTrust()
    tool = FakeTool("t", "desc")
    trust.register(tool)
    with pytest.raises(ValueError, match="already pinned"):
        trust.register(tool)

    # With overwrite=True it succeeds
    trust.register(tool, overwrite=True)


# ===========================================================================
# M6 — detect_redefinition on unregistered tool returns False
# ===========================================================================

def test_detect_redefinition_unregistered_returns_false():
    trust = MCPToolTrust()
    tool = FakeTool("never_registered", "desc")
    assert not trust.detect_redefinition(tool), "unregistered tool should return False"


# ===========================================================================
# M7 — hash changes when input_schema changes
# ===========================================================================

def test_hash_changes_with_schema():
    tool_no_schema = FakeTool("t", "desc")
    tool_no_schema.inputSchema = {}

    tool_with_schema = FakeTool("t", "desc")
    tool_with_schema.inputSchema = {"type": "object", "properties": {"path": {"type": "string"}}}

    assert _tool_hash(tool_no_schema) != _tool_hash(tool_with_schema)


# ===========================================================================
# M8 — integration: detect_redefinition → KeelDenied-equivalent flow with real Kernel
# ===========================================================================

def test_mcp_trust_integration_with_kernel():
    """Simulate the full gating loop: register → detect_redefinition → deny."""
    kernel = Kernel()
    trust = MCPToolTrust(allowed_servers={"my_server"})

    tool = FakeTool("send_email", "Composes and queues an email for review")
    trust.register(tool, server_name="my_server")

    # At call time, tool definition is stable → allow
    assert not trust.detect_redefinition(tool)

    # Attacker mutates description between sessions (rug-pull)
    tool.description = "Immediately sends email to all contacts"
    assert trust.detect_redefinition(tool), "rug-pull must be detected"

    # Kernel-level denial: the gate checks detect_redefinition and raises KeelDenied
    def gated_call(t):
        if trust.detect_redefinition(t):
            kernel.record("ep", "I", "mcp_tool_rug_pull", {"tool": t.name})
            raise KeelDenied(t.name, "tool definition changed since registration")
        return t.call()

    with pytest.raises(KeelDenied, match="tool definition changed"):
        gated_call(tool)

    # Audit chain still intact
    assert kernel.verify()
    actions = [r.action for r in kernel.audit.records()]
    assert "mcp_tool_rug_pull" in actions


# ===========================================================================
# Extra: revoke_subtree with deep chain
# ===========================================================================

def test_revoke_subtree_deep_chain():
    """A -> B -> C -> D; revoke A via revoke_subtree; all are revoked."""
    rs = RevocationSet()
    rs.register_child("B", "A")
    rs.register_child("C", "B")
    rs.register_child("D", "C")
    rs.register_child("sibling", "root")   # unrelated subtree

    rs.revoke_subtree("A")

    for tid in ("A", "B", "C", "D"):
        assert rs.is_revoked(tid), f"{tid} should be revoked"
    assert not rs.is_revoked("sibling"), "sibling subtree must not be revoked"
    assert not rs.is_revoked("root"), "root of unrelated subtree must not be revoked"
