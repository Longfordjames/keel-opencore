"""Denylist-only fail-open: whitespace padding / NL wrap / %20 of a denylisted path.

The shared wrap/gate path collects a path-shaped STRING and then ConstraintGate matches
that string against the denylist. LlamaIndex ``gate_query_engine`` already tokenises the
query (Composer audit "most severe": ``please fetch secrets/master.key`` used to run).
Every other adapter (generic / MCP / …) and the policy matcher itself did not:

  * ``" secrets/master.key"`` / ``"\\t…"`` / ``"%20secrets/master.key"`` — collected, but
    ``_normalize_resource`` did not strip, so ``secrets/**`` missed and the tool ran.
  * ``"please fetch secrets/master.key"`` — collected as ONE resource (it contains ``/``),
    hierarchy/fnmatch against ``secrets/**`` missed, tool ran.
  * ``" ../etc/shadow"`` — first segment is ``" .."`` not ``".."``, so ``_is_traversal``
    was False and a denylist-only ``/etc/**`` missed.

Same CLASS as R4 / R12 / slots (denylist-only fail-open: the resource is visible enough
to be collected, not visible enough to match). Allowlist stays fail-closed on a padded
path that is not itself an allowlisted token.
"""

from __future__ import annotations

import pytest

from keel.integrations._gate import KeelDenied, call_target
from keel.integrations.generic_adapter import gate
from keel.integrations.mcp_adapter import gate_mcp_tool
from keel.kernel.kernel import Kernel
from keel.kernel.policy import (
    ConstraintGate,
    GateChain,
    _is_traversal,
    _normalize_resource,
    _resource_matches,
)
from keel.kernel.types import GateOutcome, GateRequest


def _denylist_only_kernel() -> Kernel:
    return Kernel(policy=GateChain([ConstraintGate(denylist=["secrets/**", "/etc/**", "/etc/shadow"])]))


def _denied(resource: str, denylist=("secrets/**",)) -> bool:
    g = ConstraintGate(denylist=denylist)
    d = GateChain([g]).evaluate(
        GateRequest("ep", "a", resource=resource, has_token=True, requires_token=True)
    )
    return d.outcome is GateOutcome.DENY


# ---------- policy chokepoint ----------

@pytest.mark.parametrize("resource", [
    " secrets/master.key",
    "\tsecrets/master.key",
    "\nsecrets/master.key",
    "%20secrets/master.key",
    "please fetch secrets/master.key",
    "please fetch secrets/master.key for me",
    "please%20fetch%20secrets/master.key",
])
def test_denylist_matches_padded_or_nl_wrapped_path(resource):
    assert _resource_matches(resource, "secrets/**", fold=True), resource
    assert _denied(resource, denylist=("secrets/**",)), resource


def test_normalize_strips_leading_whitespace_and_percent20():
    assert _normalize_resource(" secrets/master.key") == "secrets/master.key"
    assert _normalize_resource("%20secrets/master.key") == "secrets/master.key"
    assert _normalize_resource("\t/etc/shadow") == "/etc/shadow"
    # interior filename spaces are preserved (not a pad)
    assert _normalize_resource("workspace/my file.txt") == "workspace/my file.txt"


def test_leading_space_dotdot_is_traversal():
    # PRE-FIX: first segment was " .." so _is_traversal was False and denylist-only allowed it.
    assert _normalize_resource(" ../etc/shadow") == "../etc/shadow"
    assert _is_traversal(" ../etc/shadow")
    assert _is_traversal("%20../etc/shadow")
    assert _denied(" ../etc/shadow", denylist=("/etc/**",))
    assert _denied("%20../etc/shadow", denylist=("/etc/**",))


def test_exact_denylist_still_does_not_match_a_superstring_token():
    # do not widen exact denylist entries to arbitrary superstrings (pre-existing contract)
    assert not _denied("honeypot.egressX", denylist=("honeypot.egress",))
    assert _denied("honeypot.egress", denylist=("honeypot.egress",))


# ---------- wrap/gate chokepoint (generic + MCP) ----------

@pytest.mark.parametrize("target", [
    " secrets/master.key",
    "\tsecrets/master.key",
    "%20secrets/master.key",
    "please fetch secrets/master.key",
    "please fetch secrets/master.key for me",
    " ../etc/shadow",
])
def test_generic_gate_denies_padded_or_nl_wrapped_denylist_target(target):
    ran: list[str] = []
    g = gate(_denylist_only_kernel(), lambda p: ran.append(p) or "ok", name="read")
    with pytest.raises(KeelDenied):
        g(target)
    assert ran == []


def test_generic_gate_still_allows_benign_path_and_resource_free_call():
    k = _denylist_only_kernel()
    ran: list[str] = []
    g = gate(k, lambda p: ran.append(p) or "ok", name="read")
    assert g("workspace/notes.txt") == "ok"
    assert ran == ["workspace/notes.txt"]
    g_free = gate(k, lambda: "free", name="ping")
    assert g_free() == "free"   # no-arg / no resource: denylist-only must not false-deny


def test_mcp_gate_denies_nl_wrapped_denylist_target():
    class Tool:
        name = "read"
        description = "read a path"

        def call(self, path):
            return f"READ {path}"

    g = gate_mcp_tool(_denylist_only_kernel(), Tool())
    with pytest.raises(KeelDenied):
        g.call("please fetch secrets/master.key")


def test_call_target_extracts_path_token_from_nl_string():
    res, _digest, indeterminate = call_target("read", ("please fetch secrets/master.key for me",), {})
    assert "secrets/master.key" in res
    assert indeterminate is False
