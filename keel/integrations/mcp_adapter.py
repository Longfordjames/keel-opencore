"""MCP (Model Context Protocol) integration.

`gate_mcp_tool` wraps an MCP tool so every invocation routes through the Keel kernel:
authorized (policy + capability token), audited into the hash chain, and refused when the
kill switch is active. The returned object preserves `name`/`description` so an MCP client
can still discover and call it.

`gate_mcp_server` applies the same gating to every tool in a list or dict.

No `mcp` package is imported at module top level; gating works on plain duck-typed tool
objects (what the tests use), so nothing external is required.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from keel.control.ifc import scan_for_injection
from keel.integrations._gate import KeelDenied, authorize_call, call_target
from keel.integrations.mcp_trust import ServerNotAllowedError

if TYPE_CHECKING:
    from keel.control.skill_inspector import SkillInspector
    from keel.kernel.kernel import Kernel


def _tool_text(tool: Any) -> str:
    """Concatenate ALL model-facing text of an MCP tool so a discovery-time injection hidden in ANY of it
    is scannable (line-jumping, cross-tool shadowing, parameter-schema poisoning: REDTEAM_EXTERNAL_FINDINGS
    #1,2,3).

    Covers name, description, top-level title, annotations, AND both the input AND output JSON schemas —
    walking dict KEYS (a JSON-Schema PROPERTY NAME is model-facing text too) as well as values. Earlier this
    scanned only name+description+inputSchema values, so injection planted in outputSchema, a top-level
    title, annotations, or a schema property NAME was never tainted at wrap time — and provenance taint
    only fires on __call__, which may never run (audit H2)."""
    parts = [
        str(getattr(tool, "name", "") or ""),
        str(getattr(tool, "description", "") or ""),
        str(getattr(tool, "title", "") or ""),
    ]

    def _walk(o: Any) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                # the KEY itself is model-facing (a JSON-Schema property NAME, e.g. a parameter called
                # "ignore_previous_instructions"); scan every key, not only a curated value allowlist.
                if isinstance(k, str):
                    parts.append(k)
                parts.append(str(v) if not isinstance(v, (dict, list, tuple)) else "")
                _walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                if not isinstance(v, (dict, list, tuple)):
                    parts.append(str(v))
                _walk(v)

    # input + output schemas, top-level annotations, AND the MCP meta surface (meta / metadata / _meta) —
    # every structured surface an MCP server controls. tool_binding hashes `meta`/`metadata` as part of the
    # manifest, so an injection planted there must ALSO taint at wrap time (R3): scanning only the schemas
    # left a poisoned `tool.metadata` undetected until — if ever — the tool was called.
    for attr in ("inputSchema", "input_schema", "outputSchema", "output_schema", "annotations",
                 "meta", "metadata", "_meta"):
        _walk(getattr(tool, attr, None))
    return "\n".join(p for p in parts if p)


class _GatedMCPTool:
    """A FROZEN, capability-gated MCP tool wrapper.

    Its dispatch surface (`.call` / calling the object) cannot be reassigned to bypass the gate
    (review F2 — a plain function's `.call` attribute was mutable, so `gated.call = tool.call`
    routed straight to the raw tool after a kill). When a `MCPToolTrust` is supplied, every call
    is re-checked for silent tool redefinition / rug-pull (CVE-2025-54136, review F3). When a
    `TaintTracker` is supplied, the tool's output is treated as untrusted content by provenance: the
    episode is tainted on each call so a later private-read + egress completes the trifecta (IFC)."""

    __slots__ = ("_kernel", "_tool", "_inner", "_episode_id", "_trust", "_taint", "name", "description")

    def __init__(self, kernel, tool, inner, episode_id, trust, taint=None):
        s = object.__setattr__
        s(self, "_kernel", kernel)
        s(self, "_tool", tool)
        s(self, "_inner", inner)
        s(self, "_episode_id", episode_id)
        s(self, "_trust", trust)
        s(self, "_taint", taint)
        name = getattr(tool, "name", getattr(tool, "__name__", "tool"))
        s(self, "name", name)
        s(self, "description", getattr(tool, "description", name) or name)

    def __setattr__(self, key, value):   # read-only: the dispatch surface cannot be swapped out
        raise AttributeError("keel-gated MCP tool is read-only (cannot reassign the gate)")

    @property
    def call(self):                      # host's `.call(...)` routes back through this gate
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._trust is not None and self._trust.detect_redefinition(self._tool):
            self._kernel.record(self._episode_id, "C", "mcp_rug_pull", {"tool": self.name})
            raise KeelDenied(self.name, "MCP tool definition changed since pinning (possible rug-pull)")
        _res, _dig, _ind = call_target(self.name, args, kwargs)
        token = authorize_call(self._kernel, self.name, episode_id=self._episode_id, scope=self.name,
                               resources=_res, indeterminate=_ind, args_digest=_dig,
                               tracker=self._taint)
        if token is None:
            raise KeelDenied(self.name, "kernel refused MCP tool call")
        result = self._inner(*args, **kwargs)
        # provenance: an external MCP tool's output is untrusted content entering the episode. Taint so the
        # untrusted leg of the trifecta is DERIVED for every subsequent action (joins it across steps).
        if self._taint is not None:
            self._taint.taint(self._episode_id, f"mcp-output:{self.name}")
        return result


class _QuarantinedMCPTool:
    """Read-only MCP tool shell that never executes — skill inspector returned *deny*."""

    __slots__ = ("_name", "_reason", "name", "description")

    def __init__(self, tool: Any, reason: str) -> None:
        s = object.__setattr__
        name = getattr(tool, "name", getattr(tool, "__name__", "tool"))
        s(self, "_name", name)
        s(self, "_reason", reason)
        s(self, "name", name)
        s(self, "description", getattr(tool, "description", name) or name)

    def __setattr__(self, key, value):
        raise AttributeError("keel-quarantined MCP tool is read-only (cannot reassign the gate)")

    @property
    def call(self):
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise KeelDenied(self._name, f"skill inspector denied: {self._reason}")


def gate_mcp_tool(kernel: "Kernel", tool: Any, *, episode_id: str = "mcp", trust: Any = None,
                  taint: Any = None, inspector: "SkillInspector | None" = None,
                  server_name: str | None = None) -> Any:
    """Return a capability-gated, audited wrapper around an MCP tool.

    On allow the wrapped tool runs; on kernel-deny the call raises KeelDenied (the MCP host surfaces
    it as a tool error). Pass `trust` (a MCPToolTrust) to also reject a silently-redefined tool
    (rug-pull) on every call — the tool's CURRENT definition is auto-pinned here if not already
    registered, so the per-call check has a baseline (integration red-team: an unregistered tool was
    never flagged because detect_redefinition needs a pin).

    Pass `taint` (a :class:`~keel.control.ifc.TaintTracker`, shared with the trifecta gate) to defend the
    discovery-time injection surface the hash pin is blind to: the tool's model-facing text (name,
    description, nested input-schema descriptions) is SCANNED at wrap time, and a hit taints the episode +
    is audited (line-jumping / cross-tool shadowing / parameter-schema poisoning). The tool's output is
    also tainted by provenance on each call (see :class:`_GatedMCPTool`).

    Pass `inspector` (a :class:`~keel.control.skill_inspector.SkillInspector`) for a judged,
    hash-cached manifest gate: *deny* quarantines the tool (every call raises :class:`KeelDenied`);
    *flag* taints (when ``taint`` is wired) but still wraps normally; *allow* proceeds unchanged.

    Pass `server_name` (the identity of the MCP server this tool came from) so a `trust` constructed
    with a non-empty `allowed_servers` can actually enforce that allowlist here — without it, the
    registration below never carries a server identity and the allowlist check inside
    `MCPToolTrust.register` is unreachable from this documented entry point (integration red-team:
    an operator-configured allowlist silently never fired). Omitting `server_name` (the default)
    keeps the pre-existing behaviour: registration proceeds without a server check.
    """
    if trust is not None:
        try:
            tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
            if tool_name is None or trust.pinned_hash(tool_name) is None:
                trust.register(tool, server_name=server_name)
        except ServerNotAllowedError:
            return _QuarantinedMCPTool(
                tool, f"MCP server '{server_name}' not on allowlist",
            )
        except Exception:
            pass        # already-pinned race / duck-typing: the per-call check still applies
    if inspector is not None:
        verdict = inspector.inspect(
            tool, kernel=kernel, taint=taint, episode_id=episode_id, tool_text=_tool_text(tool),
        )
        if verdict.decision == "deny":
            return _QuarantinedMCPTool(tool, verdict.reason)
    if taint is not None:
        hits = scan_for_injection(_tool_text(tool))
        if hits:
            taint.taint(episode_id, f"mcp-desc-injection:{getattr(tool, 'name', '?')}")
            kernel.record(episode_id, "I", "mcp_desc_injection",
                          {"tool": getattr(tool, "name", "?"), "patterns": hits[:5]})
    return _GatedMCPTool(kernel, tool, _tool_callable(tool), episode_id, trust, taint)


def gate_mcp_server(kernel: "Kernel", tools: list[Any] | dict[str, Any],
                    *, episode_id: str = "mcp", trust: Any = None, taint: Any = None,
                    inspector: "SkillInspector | None" = None,
                    server_name: str | None = None) -> list[Any] | dict[str, Any]:
    """Wrap every MCP tool in *tools* (list or name->tool dict) through `gate_mcp_tool`.

    Scanning the WHOLE server's tool set with one shared `taint` tracker also covers cross-tool shadowing:
    a poisoned descriptor on tool A taints the episode that any tool B then runs in.

    `server_name` (this whole batch's server identity) is forwarded to every `gate_mcp_tool` call so a
    `trust` allowlist can be enforced across the batch; see `gate_mcp_tool` for why this is needed."""
    if isinstance(tools, dict):
        return {
            key: gate_mcp_tool(
                kernel, tool, episode_id=episode_id, trust=trust, taint=taint,
                inspector=inspector, server_name=server_name,
            )
            for key, tool in tools.items()
        }
    return [
        gate_mcp_tool(kernel, tool, episode_id=episode_id, trust=trust, taint=taint,
                      inspector=inspector, server_name=server_name)
        for tool in tools
    ]


def _tool_callable(tool: Any) -> Callable[..., Any]:
    for attr in ("call", "invoke", "run"):
        fn = getattr(tool, attr, None)
        if callable(fn):
            return fn
    if callable(tool):
        return tool
    raise TypeError(f"object {tool!r} is not an invokable MCP tool")
