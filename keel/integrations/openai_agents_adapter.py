"""OpenAI Agents SDK integration.

`keel_guardrail` returns a guardrail callable the Agents SDK can run before a tool/agent
step: it authorizes + audits through the Keel kernel and returns a tripwire-style result
on denial. `gate_function_tool` wraps an Agents SDK function tool so each invocation routes
through kernel.authorize + audit, raising a refusal when denied.

The Agents SDK is imported lazily inside the functions; the gating works on plain
duck-typed objects (what the tests use), so nothing is imported at module top level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from keel.integrations._gate import KeelDenied, authorize_call, call_target, scan_tool_for_injection

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel


@dataclass
class GuardrailResult:
    """Mirrors the SDK's guardrail output shape closely enough to be consumed as one.

    `tripwire_triggered=True` tells the Agents SDK to halt the run (here: kernel denied).
    """

    tripwire_triggered: bool
    output_info: dict[str, Any]


def keel_guardrail(kernel: "Kernel", *, episode_id: str = "openai_agents") -> Callable[..., GuardrailResult]:
    """Return a guardrail function: allow -> tripwire False, kernel-deny -> tripwire True."""

    def guardrail(ctx: Any = None, agent: Any = None, tool_input: Any = None) -> GuardrailResult:
        name = _name_of(agent) or _name_of(ctx) or "agent_step"
        _res, _dig, _ind = call_target(name, (tool_input,) if tool_input is not None else (), {})
        token = authorize_call(kernel, name, episode_id=episode_id, scope=name, resources=_res, indeterminate=_ind, args_digest=_dig)
        if token is None:
            return GuardrailResult(True, {"name": name, "reason": "keel kernel denied"})
        return GuardrailResult(False, {"name": name})

    return guardrail


def gate_function_tool(kernel: "Kernel", tool: Any, *, episode_id: str = "openai_agents", resource_of=None, taint: Any = None) -> Any:
    """Wrap an Agents SDK function tool so each call is capability-gated + audited.

    Returns a callable with the tool's name/description preserved. A denied call raises
    KeelDenied (the SDK surfaces this as a tool failure / refusal to the model).

    Pass `taint` (a TaintTracker) to also scan the tool's model-facing text (name/description/metadata)
    for discovery-time injection at wrap time: a poisoned description taints the episode even if the
    tool is never called (the shared non-MCP injection seam).

    Pass `resource_of` (a `(args, kwargs) -> str | list[str]` callback) for exact extraction when the
    resource is nested in a way the default walk cannot see. Space-free bare names are collected by
    the shared heuristic and gated under a denylist-only policy.
    """
    name = _name_of(tool) or "function_tool"
    inner = _tool_callable(tool)
    scan_tool_for_injection(kernel, tool, taint, episode_id, name=name)

    def gated(*args: Any, **kwargs: Any) -> Any:
        _res, _dig, _ind = call_target(name, args, kwargs, resource_of=resource_of)
        token = authorize_call(kernel, name, episode_id=episode_id, scope=name, resources=_res, indeterminate=_ind, args_digest=_dig, tracker=taint)
        if token is None:
            raise KeelDenied(name, "kernel refused function-tool call")
        return inner(*args, **kwargs)

    gated.__name__ = name
    desc = getattr(tool, "description", None)
    if desc is not None:
        gated.__doc__ = desc
    return gated


def _tool_callable(tool: Any) -> Callable[..., Any]:
    for attr in ("on_invoke_tool", "invoke", "run", "func", "_func"):
        fn = getattr(tool, attr, None)
        if callable(fn):
            return fn
    if callable(tool):
        return tool
    raise TypeError(f"object {tool!r} is not an invokable function tool")


def _name_of(obj: Any) -> str:
    if obj is None:
        return ""
    return str(getattr(obj, "name", getattr(obj, "__name__", "")) or "")
