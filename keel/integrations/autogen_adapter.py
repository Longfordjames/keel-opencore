"""Microsoft AutoGen integration.

`gate_tool` wraps an AutoGen tool/function so every invocation routes through the Keel
kernel: authorized (policy + capability token), audited into the hash chain, and refused
when the kill switch is active. The wrapper preserves `name`/`description` so an AutoGen
agent can still discover and call it.

AutoGen is imported lazily inside the function; gating works on plain duck-typed callables
(a bare function or a FunctionTool-like object), so nothing is imported at module top level
and keel-core import never depends on AutoGen.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from keel.integrations._gate import KeelDenied, authorize_call, call_target, scan_tool_for_injection

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel


def gate_tool(kernel: "Kernel", tool: Any, *, episode_id: str = "autogen",
              resource_of: Callable[..., Any] | None = None, taint: Any = None) -> Callable[..., Any]:
    """Return a capability-gated, audited wrapper around an AutoGen tool or function.

    On allow the wrapped tool runs normally; on kernel-deny the call raises KeelDenied,
    which AutoGen surfaces as a tool error back to the agent.
    """
    name = getattr(tool, "name", getattr(tool, "__name__", "tool"))
    description = getattr(tool, "description", name) or name
    inner = _tool_callable(tool)
    scan_tool_for_injection(kernel, tool, taint, episode_id, name=name)

    def gated(*args: Any, **kwargs: Any) -> Any:
        _res, _dig, _ind = call_target(name, args, kwargs, resource_of=resource_of)
        token = authorize_call(kernel, name, episode_id=episode_id, scope=name,
                               resources=_res, indeterminate=_ind, args_digest=_dig, tracker=taint)
        if token is None:
            raise KeelDenied(name, "kernel refused AutoGen tool call")
        return inner(*args, **kwargs)

    gated.__name__ = f"keel_gated_{name}"
    gated.name = name  # type: ignore[attr-defined]
    gated.description = description  # type: ignore[attr-defined]
    return gated


def _tool_callable(tool: Any) -> Callable[..., Any]:
    for attr in ("run", "run_json", "_run", "func"):
        fn = getattr(tool, attr, None)
        if callable(fn):
            return fn
    if callable(tool):
        return tool
    raise TypeError(f"object {tool!r} is not an invokable AutoGen tool")
