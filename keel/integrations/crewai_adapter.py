"""CrewAI integration.

`gate_tool` wraps a CrewAI tool so every invocation routes through the Keel kernel:
authorized (policy + capability token), audited into the hash chain, and refused when the
kill switch is active. The returned object preserves `name`/`description` so a CrewAI agent
can still discover and call it.

CrewAI is imported lazily inside the function; the gating works on plain duck-typed tool
objects (what the tests use), so nothing is imported at module top level.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from keel.integrations._gate import KeelDenied, authorize_call, call_target, scan_tool_for_injection

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel


def gate_tool(kernel: "Kernel", tool: Any, *, episode_id: str = "crewai", resource_of=None, taint: Any = None) -> Any:
    """Return a capability-gated, audited wrapper around a CrewAI tool.

    On allow the wrapped tool runs normally; on kernel-deny the call raises KeelDenied
    (CrewAI surfaces the exception as a tool error back to the agent).
    """
    name = getattr(tool, "name", getattr(tool, "__name__", "tool"))
    inner = _tool_callable(tool)
    scan_tool_for_injection(kernel, tool, taint, episode_id, name=name)

    def gated(*args: Any, **kwargs: Any) -> Any:
        _res, _dig, _ind = call_target(name, args, kwargs, resource_of=resource_of)
        token = authorize_call(kernel, name, episode_id=episode_id, scope=name,
                               resources=_res, indeterminate=_ind, args_digest=_dig, tracker=taint)
        if token is None:
            raise KeelDenied(name, "kernel refused CrewAI tool call")
        return inner(*args, **kwargs)

    # Try to return a real crewai.tools.Tool when the framework is present, so the wrapper
    # is a drop-in; otherwise return the plain callable (which the tests and a bare crew
    # invocation can both call directly).
    wrapped = _maybe_wrap_native(name, getattr(tool, "description", name) or name, gated)
    if wrapped is not None:
        return wrapped
    gated.__name__ = f"keel_gated_{name}"
    gated.name = name  # type: ignore[attr-defined]
    gated.description = getattr(tool, "description", name)  # type: ignore[attr-defined]
    return gated


def _maybe_wrap_native(name: str, description: str, fn: Callable[..., Any]) -> Any | None:
    try:  # lazy, optional — only if CrewAI is actually installed
        from crewai.tools import tool as crewai_tool  # type: ignore
    except Exception:
        return None
    try:
        return crewai_tool(name)(fn)
    except Exception:
        return None


def _tool_callable(tool: Any) -> Callable[..., Any]:
    for attr in ("run", "_run", "func", "invoke", "_execute"):
        fn = getattr(tool, attr, None)
        if callable(fn):
            return fn
    if callable(tool):
        return tool
    raise TypeError(f"object {tool!r} is not an invokable CrewAI tool")
