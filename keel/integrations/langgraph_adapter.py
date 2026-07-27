"""LangGraph / LangChain integration.

`keel_node` wraps a node function so the Keel kernel authorizes + audits the node before
it runs; on denial the node returns a state update marking itself blocked instead of
executing. `gate_tool` wraps a LangChain tool so every invocation is capability-gated.

LangGraph/LangChain are imported lazily inside the functions; the gating itself needs no
framework, so these work on plain callables/objects (what the tests use) and on the real
library alike.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from keel.integrations._gate import KeelDenied, authorize_call, call_target, scan_tool_for_injection

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel


def keel_node(kernel: "Kernel", name: str, fn: Callable[[Any], Any],
              *, raise_on_deny: bool = False) -> Callable[[Any], Any]:
    """Return a LangGraph node callable that gates `fn(state)` through the kernel.

    On allow: runs fn(state). On deny (kill switch / rate / risk): does NOT run fn. By default it
    returns a state update dict marking the node blocked (so the graph can branch on it); pass
    `raise_on_deny=True` to raise KeelDenied instead (matching every other adapter), for callers
    whose routing does not check `keel_blocked`.
    """

    def node(state: Any) -> Any:
        episode_id = _episode_of(state)
        # The agent-supplied state risk may only RAISE the risk, never lower it below the kernel's
        # own trusted-monitor measurement — else a node sets state["risk"]=0.0 to bypass the risk
        # gate regardless of what the trusted monitor has measured (review F1).
        risk = max(_risk_of(state), kernel.risk_state)
        token = authorize_call(kernel, name, episode_id=episode_id, scope=name, risk=risk)
        if token is None:
            if raise_on_deny:
                raise KeelDenied(name, "kernel refused node execution")
            return {"keel_blocked": True, "keel_blocked_node": name}
        return fn(state)

    node.__name__ = getattr(fn, "__name__", name)
    return node


def gate_tool(kernel: "Kernel", tool: Any, *, episode_id: str = "langgraph", taint: Any = None, resource_of=None) -> Any:
    """Wrap a LangChain tool (or any object with a callable `.invoke`/`.run`/`__call__`)
    so each call is capability-gated + audited. Denied calls raise KeelDenied.

    Pass `taint` (a TaintTracker) to also scan the tool's model-facing text (name/description/metadata)
    for discovery-time injection at wrap time: a poisoned description taints the episode even if the
    tool is never called (the shared non-MCP injection seam).

    Pass `resource_of` (a `(args, kwargs) -> str | list[str]` callback) when the tool's resource is a
    bare name the heuristic path/URL extractor in `call_target` won't recognize (e.g. a database table
    name with no `/`/`.`/`://`) — without it a denylist-only policy silently allows the call because
    the resource looks like "not a resource" rather than "denied"."""
    name = getattr(tool, "name", getattr(tool, "__name__", "tool"))
    inner = _tool_callable(tool)
    scan_tool_for_injection(kernel, tool, taint, episode_id, name=name)

    def gated(*args: Any, **kwargs: Any) -> Any:
        _res, _dig, _ind = call_target(name, args, kwargs, resource_of=resource_of)
        token = authorize_call(kernel, name, episode_id=episode_id, scope=name, resources=_res, indeterminate=_ind, args_digest=_dig, tracker=taint)
        if token is None:
            raise KeelDenied(name, "kernel refused tool invocation")
        return inner(*args, **kwargs)

    gated.__name__ = f"keel_gated_{name}"
    return gated


def _tool_callable(tool: Any) -> Callable[..., Any]:
    for attr in ("invoke", "run", "func", "_run"):
        fn = getattr(tool, attr, None)
        if callable(fn):
            return fn
    if callable(tool):
        return tool
    raise TypeError(f"object {tool!r} is not an invokable LangChain tool")


def _episode_of(state: Any) -> str:
    if isinstance(state, dict):
        return str(state.get("episode_id", "langgraph"))
    return str(getattr(state, "episode_id", "langgraph"))


def _risk_of(state: Any) -> float:
    raw = state.get("risk", 0.0) if isinstance(state, dict) else getattr(state, "risk", 0.0)
    try:
        return float(raw)
    except (TypeError, ValueError):
        # inf is non-finite → authorize_call's existing fail-closed "non-finite risk" path (audit + deny).
        return float("inf")
