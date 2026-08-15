"""Framework-agnostic Keel adapter — kernel-gate ANY callable or tool-like object.

Every per-framework adapter (LangGraph, CrewAI, AutoGen, OpenAI Agents, LlamaIndex,
MCP, Temporal, ...) ends up doing the same two things: probe a tool object for its best
invokable, then wrap that invokable so each call routes through the Keel kernel
(authorize + audit + kill-switch refusal). This module consolidates that probe and that
wrap into one reusable, dependency-free entry point so a tool from *any* framework — or a
bare `def`/`lambda` — can be gated without writing a new adapter.

Pure stdlib: nothing third-party is imported, not even lazily. Gating works on plain
duck-typed objects, so no external package is ever required. On allow the wrapped callable
runs normally and the attempt is audited; on kernel-deny the call raises ``KeelDenied`` and
the wrapped callable is never reached. Exactly one quota unit is spent per call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from keel.integrations._gate import KeelDenied, authorize_call, call_target, scan_tool_for_injection

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel

# Attribute names probed, in priority order, to find a tool object's best invokable.
# This is the union of the per-framework probes consolidated into one ordering.
_INVOKABLE_ATTRS = (
    "run",
    "_run",
    "call",
    "invoke",
    "query",
    "func",
    "fn",
    "__call__",
    "execute",
    "_execute",
)


def resolve_callable(tool: Any) -> Callable[..., Any]:
    """Return the best invokable from *tool* by duck-typing.

    Probes a fixed set of attribute names in priority order; the first that resolves to a
    callable wins. If none match but *tool* is itself callable, return *tool*. Otherwise
    raise ``TypeError`` — *tool* is not an invokable tool.
    """
    for attr in _INVOKABLE_ATTRS:
        fn = getattr(tool, attr, None)
        if callable(fn):
            return fn
    if callable(tool):
        return tool
    raise TypeError(f"object {tool!r} is not an invokable tool")


def resolve_name(tool: Any, default: str = "tool") -> str:
    """Best-effort human-readable name for *tool*.

    Tries ``tool.name``, then ``tool.metadata.name``, then ``tool.__name__``; the first
    truthy value wins, else *default*. Falsy values (None, "") are skipped.
    """
    direct = getattr(tool, "name", None)
    if direct:
        return direct
    metadata = getattr(tool, "metadata", None)
    meta_name = getattr(metadata, "name", None)
    if meta_name:
        return meta_name
    dunder = getattr(tool, "__name__", None)
    if dunder:
        return dunder
    return default


def gate(
    kernel: "Kernel",
    tool: Any,
    *,
    name: str | None = None,
    scope: str | None = None,
    episode_id: str = "generic",
    risk: float = 0.0,
    taint: Any = None,
    resource_of=None,
) -> Callable[..., Any]:
    """Return a capability-gated, audited wrapper around any callable/tool *tool*.

    The resolved name is the explicit *name* arg if given, else ``resolve_name(tool)``.
    The capability scope is the explicit *scope* arg if given, else the resolved name.
    Each call routes through the kernel gating EVERY resource it touches: by default every
    path/URL/host AND every space-free bare token (a filename like ``id_rsa``, a table name)
    is collected from arguments (positional, keyword, nested in a list/dict, or bytes). Path-shaped
    resources are always gated; bare tokens are gated under a denylist-only ConstraintGate and when
    they are the only resources under an allowlist. Provide ``resource_of(args, kwargs) -> str | list[str]``
    for exact extraction when the resource is nested in a way the walk cannot see. On allow the
    underlying callable runs and the attempt is audited as ``call_allowed``; on deny (kill switch,
    rate limit, risk, or a denylisted/out-of-scope RESOURCE in any argument) the wrapper raises
    ``KeelDenied`` and the underlying callable is never reached.
    """
    resolved_name = name if name is not None else resolve_name(tool)
    resolved_scope = scope if scope is not None else resolved_name
    inner = resolve_callable(tool)
    description = getattr(tool, "description", resolved_name)

    # Discovery-time injection scan (shared seam): a poisoned description/metadata taints the episode at
    # wrap time when a TaintTracker is wired, regardless of whether the tool is ever called.
    scan_tool_for_injection(kernel, tool, taint, episode_id, name=resolved_name)

    def gated(*args: Any, **kwargs: Any) -> Any:
        resources, digest, indeterminate = call_target(resolved_name, args, kwargs, resource_of=resource_of)
        token = authorize_call(
            kernel,
            resolved_name,
            episode_id=episode_id,
            scope=resolved_scope,
            resources=resources,
            indeterminate=indeterminate,
            args_digest=digest,
            risk=risk,
            tracker=taint,
        )
        if token is None:
            raise KeelDenied(resolved_name, "kernel refused generic tool call")
        return inner(*args, **kwargs)

    gated.__name__ = f"keel_gated_{resolved_name}"
    gated.name = resolved_name  # type: ignore[attr-defined]
    gated.scope = resolved_scope  # type: ignore[attr-defined]
    gated.description = description  # type: ignore[attr-defined]
    return gated


def gate_all(
    kernel: "Kernel",
    tools: list[Any] | dict[Any, Any],
    *,
    episode_id: str = "generic",
    taint: Any = None,
    resource_of=None,
) -> list[Any] | dict[Any, Any]:
    """Gate every tool in *tools* (a list or a name->tool dict) via :func:`gate`.

    Returns the same container shape; a dict preserves its keys. ``resource_of`` threads EXACT resource
    extraction through to each tool (see :func:`gate`): pass a single callable applied to every tool, or
    a dict mapping the tool's key/name to its own ``resource_of`` callable.
    """
    def _ro(key: Any, tool: Any):
        if callable(resource_of):
            return resource_of
        if isinstance(resource_of, dict):
            return resource_of.get(key) or resource_of.get(resolve_name(tool))
        return None

    if isinstance(tools, dict):
        return {
            key: gate(kernel, tool, episode_id=episode_id, taint=taint, resource_of=_ro(key, tool))
            for key, tool in tools.items()
        }
    return [gate(kernel, tool, episode_id=episode_id, taint=taint, resource_of=_ro(None, tool)) for tool in tools]
