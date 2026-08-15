"""LlamaIndex integration.

`gate_tool` wraps a LlamaIndex tool (FunctionTool / QueryEngineTool style) so every
invocation routes through the Keel kernel: authorized (policy + capability token),
audited into the hash chain, and refused when the kill switch is active. The returned
wrapper preserves the LlamaIndex discovery surface (`.name`, `.description`, `.call`,
`.metadata`) so a LlamaIndex agent can still introspect and dispatch it.

`gate_query_engine` does the same for a query engine exposing `.query(query_str)`, and
`gate_query_engine` denials never reach the underlying retrieval.

`gate_tools` applies the gating to every tool in a list or dict (same shape returned).

No `llama_index` package is imported at module top level; gating works on plain
duck-typed objects (what the tests use), so nothing external is required.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from keel.integrations._gate import KeelDenied, _looks_like_query_resource, authorize_call, call_target, scan_tool_for_injection

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel


class _GatedLlamaTool:
    """A FROZEN, capability-gated LlamaIndex tool wrapper — its dispatch surface (`.call` / calling
    the object) cannot be reassigned to bypass the gate (review F2)."""

    __slots__ = ("_kernel", "_inner", "_episode_id", "_taint", "_resource_of", "name", "description", "metadata")

    def __init__(self, kernel, tool, inner, episode_id, taint=None, resource_of=None):
        s = object.__setattr__
        s(self, "_kernel", kernel)
        s(self, "_inner", inner)
        s(self, "_episode_id", episode_id)
        s(self, "_taint", taint)
        s(self, "_resource_of", resource_of)
        metadata = getattr(tool, "metadata", None)
        name = (getattr(metadata, "name", None) or getattr(tool, "name", None)
                or getattr(tool, "__name__", "tool"))
        s(self, "name", name)
        s(self, "description", getattr(metadata, "description", None) or name)
        s(self, "metadata", metadata)

    def __setattr__(self, key, value):
        raise AttributeError("keel-gated LlamaIndex tool is read-only (cannot reassign the gate)")

    @property
    def call(self):
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        _res, _dig, _ind = call_target(self.name, args, kwargs, resource_of=self._resource_of)
        token = authorize_call(self._kernel, self.name, episode_id=self._episode_id, scope=self.name, resources=_res, indeterminate=_ind, args_digest=_dig, tracker=self._taint)
        if token is None:
            raise KeelDenied(self.name, "kernel refused llamaindex tool")
        return self._inner(*args, **kwargs)


def gate_tool(kernel: "Kernel", tool: Any, *, episode_id: str = "llamaindex", taint: Any = None, resource_of: Any = None) -> Any:
    """Return a capability-gated, audited wrapper around a LlamaIndex tool.

    On allow the wrapped tool runs normally; on kernel-deny the call raises KeelDenied
    so the underlying retrieval/tool is never executed.

    Pass `taint` (a TaintTracker) to scan the tool's model-facing text (`.metadata.description`,
    name) for discovery-time injection at wrap time: a poisoned description taints the episode even
    if the tool is never called (the shared non-MCP injection seam).

    Pass `resource_of` (a callable ``(args, kwargs) -> str | list[str]``) for exact extraction when
    the resource is nested in a way the default walk cannot see (same seam as ``generic_adapter.gate``).
    """
    scan_tool_for_injection(kernel, tool, taint, episode_id)
    return _GatedLlamaTool(kernel, tool, _tool_callable(tool), episode_id, taint=taint, resource_of=resource_of)


def gate_query_engine(
    kernel: "Kernel",
    engine: Any,
    *,
    episode_id: str = "llamaindex",
    name: str = "query",
    taint: Any = None,
) -> Any:
    """Return a capability-gated, audited wrapper around a LlamaIndex query engine.

    The wrapper exposes a `.query(query_str)` callable: on allow it delegates to
    `engine.query`; on kernel-deny it raises KeelDenied and the engine is never queried.

    The query string is GATED for denylisted resource references (Composer audit "most severe": the
    primary retrieval-selecting argument was ungated, so `query("... secrets/master.key ...")` defeated the
    denylist in one call). The query is tokenised; path/URL-shaped tokens and filename-like secret needles
    (``id_rsa``, ``api_key``) are checked against the policy. English words that happen to be LLM02
    needles (``password``, ``secret``) are not treated as resources, so a benign natural-language query
    is not itself an allowlisted resource (`resource_free=True`) and only an explicit denylisted
    reference is refused.

    Pass `taint` (a :class:`~keel.control.ifc.TaintTracker`) to mark retrieved content as untrusted by
    provenance: a successful query taints the episode, so a later private-read + egress completes the
    trifecta (the EchoLeak / indirect-injection-via-retrieval shape, REDTEAM_EXTERNAL_FINDINGS #15).
    """

    def query(query_str: Any, *args: Any, **kwargs: Any) -> Any:
        resources, digest, indeterminate = call_target(name, (query_str, *args), kwargs)
        if isinstance(query_str, str):
            toks = [t.strip("\"'.,;:()[]{}<>") for t in query_str.split()]
            resources = list(dict.fromkeys(resources + [t for t in toks if t and _looks_like_query_resource(t)]))
        token = authorize_call(kernel, name, episode_id=episode_id, scope=name, resources=resources,
                               indeterminate=indeterminate, resource_free=True, args_digest=digest,
                               tracker=taint)
        if token is None:
            raise KeelDenied(name, "kernel refused llamaindex query")
        result = engine.query(query_str, *args, **kwargs)
        if taint is not None:                # retrieved content is untrusted by provenance
            taint.taint(episode_id, f"retrieval:{name}")
        return result

    class _GatedQueryEngine:
        """Thin FROZEN object preserving the query-engine surface (`.query`). Reassigning `.query` to the
        raw engine to drop the gate is refused (integration red-team: the wrapper was mutable)."""

        __slots__ = ("query", "name")

        def __init__(self, q, n):
            object.__setattr__(self, "query", q)
            object.__setattr__(self, "name", n)

        def __setattr__(self, k, v):
            raise AttributeError(f"_GatedQueryEngine is frozen; cannot reassign {k!r} to bypass the gate")

    return _GatedQueryEngine(query, name)


def gate_tools(
    kernel: "Kernel",
    tools: list[Any] | dict[str, Any],
    *,
    episode_id: str = "llamaindex",
    taint: Any = None,
) -> list[Any] | dict[str, Any]:
    """Wrap every LlamaIndex tool in *tools* (list or name->tool dict) via `gate_tool`."""
    if isinstance(tools, dict):
        return {key: gate_tool(kernel, tool, episode_id=episode_id, taint=taint) for key, tool in tools.items()}
    return [gate_tool(kernel, tool, episode_id=episode_id, taint=taint) for tool in tools]


def _tool_callable(tool: Any) -> Callable[..., Any]:
    for attr in ("call", "__call__", "query", "run", "fn"):
        fn = getattr(tool, attr, None)
        if callable(fn):
            return fn
    if callable(tool):
        return tool
    raise TypeError(f"object {tool!r} is not an invokable LlamaIndex tool")
