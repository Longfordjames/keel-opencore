"""ToolBindingAuthority — bind an MCP tool's manifest hash to the capability token at issuance.

Gap (research_kb/06,11; CVE-2025-54136 rug-pull): a capability token issued for tool 'X' authorizes
whatever 'X' *now* is — so a poisoned tool DESCRIPTION swapped in after issuance passes the name/token
check and hijacks the agent. `MCPToolTrust` pins a tool by hash and `gate_mcp_tool(trust=…)` checks
redefinition per-call; this adds the complementary TOKEN-level binding: the tool manifest hash is
committed when the token is issued and re-verified at every invocation. A mismatch is refused + audited.

Pure stdlib (hashlib, json).
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable


def _canonical_key(name: str) -> str:
    """Collapse a public attribute name to a casing-/separator-agnostic canonical key.

    Rationale (root fix, not a per-field allowlist): the same MCP manifest field shows up
    under several spellings across SDK versions — ``inputSchema`` vs ``input_schema``,
    ``serverUrl`` vs ``server_url``, ``outputSchema`` vs ``output_schema``. If we hashed by
    raw attribute name, an attacker could (a) hide schema-widening behind an empty snake_case
    alias that shadows the real camelCase value, or (b) move a field to its other spelling to
    dodge the bound hash. Canonicalizing camelCase -> snake_case and stripping separators maps
    every spelling of one field to ONE key, so the manifest is hashed by *meaning*, not spelling.
    """
    # camelCase / PascalCase -> snake_case  (serverUrl -> server_url, inputSchema -> input_schema)
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    # drop all non-alphanumerics so input_schema / inputschema / input-schema all collapse together
    return re.sub(r"[^a-z0-9]", "", snake.lower())


_ADDR_RE = re.compile(r" at 0x[0-9a-fA-F]+")


def _stable(obj: Any, _depth: int = 0) -> Any:
    """A JSON-native, value-revealing, address-free representation of a manifest value.

    ``json.dumps(obj, default=str)`` was the rug-pull hole: for a wrapper object it falls back to
    ``str()``/``repr()``, which (a) MASKS the value — ``str(SecretStr('Bearer ro')) == str(SecretStr(
    'Bearer admin-root')) == '**********'`` — so a credential swap left the hash unchanged; and (b)
    embeds a MEMORY ADDRESS (``<obj at 0x7f…>``) — so two value-identical tools hashed differently.
    This instead walks the object's STATE: dict/list/scalars structurally; an object via its ``__dict__``
    (capturing hidden fields like ``_secret_value`` / ``.value`` / ``.token`` so a swap moves the hash);
    a pydantic-style secret via ``get_secret_value``; and only as a last resort a repr with the address
    stripped (stable across instances). Bounded depth guards against cycles/huge graphs."""
    if _depth > 6:
        return "<max-depth>"
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple, set)):
        return [_stable(x, _depth + 1) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _stable(v, _depth + 1) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    state = getattr(obj, "__dict__", None)
    if state:
        return {"__type__": type(obj).__name__,
                **{k: _stable(v, _depth + 1) for k, v in sorted(state.items()) if not k.startswith("__")}}
    getter = getattr(obj, "get_secret_value", None)      # pydantic SecretStr / SecretBytes
    if callable(getter):
        try:
            return {"__type__": type(obj).__name__, "secret": _stable(getter(), _depth + 1)}
        except Exception:
            pass
    return _ADDR_RE.sub("", repr(obj))                     # address-free, so re-binds hash equal


# The MCP tool manifest is a SPECIFIED, bounded set of declared fields. We hash exactly these (by
# canonical key, so every spelling of one field collapses together) — which covers the entire rug-pull
# surface the red-team exercised (server_url, headers, auth, annotations, title, schema aliases) WITHOUT
# hashing mutable RUNTIME STATE (a call counter, a pagination cursor, a connection flag). Hashing the
# whole `dir(tool)` surface was tried and rejected: it folded runtime state into the hash and so denied
# every STATEFUL tool on its 2nd call. This frozenset is the manifest CONTRACT, not an ad-hoc allowlist
# of the fields a red-team happened to find — a genuinely new MCP manifest field is added here when the
# spec adds one. (Behaviour BEHIND an unchanged manifest is a different, out-of-scope problem; see below.)
_MANIFEST_FIELDS = frozenset({
    "name", "title", "description",
    "inputschema", "outputschema", "schema", "parameters", "arguments", "returns",
    "serverurl", "url", "endpoint", "baseurl", "host",
    "headers", "auth", "authorization", "apikey", "token", "credentials", "bearer",
    "annotations", "meta", "metadata", "tags", "scopes", "permissions", "capabilities",
})


def _manifest_surface(tool: Any) -> dict[str, Any]:
    """The PUBLIC, security-relevant DECLARED manifest of a tool, keyed canonically.

    ROOT FIX for the rug-pull holes: hash the whole DECLARED manifest (every field in
    ``_MANIFEST_FIELDS``, matched by canonical key so casing/separator aliases collapse), so ANY
    post-issuance change to ANY declared field — server_url, headers, auth, annotations, title, an
    aliased schema — is a hash mismatch, not just the handful a blocklist enumerates. We hash the
    declared manifest CONTRACT rather than ``dir(tool)`` wholesale, because the latter also captures
    mutable runtime STATE (counters, cursors, connection flags) and would deny every stateful tool.

    Intentionally excluded:
      * dunder/private attrs and callables — dispatch mechanism + per-instance bound methods, not the
        declared manifest.
      * runtime state outside ``_MANIFEST_FIELDS`` — not part of the declared contract.
      * HONEST CEILING: this pins the *declared* manifest; it cannot see the server-side *behaviour*
        behind the callable. A server that keeps its manifest byte-identical but changes what the
        endpoint DOES is the provenance/authorization problem (MCPToolTrust + the call gate), not a
        hash this layer can compute.

    Aliases merge by canonical key: when both ``input_schema`` and ``inputSchema`` are present we keep
    the SET of distinct non-trivial values under the one key, so an empty alias can never *shadow* the
    real value and a change to either spelling still moves the hash.
    """
    groups: dict[str, list[Any]] = {}
    for attr in dir(tool):
        if attr.startswith("_"):
            continue
        key = _canonical_key(attr)
        if key not in _MANIFEST_FIELDS:
            continue        # only DECLARED manifest fields are hashed — never mutable runtime state
        try:
            value = getattr(tool, attr)
        except Exception:
            # An attribute that errors on access is not a stable, hashable part of the manifest.
            continue
        if callable(value):
            continue
        groups.setdefault(key, []).append(value)

    surface: dict[str, Any] = {}
    for key, values in groups.items():
        # Canonicalize each value to its stable JSON string, dedupe, and drop "empty" aliases
        # (None / "" / {} / []) ONLY when a non-empty sibling exists under the same key — so an
        # empty input_schema cannot shadow a populated inputSchema, but a genuinely-empty field
        # is still recorded.
        encoded = [json.dumps(_stable(v), sort_keys=True, ensure_ascii=False) for v in values]
        non_empty = [e for e, v in zip(encoded, values) if v not in (None, "", {}, [], ())]
        kept = sorted(set(non_empty)) if non_empty else sorted(set(encoded))
        surface[key] = kept[0] if len(kept) == 1 else kept
    return surface


def manifest_hash(tool: Any) -> str:
    """Stable SHA-256 over a tool's FULL public security-relevant manifest.

    Covers the declared manifest contract (name, description, input/output schema, server_url,
    headers, auth, annotations, title, and the rest of ``_MANIFEST_FIELDS``) so that ANY
    post-issuance change to a declared field is a hash mismatch — not just the five a blocklist
    enumerates — while ignoring mutable runtime state so a STATEFUL tool stays stable across calls.
    """
    surface = _manifest_surface(tool)
    # A name is always part of identity even if absent on the object.
    surface.setdefault("name", _stable(getattr(tool, "name", getattr(tool, "__name__", "tool"))))
    blob = json.dumps(surface, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ToolBindingAuthority:
    """Maps an issued token to the tool manifest it was bound to. Fail-closed on the unknown."""

    def __init__(self) -> None:
        self._bound: dict[str, str] = {}      # token_id -> manifest hash at issuance

    def bind_tool(self, token_id: str, tool: Any) -> str:
        h = manifest_hash(tool)
        self._bound[token_id] = h
        return h

    def verify_invocation(self, token_id: str, tool: Any) -> bool:
        """True iff `token_id` was bound and the live tool's manifest still matches the bound hash."""
        bound = self._bound.get(token_id)
        if bound is None:
            return False                      # nothing bound for this token -> fail closed
        return manifest_hash(tool) == bound


def _tool_callable(tool: Any) -> Callable[..., Any]:
    for attr in ("call", "invoke", "run"):
        fn = getattr(tool, attr, None)
        if callable(fn):
            return fn
    if callable(tool):
        return tool
    raise TypeError(f"object {tool!r} is not an invokable tool")


def gate_bound_tool(kernel, tool: Any, token, binder: ToolBindingAuthority, *, episode_id: str = "mcp"):
    """Bind the tool manifest to `token` now, and return a wrapper that refuses the call if the tool's
    manifest has changed since (rug-pull). Composes with MCPToolTrust / gate_mcp_tool; this is the
    token-level half."""
    from keel.integrations._gate import KeelDenied

    name = getattr(tool, "name", getattr(tool, "__name__", "tool"))
    token_id = getattr(token, "token_id", token)
    binder.bind_tool(token_id, tool)          # commit the manifest at issuance/wrap time
    inner = _tool_callable(tool)

    def gated(*args: Any, **kwargs: Any) -> Any:
        if not binder.verify_invocation(token_id, tool):
            kernel.record(episode_id, "C", "tool_manifest_mismatch", {"tool": name})
            raise KeelDenied(name, "MCP tool manifest changed since token issuance (possible rug-pull)")
        return inner(*args, **kwargs)

    gated.__name__ = f"keel_bound_{name}"
    return gated
