"""Shared kernel-gating core used by every framework adapter.

Framework-agnostic: operates only on the kernel's stable surface (check / authorize / consume / record /
kill state) plus plain strings, so each adapter stays a thin lazy-importing shim and the gate logic is
tested once.

RESOURCE-LEVEL gating (integration red-team CRITICAL): a tool allowlisted by NAME must not be drivable to
an arbitrary resource via its call ARGUMENTS. `authorize_call` therefore gates the ACTUAL resource the
call touches (extracted from the args by the adapter) through the full policy chain — not just the tool
name — and binds the token to (action, args_digest) so a scope token cannot authorize an unrelated
invocation. Adapters supply `resource`/`args_digest` via :func:`call_target`.
"""

from __future__ import annotations

import collections
import collections.abc
import hashlib
import json
import math
import os
import pathlib
import types
import unicodedata
from typing import TYPE_CHECKING, Any

from keel.kernel.types import ExecutionContext, GateOutcome, GateRequest, ScopeKind
from keel.kernel.kernel import authorize_reporting_reason, consume_reporting_reason

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel


def _model_facing_text(tool: Any) -> str:
    """Concatenate a NON-MCP tool's model-facing text so a discovery-time injection hidden in it is
    scannable, regardless of framework. MCP has its own richer walk (`mcp_adapter._tool_text`); this is
    the SHARED surface every other adapter (generic / langgraph / llamaindex) exposes to the model:
    name, description, and a shallow walk of `metadata` / `meta` / `_meta` (LlamaIndex carries the
    description on `.metadata`; other frameworks stash model-facing hints on `meta`/`_meta`). Walking the
    metadata mapping's KEYS as well as values mirrors the MCP scan (a property NAME is model-facing too).
    """
    parts = [
        str(getattr(tool, "name", "") or ""),
        str(getattr(tool, "description", "") or ""),
    ]

    def _walk(o: Any, depth: int = 0) -> None:
        if depth > 4:
            return
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(k, str):
                    parts.append(k)
                _walk(v, depth + 1)
        elif isinstance(o, (list, tuple)):
            for v in o:
                _walk(v, depth + 1)
        elif isinstance(o, (str, int, float, bool)):
            parts.append(str(o))
        else:
            # a metadata OBJECT (e.g. LlamaIndex ToolMetadata) — pull its declared description/name.
            for attr in ("name", "description"):
                val = getattr(o, attr, None)
                if isinstance(val, str):
                    parts.append(val)

    for attr in ("metadata", "meta", "_meta"):
        _walk(getattr(tool, attr, None))
    return "\n".join(p for p in parts if p)


def scan_tool_for_injection(kernel: "Kernel", tool: Any, taint: Any, episode_id: str,
                            *, name: str | None = None) -> None:
    """Shared discovery-time injection scan for NON-MCP adapters. When a TaintTracker is wired, scan the
    tool's model-facing text (:func:`_model_facing_text`) once at WRAP time; a hit taints the episode and
    is audited, so a poisoned tool description/metadata taints the run EVEN IF the tool is never called —
    closing the gap where only the MCP adapter scanned for discovery-time injection (the other adapters
    exposed `.description`/`.metadata` to the model with no scan). No-op when `taint` is None."""
    if taint is None:
        return
    from keel.control.ifc import scan_for_injection

    hits = scan_for_injection(_model_facing_text(tool))
    if hits:
        tool_name = name or getattr(tool, "name", None) or getattr(tool, "__name__", "?")
        taint.taint(episode_id, f"tool-desc-injection:{tool_name}")
        kernel.record(episode_id, ACTOR_INTEGRATION, "tool_desc_injection",
                      {"tool": tool_name, "patterns": hits[:5]})


# Actor code for actions originating from an external framework integration.
ACTOR_INTEGRATION = "I"


def _policy_resource_guard(kernel: "Kernel") -> tuple[bool, bool]:
    """Inspect the kernel's policy for a resource ConstraintGate. Returns (has_constraint, has_allowlist).

    Duck-typed: a gate exposing a ``denylist`` attribute is a resource constraint; a non-None ``allowlist``
    means deny-by-default. Used to decide whether an INDETERMINATE or empty resource extraction must fail
    closed (we cannot prove an un-determined call stays in scope under a resource-restricting policy)."""
    gates = getattr(getattr(kernel, "policy", None), "gates", []) or []
    has_constraint = any(hasattr(g, "denylist") for g in gates)
    has_allowlist = any(getattr(g, "allowlist", None) is not None for g in gates)
    return has_constraint, has_allowlist


class KeelDenied(RuntimeError):
    """Raised when the kernel refuses a gated framework call.

    The ``reason`` a caller receives is a DELIBERATELY constant, per-adapter string. It
    carries NO information about WHICH kernel condition refused the call.

    WHY: this exception is model-facing. Verbatim from
    ``keel/keel/integrations/openai_agents_adapter.py`` (``gate_function_tool``): "A denied
    call raises KeelDenied (the SDK surfaces this as a tool failure / refusal to the
    model)." The kernel's true cause text embeds the denied RESOURCE PATH
    (``keel/keel/kernel/policy.py`` builds ``resource '<path>' is denylisted``), so
    propagating it would hand a possibly prompt-injected model a probe oracle — it could
    distinguish a policy wall from a throughput wall and read back the exact denylist
    target it hit.

    WHERE the true cause lives instead: the ``call_blocked`` audit record (operator-only).
    Measured: three distinct refusal causes through ``generic_adapter.gate`` produce a
    BYTE-IDENTICAL caller-visible ``str(e)`` (1 distinct of 3) while audit reasons stay
    distinct (``resource 'secrets/api_key' is denylisted`` / ``kill_active`` /
    ``rate_limit``).

    THE SPEND-PATH GAP THIS PARAGRAPH USED TO RECORD IS NOW CLOSED. It read: the "operator
    gets the true cause from the audit" justification holds for MINT refusals and NOT for the
    SPEND path this module reaches, because the generic ``tokens.consume`` failure recorded
    ``{token_id, scope, amount, ok}`` with no ``reason`` key. Measured then (probe d226): NINE
    distinct causes shared one reason-less record, SIX of them BYTE-IDENTICAL at default
    arguments — an args_digest mismatch (a replayed/tampered action), an action mismatch, a
    cross-episode replay, a cross-principal replay, an unknown token id and a benign exhausted
    quota were one and the same line to an operator. (All SIX are named; an earlier draft of this
    sentence said "six" and listed five.) ``TokenAuthority`` now returns a closed-vocabulary code and
    ``authorize_call`` records it here. Re-measured with the same probe: its 14 rows (covering 12
    distinct causes -- TWO extra rows re-drive ``agent_mismatch`` as echo-controls, so THREE rows
    carry that one cause) went from 7 distinct records to 14. Counted precisely, because "14 causes" would overclaim it: the reason
    code supplies 12 distinct labels, and the three ``agent_mismatch`` rows stay distinct only via
    the caller-echoed ``amount``/``scope`` fields — correctly, as they ARE one cause.
    ``consume_refused`` survives as the fallback when the kernel supplies no reason (a proxy or
    non-standard kernel). It is a NAME FOR THE STEP, not a cause, and it IS invented in that
    narrow sense -- an earlier draft of this sentence claimed the call site "never invents a
    cause", which the ``spend_reason or "consume_refused"`` expression makes false; corrected
    rather than annotated.

    THE LIMIT THAT SURVIVES, stated because "fixed" would overclaim it: the code is the FIRST
    failing check in a documented severity order, NOT the root cause — a token can fail several
    checks and only the first is named. (An earlier draft of the old paragraph said
    ``token_quota_denied`` has no reason key at all — that was measured on one path and
    generalized to the record type. False; corrected here rather than annotated.)

    This constancy is pinned by ``keel/tests/test_denial_boundary_model_facing.py`` and is
    NOT to be "fixed" without redoing the three-family adversarial design review that
    killed cause-propagation. TWO honest limits on that pin: runtime coverage is
    ``generic_adapter`` / ``keel_guardrail`` / ``keel_node`` only — the other six adapters
    are pinned STRUCTURALLY (their raise sites' shape), not by being driven; and the
    boundary is not airtight regardless, since a caller can still infer refusal-vs-success
    from the exception being raised at all.
    """

    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self.reason = reason
        super().__init__(f"keel denied '{name}': {reason}")


def _looks_like_path(s: str) -> bool:
    # a path / URL / dotted-host / scheme target. NFKC-fold FIRST, matching _resource_matches in
    # policy.py, so a fullwidth/compatibility form is collected here too (else it dodges collection
    # but matches after tool-side normalization — Composer audit (c)).
    s = unicodedata.normalize("NFKC", s)
    return ("/" in s) or ("://" in s) or s.startswith("~") or ("\\" in s) or ("." in s and " " not in s)


def _bare_token(s: str) -> str | None:
    """Space-free token (filename, table name, secret needle) after NFKC + strip, or None.

    These are invisible to :func:`_looks_like_path` (no ``/`` ``.`` ``://`` ``~`` ``\\``) but are
    exactly the resources ``owasp_llm_pack`` denylists as ``*id_rsa*`` / ``*password*`` / … — a
    recursive agent that learns to pass the bare name instead of a nested path must still be gated.
    """
    s = unicodedata.normalize("NFKC", s).strip()
    if not s or any(c.isspace() for c in s):
        return None
    return s


def _looks_like_resource(s: str) -> bool:
    # collected as a resource: a path/URL/host OR a space-free bare token. authorize_call decides
    # WHICH of those to gate (path-shaped always; bare tokens under denylist-only / sole-name
    # allowlist) so a content arg like ``hello`` next to ``workspace/a.txt`` is not allowlist-denied.
    return _looks_like_path(s) or _bare_token(s) is not None


def _filename_like_sensitive_needles() -> set[str]:
    """SENSITIVE_RESOURCES entries that look like names/paths, not English words (password/secret)."""
    from keel.policy_packs import SENSITIVE_RESOURCES
    return {n.lower() for n in SENSITIVE_RESOURCES if any(c in n for c in "./_-")}


def _looks_like_query_resource(s: str) -> bool:
    """A retrieval-query token worth gating: path-shaped, or an exact filename-like secret needle.

    NL queries must not dump every English word into ``resources`` (that both over-denies
    ``owasp_llm_pack`` on "reset my password?" and over-taints IFC ``confidential_read``).
    """
    if _looks_like_path(s):
        return True
    tok = _bare_token(s)
    return tok is not None and tok.lower() in _filename_like_sensitive_needles()


def _denylist_blocks(kernel: "Kernel", target: str) -> tuple[str, str] | None:
    """If any ConstraintGate denylist/traversal hits *target*, return (reason, gate_name).

    Used for extra bare tokens sitting next to an already-gated path under a MIXED
    allowlist+denylist: full ``kernel.check`` would also apply the allowlist and false-deny
    ``hello``, but skipping the extra token entirely would launder ``id_rsa``.
    """
    from keel.kernel.policy import _is_traversal, _resource_matches as _pattern_matches

    gates = getattr(getattr(kernel, "policy", None), "gates", []) or []
    for g in gates:
        denylist = getattr(g, "denylist", None)
        if denylist is None:
            continue
        gate_name = getattr(g, "name", None) or type(g).__name__
        if _is_traversal(target):
            return (f"resource '{target}' escapes scope (path traversal)", gate_name)
        if any(_pattern_matches(target, p, fold=True) for p in denylist):
            return (f"resource '{target}' is denylisted", gate_name)
    return None


_MAX_DEPTH = 6
_MAX_RESOURCES = 256


def _collect_resources(obj: Any, out: list[str], depth: int = 0, trunc: list[bool] | None = None) -> list[bool]:
    """Recursively collect resource-looking strings from a call argument (str/bytes/list/dict/tuple/...).

    Walks dict KEYS as well as values (a tool may use the key as the path — Composer audit (a)). If the
    depth/count cap is hit, sets ``trunc[0]=True`` so the caller can fail CLOSED rather than silently gate
    an incomplete set (a denylisted target hidden below the cap would otherwise slip past).

    R12 (denylist-only fail-open): ``pathlib.Path``/``frozenset``/``collections.deque``/``memoryview`` have
    NO ``__dict__`` (Path uses ``__slots__``; the other three are C-implemented) so the generic object
    fallback below never saw them either — a resource carried in one of these types was invisible, same
    fail-open class as R4's SimpleNamespace gap. ``memoryview`` is normalised to ``bytes`` FIRST so it falls
    straight into the existing bytes-decode branch (no duplicate decode logic); ``pathlib.PurePath`` (covers
    ``Path``/``PosixPath``/``WindowsPath`` and any subclass) is normalised to ``str`` so it falls into the
    existing string branch; ``frozenset``/``deque`` are added to the existing set/list/tuple container
    branch since they're iterated the same way. ``types.MappingProxyType`` is the same fail-open class
    (C-implemented, no ``__dict__``, not a ``dict`` subclass) and is folded into the dict ``.items()``
    branch. Dict view objects (``collections.abc.KeysView``/``ValuesView``/``ItemsView``) and
    ``os.DirEntry`` (from ``os.scandir``; normalised via ``os.fsdecode(.path)`` BEFORE the bytes
    decode check below, since ``os.scandir(bytes_path)`` yields a bytes ``.path``) belong to the
    same CLASS. Generic user-defined ``__slots__`` classes are the residual of that same CLASS: Path was
    already special-cased above, and this walk now introspects ``__slots__`` on ``type(obj).__mro__`` so
    ANY custom slots type is covered without per-type special cases."""
    if trunc is None:
        trunc = [False]
    if depth > _MAX_DEPTH or len(out) >= _MAX_RESOURCES:
        trunc[0] = True
        return trunc
    if isinstance(obj, os.DirEntry):
        # normalise FIRST: os.scandir(bytes_path) yields DirEntry.path as bytes, and the
        # bytes/bytearray decode branch below only runs once per call — a bytes .path assigned
        # AFTER that branch had already run would fall through every remaining check and be
        # silently dropped (same fail-open class this function exists to close).
        obj = os.fsdecode(obj.path)
    if isinstance(obj, memoryview):
        obj = bytes(obj)
    if isinstance(obj, (bytes, bytearray)):
        try:
            obj = bytes(obj).decode("utf-8", "replace")
        except Exception:
            return trunc
    if isinstance(obj, pathlib.PurePath):
        obj = str(obj)
    if isinstance(obj, str):
        if _looks_like_path(obj):
            out.append(obj)
        else:
            tok = _bare_token(obj)
            if tok is not None:
                out.append(tok)
    elif isinstance(obj, (dict, types.MappingProxyType)):
        for k, v in obj.items():
            _collect_resources(k, out, depth + 1, trunc)
            _collect_resources(v, out, depth + 1, trunc)
    elif isinstance(obj, (list, tuple, set, frozenset, collections.deque,
                          collections.abc.KeysView, collections.abc.ValuesView,
                          collections.abc.ItemsView)):
        for v in obj:
            _collect_resources(v, out, depth + 1, trunc)
    else:
        # R4 (denylist-only fail-open): a resource hidden in an OBJECT attribute (e.g. a SimpleNamespace
        # or a request object: g(SimpleNamespace(path="secrets/master.key"))) was invisible — the walk
        # only descended str/dict/list, so resources=[] + indeterminate=False, and under a DENYLIST-ONLY
        # policy the fail-closed rule (which needs an allowlist) never fired and the call ran. We walk the
        # object's own attribute VALUES (its __dict__) so the hidden path is collected and gated. This does
        # NOT touch the benign no-arg case (no args -> nothing to walk -> still empty), so genuine
        # resource-free tools are unaffected; it only ADDS extraction, it adds no new fail-closed trigger.
        state = getattr(obj, "__dict__", None)
        if isinstance(state, dict) and state:
            for v in state.values():
                _collect_resources(v, out, depth + 1, trunc)
        # Generic __slots__ residual (same denylist-only fail-open CLASS): a custom slots-only class has
        # no __dict__, so the block above saw nothing. Walk every slot name declared on type(obj).__mro__,
        # treating a bare str __slots__ as ONE name (not char-iterated), skipping the special
        # __dict__/__weakref__ slots, deduping across the MRO, and swallowing AttributeError for
        # never-assigned slots so extraction cannot crash the caller.
        seen_slots: set[str] = set()
        for cls in type(obj).__mro__:
            slots = getattr(cls, "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for slot_name in slots:
                if slot_name in ("__dict__", "__weakref__") or slot_name in seen_slots:
                    continue
                seen_slots.add(slot_name)
                try:
                    val = getattr(obj, slot_name)
                except AttributeError:
                    continue
                _collect_resources(val, out, depth + 1, trunc)
    return trunc


def call_target(name: str, args: tuple, kwargs: dict, *, resource_of=None) -> tuple[list[str], str, bool]:
    """Return (resources, args_digest, indeterminate) for a tool invocation.

    ``resources`` is EVERY resource the call may touch — each gated against the policy, so a denylisted /
    not-allowlisted target in ANY argument (positional, keyword, dict-key, nested, or bytes) is caught, not
    just the first (the heuristic-bypass class the re-red-team found). A caller-supplied
    ``resource_of(args, kwargs) -> str | list[str]`` is exact. ``args_digest`` binds the token to this call.

    ``indeterminate`` is True when extraction could NOT reliably determine the resources: ``resource_of``
    raised or yielded nothing, or recursion hit its depth/count cap — or ``args_digest`` itself could not be
    computed (e.g. a circular reference, or a dict key that isn't str/int/float/bool/None, defeats
    ``json.dumps``). The caller fails CLOSED on this under a resource policy (Composer audit (a)(6)/(b): a
    swallowed ``resource_of`` exception used to blank the resource set and skip the policy entirely)."""
    resources: list[str] = []
    indeterminate = False
    if resource_of is not None:
        try:
            r = resource_of(args, kwargs)
        except Exception:
            r = None
            indeterminate = True
        if r is not None:
            resources = [r] if isinstance(r, str) else [x for x in r if isinstance(x, str)]
        if not resources:
            indeterminate = True            # declared resource-bearing but produced no resource
    else:
        trunc = [False]
        # Walk kwargs KEYS as well as values: a tool may carry the real resource in the kwarg NAME, e.g.
        # g(**{"/etc/shadow": "decoy"}) — the value is a harmless decoy while the key is the target. Missing
        # the keys let a denylisted resource hide in the parameter name and pass the allowlist (audit H1).
        for a in list(args) + list(kwargs.keys()) + list(kwargs.values()):
            _collect_resources(a, resources, 0, trunc)
        if trunc[0]:
            indeterminate = True
    try:
        blob = json.dumps({"name": name, "args": args, "kwargs": kwargs}, sort_keys=True, default=str)
        digest = hashlib.sha256(blob.encode("utf-8", "surrogatepass")).hexdigest()
    except (ValueError, TypeError):
        # json.dumps failed (circular reference, or a dict key that isn't str/int/float/bool/None) — this is
        # exactly the same "extraction could not reliably determine what this call touches" situation the
        # resource_of exception path above already handles: fail CLOSED via indeterminate=True (authorize_call
        # then denies under ANY resource ConstraintGate with a proper call_blocked audit event + KeelDenied,
        # instead of this raw exception bypassing the documented contract and the audit trail entirely). The
        # digest itself falls back to repr() — Python's repr() has built-in cycle guards (prints "{...}" for
        # the recursive occurrence) so it cannot raise the same way json.dumps does — purely so callers with NO
        # resource policy at all (resource_free=True tools) still get a valid, deterministic token-binding
        # digest instead of a crash.
        indeterminate = True
        digest = hashlib.sha256(repr((name, args, kwargs)).encode("utf-8", "surrogatepass")).hexdigest()
    return resources, digest, indeterminate


def authorize_call(
    kernel: "Kernel",
    name: str,
    *,
    episode_id: str = "integration",
    agent_id: str = "integration",
    scope: str | None = None,
    resources: list[str] | None = None,
    indeterminate: bool = False,
    resource_free: bool = False,
    args_digest: str = "",
    risk: float = 0.0,
    tracker=None,
):
    """Run one framework step through the kernel. Gates EVERY resource the call touches through the full
    policy (allow/denylist + traversal) and binds a quota/kill token to (action, args_digest). Returns the
    token, or None when refused.

    MODEL: the policy allowlist/denylist gates RESOURCES — the targets a tool acts on (a path/URL/host in
    its arguments) — so configure it with RESOURCE patterns (e.g. allow ``workspace/**``, deny
    ``secrets/**``). WHICH tools an agent may use is a separate capability: only the tools you wrap are
    callable, and each call spends a kill/quota token. The tool NAME is therefore NOT subjected to the
    resource allowlist (``gate_policy=False`` below) — doing so would deny every call whose name is not
    itself an allowlisted resource (the re-red-team regression).

    FAIL-CLOSED on indeterminate extraction: ``indeterminate=True`` (``resource_of`` failed/empty, or
    collection truncated) under any resource ConstraintGate, and an empty resource set under an ALLOWLIST,
    are refused — we cannot prove such a call stays in scope, and silently skipping the gate was the
    Composer-audit fail-open. A genuinely resource-free tool (no target to gate) passes ``resource_free=True``."""
    sc = scope if scope is not None else name
    # non-finite risk fails closed (NaN/inf slip past every '>' threshold otherwise)
    if not math.isfinite(risk):
        kernel.record(episode_id, ACTOR_INTEGRATION, "call_blocked", {"name": name, "reason": "non-finite risk"})
        return None
    res = resources or []
    has_constraint, has_allowlist = _policy_resource_guard(kernel)
    path_res = [t for t in res if _looks_like_path(t)]
    bare_res = [t for t in res if not _looks_like_path(t)]
    # FAIL-CLOSED: an un-determinable resource cannot be proven in-scope. If extraction was indeterminate
    # under ANY resource constraint, or yielded nothing under an allowlist (deny-by-default), refuse —
    # unless the caller explicitly declared the tool touches no resource.
    if not resource_free:
        if (indeterminate and has_constraint) or (not res and has_allowlist):
            kernel.record(episode_id, ACTOR_INTEGRATION, "call_blocked",
                          {"name": name, "scope": sc,
                           "reason": "indeterminate resource under a resource policy" if indeterminate
                                     else "no resource determined for an allowlist-restricted call"})
            return None
    # Gate EVERY path-shaped resource through the full policy. Bare tokens (id_rsa, password, a DB
    # table name) are invisible to the path/URL heuristic; they are gated under a denylist-only
    # ConstraintGate (owasp_llm_pack LLM02) and, when they are the ONLY resources, under an allowlist
    # (resource_of table names). They are NOT gated as extra content args next to a path under an
    # allowlist — ``g("workspace/a.txt", "hello")`` must still run. resource_free tools (NL queries)
    # skip the allowlist-empty rule and skip bare-vs-allowlist gating so "what is the revenue?" runs,
    # while a denylist-only pack still refuses "please read id_rsa".
    to_gate = list(path_res)
    if has_constraint and not has_allowlist:
        to_gate.extend(bare_res)
    elif has_allowlist and not path_res and not resource_free:
        to_gate.extend(bare_res)
    # Gate EVERY selected resource: a denylisted, not-allowlisted, or traversing target in ANY
    # argument (positional, keyword, nested in a list/dict, or passed as bytes) is refused —
    # not just the first resource-looking one (the heuristic-bypass class the re-red-team found).
    for target in to_gate:
        decision = kernel.check(GateRequest(
            episode_id=episode_id, agent_id=agent_id, resource=target, action=name, risk=risk,
            has_token=True, requires_token=True, scope=sc))
        if decision.outcome is not GateOutcome.ALLOW:
            kernel.record(episode_id, ACTOR_INTEGRATION, "call_blocked",
                          {"name": name, "resource": target, "reason": decision.reason, "gate": decision.gate})
            return None
    # Mixed allowlist+denylist with a path AND extra bare tokens: full check on the extras would
    # allowlist-deny content like ``hello``; skipping them would launder ``id_rsa``. Denylist-only.
    if has_allowlist and path_res and not resource_free:
        for target in bare_res:
            blocked = _denylist_blocks(kernel, target)
            if blocked is not None:
                reason, gate_name = blocked
                kernel.record(episode_id, ACTOR_INTEGRATION, "call_blocked",
                              {"name": name, "resource": target, "reason": reason, "gate": gate_name})
                return None
    # Mint + spend a kill/quota token bound to (action, args_digest). gate_policy=False: the resources were
    # just gated above; the tool NAME (scope) is a capability, not a resource, so it must not be re-checked
    # against the resource allowlist.
    ctx = ExecutionContext(episode_id=episode_id, agent_id=agent_id, scope=sc, risk_snapshot=risk,
                           action=name, args_digest=args_digest)
    # Carry the kernel's OWN refusal cause into the audit record, as the three EARLIER call_blocked
    # sites already do. Counted from the AST, this function emits FIVE call_blocked records and TWO
    # of them were silent: this mint refusal and the spend refusal below, both recording a bare
    # {name, scope}. (An earlier draft of this comment said "this site alone" — a verify leg caught
    # that; the two silent sites were also byte-identical to each other, so the audit could not even
    # distinguish WHICH step blocked the call.) The kernel had just audited the cause in token_denied.
    # getattr fallback: this module deliberately duck-types the kernel (see _policy_resource_guard's
    # getattr chain), so a caller passing a minimal kernel keeps working and simply gets no cause.
    token, denial_reason = authorize_reporting_reason(kernel, ctx, quota=1, gate_policy=False)
    if token is None:
        kernel.record(episode_id, ACTOR_INTEGRATION, "call_blocked",
                      {"name": name, "scope": sc, "reason": denial_reason})
        # Deliberate discard: the true cause is audited above; adapters raise KeelDenied
        # with a per-adapter constant (see KeelDenied docstring). None carries no
        # refusal detail across the model-facing boundary.
        return None
    # expected_kind=CAPABILITY: this token was minted gate_policy=False (scope is the tool NAME), so it must
    # be spent at a CAPABILITY site — it can never be replayed where a RESOURCE-scoped token is expected.
    spent, spend_reason = consume_reporting_reason(kernel, token, sc, 1, action=name,
                                                   args_digest=args_digest, episode_id=episode_id,
                                                   agent_id=agent_id,
                                                   expected_kind=ScopeKind.CAPABILITY)
    if not spent:
        # The true cause now comes from ``consume_reporting_reason``; ``consume_refused`` remains as
        # the fallback whenever the kernel supplies no reason. That is NOT only "a non-standard
        # kernel" (an earlier draft said so and it is wrong): a perfectly standard Kernel whose
        # `consume` has been overridden — including on the INSTANCE — also takes the public path by
        # design, and then no reason exists to record. This payload is the OPERATOR-only audit
        # record — the model-facing ``KeelDenied`` reason stays a constant.
        kernel.record(episode_id, ACTOR_INTEGRATION, "call_blocked",
                      {"name": name, "scope": sc, "reason": spend_reason or "consume_refused"})
        return None
    kernel.record(episode_id, ACTOR_INTEGRATION, "call_allowed",
                  {"name": name, "scope": sc, "resources": (resources or [])[:8]})
    if tracker is not None:
        from keel.policy_packs import SENSITIVE_RESOURCES, _resource_matches
        taint_from = [t for t in res if _looks_like_query_resource(t)] if resource_free else res
        for target in taint_from:
            if _resource_matches(target, SENSITIVE_RESOURCES):
                tracker.taint(episode_id, f"confidential_read:{target}")
    return token
