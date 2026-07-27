"""Pins the read-once field snapshot + exact-type gate in TokenAuthority._invalid_reason.

Measurements that motivated the fix: ``research_kb/probes/d228_diverging_read_toctou.py`` (diverging
attribute reads flip DENY->GRANT) and ``research_kb/probes/d229_value_lie_and_type_guard.py`` (a
plain field write of a lying ``str``/``int`` subclass defeats the same predicates with no divergence
at all). Snapshot closes divergence; exact-type closes hostile values.

HOW MUCH OF THIS FILE ACTUALLY DISCRIMINATES, measured rather than asserted: run against the
pre-fix revision this module is **25 failed / 17 passed**, not all-fail. The 17 that already pass
pre-fix are T2's ``attacker_first`` cells (pre-fix those die on ``signature_invalid`` because the
attacker's value reached ``_sign`` first — an accident of check ORDER, not evidence of the TOCTOU
fix), all of T5 (an outcome-PRESERVATION pin, not a closure pin) and all of T6 (collateral damage
only). They are kept as regression pins and labelled as such; a blanket "every test here fails at
pre-fix" would have been false. Every test is deterministic and needs no network, sleep, or
filesystem.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect

import pytest

from keel.kernel.tokens import TokenAuthority, args_digest
from keel.kernel.types import ExecutionContext, ExecutionToken, ScopeKind

_FIELDS = (
    "token_id",
    "episode_id",
    "agent_id",
    "scope",
    "action",
    "args_digest",
    "scope_kind",
    "signature",
    "quota",
    "ttl_sec",
    "issued_at",
)


def _auth() -> TokenAuthority:
    return TokenAuthority(secret=b"snapshot-test", quota=5, ttl_sec=3600)


def _issue(auth: TokenAuthority, **kw) -> ExecutionToken:
    ctx = ExecutionContext(
        episode_id=kw.get("episode_id", "ep-1"),
        agent_id=kw.get("agent_id", "agent-A"),
        scope=kw.get("scope", "src/**"),
        action=kw.get("action", "write"),
        args_digest=kw.get("args_digest", args_digest({"p": 1})),
    )
    tok = auth.issue(ctx, scope_kind=kw.get("scope_kind", ScopeKind.RESOURCE))
    assert tok is not None
    return tok


HONEST_REQ = dict(
    scope="src/**",
    action="write",
    args_digest=args_digest({"p": 1}),
    episode_id="ep-1",
    agent_id="agent-A",
)


class CountingToken(ExecutionToken):
    """Counts reads per attribute. Values NEVER diverge and are honest exact primitives."""

    def __getattribute__(self, name: str):
        if name in _FIELDS:
            counts = object.__getattribute__(self, "_counts")
            counts[name] = counts.get(name, 0) + 1
        return object.__getattribute__(self, name)


class DivergingToken(ExecutionToken):
    """``field`` returns ``first`` on read #1 and ``second`` on every later read."""

    def __getattribute__(self, name: str):
        target = object.__getattribute__(self, "_field")
        if name == target:
            st = object.__getattribute__(self, "_state")
            st["n"] += 1
            if st["n"] == 1:
                return object.__getattribute__(self, "_first")
            return object.__getattribute__(self, "_second")
        return object.__getattribute__(self, name)


def _as_counting(tok: ExecutionToken) -> CountingToken:
    c = CountingToken(**{f.name: getattr(tok, f.name) for f in dataclasses.fields(tok)})
    object.__setattr__(c, "_counts", {})
    return c


def _install_diverging(auth: TokenAuthority, tok: ExecutionToken, field: str, first, second) -> DivergingToken:
    d = DivergingToken(**{f.name: getattr(tok, f.name) for f in dataclasses.fields(tok)})
    object.__setattr__(d, "_field", field)
    object.__setattr__(d, "_first", first)
    object.__setattr__(d, "_second", second)
    object.__setattr__(d, "_state", {"n": 0})
    auth._tokens[tok.token_id] = d
    return d


def test_t1_each_committed_field_is_read_exactly_once():
    """Pins the read census: every committed field is read EXACTLY once on a valid path.

    Calls the private ``_invalid_reason`` on a CountingToken whose values never diverge, so the
    verdict is None and no predicate short-circuits — the census covers the WHOLE function.
    FAILS at the pre-fix revision (fields were read 2–3 times).

    WHAT THIS DOES **NOT** PIN, corrected after a verify leg caught the overclaim: an earlier
    version of this docstring said asserting the full 11-name SET means "a dropped predicate fails
    this". It does not. The materialisation block reads all 11 fields regardless of which
    predicates survive downstream, so deleting a predicate leaves this census untouched. A dropped
    predicate is caught by ``test_t5_honest_allow_deny_table_unchanged`` (which asserts the exact
    reason string each mismatch must produce), not here. This test pins the read COUNT only.
    """
    auth = _auth()
    tok = _issue(auth)
    counting = _as_counting(tok)
    auth._tokens[tok.token_id] = counting
    reason = auth._invalid_reason(
        counting,
        HONEST_REQ["scope"],
        HONEST_REQ["action"],
        HONEST_REQ["args_digest"],
        HONEST_REQ["episode_id"],
        HONEST_REQ["agent_id"],
    )
    assert reason is None
    counts = object.__getattribute__(counting, "_counts")
    assert set(counts) == set(_FIELDS)
    for name in _FIELDS:
        assert counts[name] == 1, f"{name} read {counts[name]} times, want 1"


_DIVERGE_CELLS = [
    ("action", "write", "delete"),
    ("args_digest", args_digest({"p": 1}), args_digest({"p": 999})),
    ("scope", "src/**", "etc/**"),
    ("episode_id", "ep-1", "ep-EVIL"),
    ("agent_id", "agent-A", "agent-EVIL"),
    ("scope_kind", ScopeKind.CAPABILITY, ScopeKind.RESOURCE),
]


@pytest.mark.parametrize("field,minted,requested", _DIVERGE_CELLS)
@pytest.mark.parametrize("order", ["signed_first", "attacker_first"])
@pytest.mark.parametrize("entry", ["validate", "consume"])
def test_t2_diverging_read_cells_all_deny(field, minted, requested, order, entry):
    """Pins that diverging reads on binding fields cannot flip DENY->GRANT.

    Closure is the read-once materialisation: the surviving reason is whichever honest predicate
    the single materialised value fails — do not assert a specific code, only that it is not None
    and the public verdict is False (consume leaves remaining unchanged).

    DISCRIMINATION, stated per-cell rather than as a blanket claim: only the ``signed_first`` cells
    FAIL at the pre-fix revision. The ``attacker_first`` cells already pass there, because the
    attacker's value reaches ``_sign`` first and the token dies on ``signature_invalid`` before any
    binding check — an accident of check order, not the property under test. Those cells are kept
    as regression pins (they must not become GRANTs), not claimed as evidence of this fix.
    """
    auth = _auth()
    mint_kw: dict = {
        "action": "write",
        "args_digest": args_digest({"p": 1}),
        "scope": "src/**",
        "episode_id": "ep-1",
        "agent_id": "agent-A",
    }
    if field == "scope_kind":
        mint_kw["scope_kind"] = minted
    else:
        mint_kw[field] = minted
    tok = _issue(auth, **mint_kw)
    req = dict(HONEST_REQ)
    if field != "scope_kind":
        req[field] = requested
    first, second = (minted, requested) if order == "signed_first" else (requested, minted)
    _install_diverging(auth, tok, field, first, second)
    tid = tok.token_id
    before = auth._remaining[tid]
    if entry == "validate":
        got = auth.validate(
            tid, req["scope"], action=req["action"], args_digest=req["args_digest"],
            episode_id=req["episode_id"], agent_id=req["agent_id"],
        )
    else:
        got = auth.consume(
            tid, req["scope"], 1, action=req["action"], args_digest=req["args_digest"],
            episode_id=req["episode_id"], agent_id=req["agent_id"],
        )
    # RESET the divergence counter before re-deriving the reason. Without this the second call
    # continues from an already-advanced read index, so `reason` would describe a DIFFERENT
    # materialisation than the `got` verdict under test — a verify leg caught exactly that
    # miscoupling here.
    object.__setattr__(auth._tokens[tid], "_state", {"n": 0})
    reason = auth._invalid_reason(
        auth._tokens[tid], req["scope"], req["action"], req["args_digest"],
        req["episode_id"], req["agent_id"],
    )
    assert got is False
    assert reason is not None
    if entry == "consume":
        assert auth._remaining[tid] == before


@pytest.mark.parametrize("order", ["signed_first", "attacker_first"])
@pytest.mark.parametrize("entry", ["validate", "consume"])
def test_t3_quota_divergence_both_orders(order, entry):
    """Pins the quota divergence cell (flipped only in attacker_first at pre-fix).

    Same DivergingToken shape as T2, both orders and both entry points. After the fix a single
    materialised read means attacker_first DENIES (closes the flip) while signed_first ALLOWS
    (honest quota). Pre-fix: attacker_first GRANTed and signed_first DENIEd — both opposite.
    """
    auth = _auth()
    tok = _issue(auth)
    tid = tok.token_id
    honest_q, evil_q = 5, 999
    first, second = (honest_q, evil_q) if order == "signed_first" else (evil_q, honest_q)
    _install_diverging(auth, tok, "quota", first, second)
    before = auth._remaining[tid]
    if entry == "validate":
        got = auth.validate(tid, **HONEST_REQ)
    else:
        got = auth.consume(
            tid, HONEST_REQ["scope"], 1, action=HONEST_REQ["action"],
            args_digest=HONEST_REQ["args_digest"], episode_id=HONEST_REQ["episode_id"],
            agent_id=HONEST_REQ["agent_id"],
        )
    if order == "attacker_first":
        assert got is False
        if entry == "consume":
            assert auth._remaining[tid] == before
    else:
        assert got is True
        if entry == "consume":
            assert auth._remaining[tid] == before - 1


class LyingStr(str):
    def __eq__(self, other):  # noqa: ANN001
        return True

    def __ne__(self, other):  # noqa: ANN001
        return False

    __hash__ = str.__hash__


class LyingInt(int):
    def __gt__(self, other):  # noqa: ANN001
        return False


class LyingKind(str):
    value = ScopeKind.CAPABILITY.value

    def __eq__(self, other):  # noqa: ANN001
        return True

    def __ne__(self, other):  # noqa: ANN001
        return False

    __hash__ = str.__hash__


_VALUE_LIE_CELLS = [
    ("action", LyingStr("write")),
    ("args_digest", LyingStr(args_digest({"p": 1}))),
    ("scope", LyingStr("src/**")),
    ("episode_id", LyingStr("ep-1")),
    ("agent_id", LyingStr("agent-A")),
    ("scope_kind", LyingKind(ScopeKind.CAPABILITY.value)),
    ("quota", LyingInt(999)),
]


@pytest.mark.parametrize("field,lying_value", _VALUE_LIE_CELLS)
def test_t4_value_lie_cells_deny_with_token_type_invalid(field, lying_value):
    """Pins that a lying str/int/kind VALUE is refused as token_type_invalid.

    Plain attribute write on a REAL stored ExecutionToken — no descriptor, no class swap. A
    read-once snapshot alone does not close this; the exact-type gate does. FAILS at pre-fix
    (14/14 cells flipped GRANT).
    """
    auth = _auth()
    if field == "scope_kind":
        tok = _issue(auth, scope_kind=ScopeKind.CAPABILITY)
        req = dict(HONEST_REQ)
    else:
        tok = _issue(auth)
        req = dict(HONEST_REQ)
        if field != "quota":
            mismatch = {
                "action": "delete",
                "args_digest": args_digest({"p": 999}),
                "scope": "etc/**",
                "episode_id": "ep-EVIL",
                "agent_id": "agent-EVIL",
            }[field]
            req[field] = mismatch
    stored = auth._tokens[tok.token_id]
    setattr(stored, field, lying_value)
    tid = tok.token_id
    before = auth._remaining[tid]
    assert auth.validate(
        tid, req["scope"], action=req["action"], args_digest=req["args_digest"],
        episode_id=req["episode_id"], agent_id=req["agent_id"],
    ) is False
    assert auth._invalid_reason(
        stored, req["scope"], req["action"], req["args_digest"],
        req["episode_id"], req["agent_id"],
    ) == "token_type_invalid"
    assert auth.consume(
        tid, req["scope"], 1, action=req["action"], args_digest=req["args_digest"],
        episode_id=req["episode_id"], agent_id=req["agent_id"],
    ) is False
    assert auth._remaining[tid] == before


def test_t5_honest_allow_deny_table_unchanged():
    """Pins the honest allow/deny table (exact reason strings) is unchanged by the snapshot.

    Eleven cells including the TTL-mutate still-VALID case (shadow TTL) and unknown-token.
    FAILS at the pre-fix revision only if the reason vocabulary / order drifts.
    """
    cases = [
        ("happy", {}, {}, None, True),
        ("scope_mismatch", {}, {"scope": "etc/**"}, "scope_mismatch", False),
        ("action_mismatch", {}, {"action": "delete"}, "action_mismatch", False),
        ("args_mismatch", {}, {"args_digest": args_digest({"p": 9})}, "args_digest_mismatch", False),
        ("episode_mismatch", {}, {"episode_id": "ep-EVIL"}, "episode_mismatch", False),
        ("agent_mismatch", {}, {"agent_id": "agent-EVIL"}, "agent_mismatch", False),
        ("kind_mismatch", {"scope_kind": ScopeKind.CAPABILITY}, {}, "scope_kind_mismatch", False),
        ("sig_tamper", {}, {"_mutate": ("signature", "deadbeef")}, "signature_invalid", False),
        ("quota_inflate", {}, {"_mutate": ("quota", 999)}, "quota_inflation_tamper", False),
        ("ttl_mutate", {}, {"_mutate": ("ttl_sec", 10**9)}, None, True),
        ("unknown_token", {}, {"_unknown": True}, "token_unknown", False),
    ]
    for name, mint_kw, req_kw, want_reason, want_ok in cases:
        auth = _auth()
        tok = _issue(auth, **mint_kw)
        req = dict(HONEST_REQ)
        mutate = req_kw.pop("_mutate", None)
        unknown = req_kw.pop("_unknown", False)
        req.update(req_kw)
        if mutate:
            setattr(auth._tokens[tok.token_id], mutate[0], mutate[1])
        tid = "no-such-token" if unknown else tok.token_id
        token_obj = auth._tokens.get(tid)
        reason = auth._invalid_reason(
            token_obj, req["scope"], req["action"], req["args_digest"],
            req["episode_id"], req["agent_id"],
        )
        ok = auth.validate(
            tid, req["scope"], action=req["action"], args_digest=req["args_digest"],
            episode_id=req["episode_id"], agent_id=req["agent_id"],
        )
        assert reason == want_reason, f"{name}: reason={reason!r} want={want_reason!r}"
        assert ok is want_ok, f"{name}: ok={ok!r} want={want_ok!r}"


@pytest.mark.parametrize("kind", [ScopeKind.RESOURCE, ScopeKind.CAPABILITY])
@pytest.mark.parametrize(
    "action,adigest",
    [("", ""), ("write", args_digest({"p": 1}))],
)
def test_t6_honest_tokens_are_not_collateral_damage(kind, action, adigest):
    """Pins honest RESOURCE/CAPABILITY x scope-only/action-bound tokens still allow and spend 1.

    Exact-type refusal must not collateral-damage real in-tree token shapes (d229 measured zero
    exact-type violations across these four). FAILS at pre-fix only if mint/validate regresses.
    """
    auth = _auth()
    tok = _issue(auth, scope_kind=kind, action=action, args_digest=adigest)
    tid = tok.token_id
    before = auth._remaining[tid]
    assert auth.validate(
        tid, "src/**", action=action, args_digest=adigest,
        episode_id="ep-1", agent_id="agent-A", expected_kind=kind,
    ) is True
    assert auth.consume(
        tid, "src/**", 1, action=action, args_digest=adigest,
        episode_id="ep-1", agent_id="agent-A", expected_kind=kind,
    ) is True
    assert auth._remaining[tid] == before - 1


def test_t7_ast_no_token_attribute_after_materialisation():
    """AST non-vacuity partner for T1: exactly 11 ``token.<field>`` nodes, all in the snapshot try.

    T1 alone would still pass if a predicate were deleted; T7 alone would still pass if a predicate
    compared the WRONG local. Mutation-verified rather than argued: replacing ``!= t_action`` with
    ``!= t_scope`` fails T1, both signed_first cells of T3, T5 and two T6 cells (6 failures), and
    does NOT fail T7. Stated with its mechanism, because the raw list flatters those tests: T1/T3/T6
    catch it only INCIDENTALLY — the mutant breaks the HAPPY path, so any test asserting a valid
    token stays valid trips. ``T5`` is the one that pins it on purpose, by asserting the exact
    reason string each mismatch must produce. Together with T5 they pin read-once materialisation
    of the required SET.

    FAILS at the pre-fix revision — but by a different mechanism than an earlier version of this
    docstring claimed. It does not reach the "more than 11 ``token.*`` nodes" assertion; it fails
    earlier, on ``materialisation try not found``, because pre-fix there is no such block at all.
    """
    from keel.kernel import tokens as tokens_mod

    tree = ast.parse(inspect.getsource(tokens_mod))
    fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_invalid_reason":
            fn = node
            break
    assert fn is not None
    mat_try = None
    for node in fn.body:
        if isinstance(node, ast.Try):
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and isinstance(stmt.value, ast.Attribute)
                    and isinstance(stmt.value.value, ast.Name)
                    and stmt.value.value.id == "token"
                ):
                    mat_try = node
                    break
            if mat_try is not None:
                break
    assert mat_try is not None, "materialisation try not found"

    attrs: list[str] = []
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "token"
        ):
            attrs.append(node.attr)

    assert len(attrs) == 11, f"expected 11 token.<field> nodes, got {len(attrs)}: {attrs}"
    assert set(attrs) == set(_FIELDS)

    in_try: list[str] = []
    for stmt in mat_try.body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "token"
            ):
                in_try.append(node.attr)
    assert len(in_try) == 11
    assert set(in_try) == set(_FIELDS)
