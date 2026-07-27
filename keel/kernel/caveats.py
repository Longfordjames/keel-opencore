"""Macaroon-style OFFLINE attenuation of capability tokens.

WHY THIS EXISTS
---------------
An ``ExecutionToken`` (keel.kernel.tokens) is a signed grant: a scope, an optional
action/args binding, a quota and a TTL. To *narrow* such a grant today you must go back
to the ``TokenAuthority`` and mint a fresh, tighter token. That is an online, privileged
round-trip — the holder cannot, on its own, hand a more-restricted version of its own
capability to a sub-component.

Macaroons (Birgisson, Politz, Erlingsson, Lentczner & Lampson, "Macaroons: Cookies with
Contextual Caveats for Decentralized Authorization in the Cloud", NDSS 2014) solve this:
the holder of a credential can *attenuate* it OFFLINE by appending **caveats** —
predicates that must hold at use time. Appending a caveat can only ever *restrict* what
the credential authorizes; it can never widen it, and it requires no contact with the
issuer. Anyone downstream can attenuate further, and all caveats compose (every one must
hold). In the original Macaroon construction each caveat is chained into an HMAC so it is
tamper-evident; here the integrity of the *underlying* grant is already guaranteed by the
``TokenAuthority``'s HMAC signature (verified on every ``check_caveats`` call), and the
caveats themselves can only subtract authority — a forged/added caveat can only make the
capability *more* restrictive, never less, so it is harmless to the issuer's security.

DESIGN — "attenuation only ever restricts"
------------------------------------------
``check_caveats`` enforces a logical AND of two independent conditions:

  1. the ORIGINAL token still validates against its ``TokenAuthority`` for the requested
     scope/action/args (this is the issuer's authority — the floor that caveats sit on
     top of and can never raise), and
  2. EVERY appended caveat holds for the request context.

Because (1) is evaluated by the unmodified ``TokenAuthority`` and (2) can only ever say
"no", an attenuated capability is, by construction, a subset of the base token's
authority. We do NOT modify ``TokenAuthority``; we wrap it.

A caveat is just a predicate ``holds(ctx) -> bool`` over a ``RequestContext``. Provided
predicates: scope-prefix restriction, action allowlist, expiry-before, max-uses.

A2A DELEGATION (``DelegateTo`` / :func:`delegate`)
--------------------------------------------------
Identity rebinding is *not* ordinary narrowing: appending a ``DelegateTo`` changes who may
spend the capability. Only :func:`delegate` may extend a delegation chain, and it requires a
``requester_agent_id`` matching the current holder (:func:`_current_holder_agent_id`) before
appending. :func:`attenuate` rejects bare ``DelegateTo`` caveats.

CAUTION on what this closes: ``requester_agent_id`` is a CALLER-ASSERTED string, exactly like
``RequestContext.agent_id`` at spend time — it is not cryptographically verified against the
caller's real identity (that authentication, if any, lives OUTSIDE this module, in whatever
assigns ``agent_id`` to a request in the first place). This gate closes the round9 hijack —
merely *possessing a reference* to a delegated capability (e.g. via shared multi-agent-
framework state) is no longer sufficient to install yourself as the new tail — it does NOT
defend against a caller that can also successfully assert a *false* ``requester_agent_id``
(the same trust boundary ``check_caveats`` already rests on system-wide). Nor does it defend
against a caller sophisticated enough to hand-construct an ``AttenuatedCapability`` directly
(``dataclasses.replace``, the raw constructor, or the private ``_attenuate_unchecked`` escape
hatch), bypassing :func:`attenuate`/:func:`delegate` entirely — that remains an out-of-scope
residual of a non-HMAC-sealed caveat chain (closing it would require sealing every caveat, a
materially larger redesign than this fix).
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace

from keel.kernel.policy import _is_traversal, _normalize_resource
from keel.kernel.tokens import TokenAuthority
from keel.kernel.types import ExecutionToken, ScopeKind

__all__ = [
    "RequestContext",
    "Caveat",
    "ScopePrefix",
    "ActionAllowlist",
    "ExpiryBefore",
    "MaxUses",
    "DelegateTo",
    "AttenuatedCapability",
    "attenuate",
    "delegate",
    "check_caveats",
]


@dataclass
class RequestContext:
    """What the holder is asking to do, presented at use time.

    ``scope``/``action``/``args_digest`` are checked against BOTH the underlying token
    (via the authority) and the caveats. ``resource`` is the concrete thing being touched
    (a path, url, ...) that scope-prefix caveats narrow; it defaults to ``scope`` so a
    caller that only thinks in scopes still works.
    """

    scope: str
    action: str = ""
    args_digest: str = ""
    resource: str = ""
    # the SPENDING principal/episode — checked against the base token's committed (episode_id, agent_id)
    # so an attenuated capability cannot be replayed across episodes/principals (audit C1 on the macaroon
    # API). Empty = not declared -> no cross-check (back-compat), matching the kernel.consume opt-in.
    episode_id: str = ""
    agent_id: str = ""

    def __post_init__(self) -> None:
        if not self.resource:
            self.resource = self.scope


class Caveat(ABC):
    """A first-party predicate that must hold for an attenuated capability to authorize.

    Caveats can ONLY narrow: ``check_caveats`` already requires the base token to
    validate, so a caveat returning ``True`` cannot grant anything the token did not, and
    a caveat returning ``False`` removes authority. ``holds`` must be a pure function of
    the request context and ``now`` (no hidden mutation of the request), so the same
    request always yields the same verdict and is auditable.
    """

    name: str = "caveat"

    @abstractmethod
    def holds(self, ctx: RequestContext, now: float) -> bool: ...

    def describe(self) -> str:
        return self.name


@dataclass(frozen=True)
class ScopePrefix(Caveat):
    """Restrict the capability to resources under ``prefix`` (a path-hierarchy narrowing).

    This is a NARROWING-only check: it constrains which resources within the token's
    scope may be touched. It does not, and cannot, grant access outside the token's scope
    — the authority still requires ``ctx.scope == token.scope`` independently.

    ``ctx.resource`` and ``prefix`` are both run through :func:`keel.kernel.policy._normalize_resource`
    (the same canonicalization GateChain uses) before comparison, and matched by path-segment
    (``resource == prefix`` or ``resource.startswith(prefix + "/")``) — never a bare
    ``str.startswith``. A bare startswith would let a delegated ``s/shared/`` prefix be
    escaped via ``s/shared/../private`` (or its percent-encoded form) and would let a
    sibling subtree ``s/shared_evil/`` collide with an unslashed ``s/shared`` prefix.
    """

    prefix: str
    name: str = field(default="scope_prefix", init=False)

    def holds(self, ctx: RequestContext, now: float) -> bool:
        # A resource that still carries `..` after normalization (or could not be fully
        # percent-decoded) escapes its own root regardless of prefix -- fail closed before
        # even looking at self.prefix.
        if _is_traversal(ctx.resource):
            return False
        resource = _normalize_resource(ctx.resource)
        prefix = _normalize_resource(self.prefix).rstrip("/")
        if not prefix:
            # self.prefix itself (rstrip("/")'d, no traversal resolution) is already empty
            # ("", "/", "//") -- an explicitly declared no-narrowing prefix, historically
            # narrows to nothing -> matches any (non-traversal) resource. A non-empty
            # self.prefix that only becomes empty here, after _normalize_resource resolves
            # a ".."/"." component (e.g. "/repo/.."), was never declared as no-narrowing
            # and must fail closed instead of silently matching everything.
            return not self.prefix.rstrip("/")
        # Segment-boundary match, not a bare startswith: "s/shared_evil" must not match prefix "s/shared".
        return resource == prefix or resource.startswith(prefix + "/")

    def describe(self) -> str:
        return f"scope_prefix({self.prefix!r})"


@dataclass(frozen=True)
class ActionAllowlist(Caveat):
    """Restrict to a fixed allowlist of action verbs."""

    actions: frozenset[str]
    name: str = field(default="action_allowlist", init=False)

    def __init__(self, actions) -> None:  # accept any iterable, freeze it
        object.__setattr__(self, "actions", frozenset(actions))

    def holds(self, ctx: RequestContext, now: float) -> bool:
        return ctx.action in self.actions

    def describe(self) -> str:
        return f"action_allowlist({sorted(self.actions)})"


@dataclass(frozen=True)
class ExpiryBefore(Caveat):
    """Deny once ``now`` reaches ``deadline`` (a wall-clock float, as from a Clock).

    Strictly narrowing: it can only shorten the lifetime the token already grants via its
    TTL, never extend it.
    """

    deadline: float
    name: str = field(default="expiry_before", init=False)

    def holds(self, ctx: RequestContext, now: float) -> bool:
        return now < self.deadline

    def describe(self) -> str:
        return f"expiry_before({self.deadline})"


class MaxUses(Caveat):
    """Allow at most ``limit`` successful checks through this caveat instance.

    Unlike the other caveats this one is STATEFUL: each passing ``check_caveats`` that
    consults it decrements a counter, so it caps how many times the *attenuated*
    capability may be used — a tighter bound than (and on top of) the token's own quota.
    The counter's NET advance is one-per-fully-passing check: a stateful caveat may
    TRANSIENTLY reserve a use (``_try_reserve``) before the token authority is asked to
    spend, and that reservation is RELEASED (``_release``) if any later step denies the
    request — so a request denied by some other caveat, or by the authority (return-False
    or an exception), nets zero use (see ``check_caveats``).

    THREAD SAFETY (2026-07-18 fix — a security audit found and empirically reproduced a
    TOCTOU race here): the OLD design let every concurrent ``check_caveats(consume=True)``
    call independently peek ``holds()`` — which only READ ``_used`` — then, much later,
    unconditionally call ``_commit()`` — which incremented it. Nothing serialized the
    window between those two steps, so N threads could all see "not yet at the limit",
    all proceed, and all increment, overshooting ``limit`` (reproduced live on the pre-fix
    code via the barrier-rendezvous the regression test uses: concurrent threads racing a
    ``MaxUses(1)`` overshoot the cap — 2–4 successes against a limit of 1 seen across
    independent re-runs; the exact count is scheduling-dependent, and a bare
    ``sys.setswitchinterval`` WITHOUT the barrier did NOT reliably reproduce it here). A
    ``threading.Lock`` alone would not fix this if ``holds()`` and ``_commit()`` stay two
    separate lock acquisitions with ``authority.consume()`` (which can itself fail) run in
    between — so ``check_caveats`` now calls the new ``_try_reserve()``/``_release()`` pair
    instead of ``holds()``-then-``_commit()`` for this caveat: reservation happens atomically
    UNDER THE SAME LOCK ACQUISITION as the limit check, and BEFORE the token authority is
    asked to spend real quota. A request that LOSES the reservation itself (``_try_reserve``
    returns False) is turned away before it spends any quota via ``authority.consume`` (it
    has already passed ``authority.validate`` above, but no use or quota is spent) — nothing
    to unwind for that loser. A request that WINS the reservation but is then denied by a
    LATER step (``authority.consume`` returns False, or raises) DOES have its reservation
    unwound via ``_release`` — in ``check_caveats`` the ``_try_reserve()`` call and the
    ``authority.consume()`` spend are EACH wrapped in try/except, so a False return OR an
    exception raised BY either releases the reservations taken so far in this call, and no
    denied request permanently burns a use. (This rests on ``MaxUses``'s own primitives —
    ``_try_reserve``/``_release``/``_commit``, each a lock-guarded int op — being non-raising;
    it does NOT claim coverage of an asynchronous interpreter exception, e.g.
    ``KeyboardInterrupt``, landing between statements, which no caveat contract promises.)
    One accepted trade-off: while a winner's reservation is briefly
    held across ``authority.consume``, a concurrent ``holds()`` / read-only peek may
    transiently see the cap as full and be denied — an over-DENIAL, which is the fail-SAFE
    direction for a security cap (the bug being fixed is the opposite, over-ADMISSION). That
    transient over-denial window closes the moment the spend resolves: on SUCCESS the
    reservation converts into the committed use (kept, NOT released); on a denied or raising
    spend it is released.
    """

    name = "max_uses"

    def __init__(self, limit: int) -> None:
        if limit < 0:
            raise ValueError("MaxUses limit must be >= 0")
        self._limit = limit
        self._used = 0
        self._lock = threading.Lock()

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self._limit - self._used)

    def holds(self, ctx: RequestContext, now: float) -> bool:
        # Peek only: do NOT mutate here, or a later-failing caveat would still consume a
        # use. Kept for the non-stateful AND-composition scan in check_caveats (a fast
        # early-out before ``authority.consume`` spends any quota — note this scan runs
        # AFTER authority.validate, not before it); the ACTUAL atomic reservation for a
        # consume=True call happens later via _try_reserve, not here.
        with self._lock:
            return self._used < self._limit

    def _try_reserve(self) -> bool:
        """Atomically check-and-increment under the lock. Returns False (state
        UNCHANGED) if the limit is already reached — the caller must treat that as a
        hard deny and must NOT have spent any other resource yet for this attempt."""
        with self._lock:
            if self._used >= self._limit:
                return False
            self._used += 1
            return True

    def _release(self) -> None:
        """Undo a reservation made by ``_try_reserve`` when a LATER step in
        ``check_caveats`` (e.g. the token authority's own quota check) fails — so a
        request that is ultimately denied never permanently burns a use."""
        with self._lock:
            if self._used > 0:
                self._used -= 1

    def _commit(self) -> None:
        # Legacy unconditional-increment path (kept for direct-caller test compatibility,
        # e.g. keel/tests/test_depth_coverage.py exercises _commit() directly including
        # past the limit to check `remaining` clamps to 0). check_caveats itself no longer
        # calls this for MaxUses — it uses _try_reserve/_release instead (see class docstring).
        with self._lock:
            self._used += 1

    def describe(self) -> str:
        with self._lock:
            return f"max_uses({self._used}/{self._limit})"


@dataclass(frozen=True)
class DelegateTo(Caveat):
    """Bind the capability to a specific DELEGATE principal — it may be exercised ONLY by an agent whose
    request declares ``ctx.agent_id == agent_id``.

    This is what makes agent-to-agent (A2A) delegation safe: agent A hands agent B a capability that ONLY B
    can use, so (1) A cannot LAUNDER a request it was refused by routing it through B's identity, (2) merely
    POSSESSING a reference to the delegated capability is useless to a third agent C going through the
    public :func:`attenuate` / :func:`delegate` API — ``attenuate`` rejects bare ``DelegateTo``, and
    ``delegate`` checks ``requester_agent_id`` (a caller-asserted string, like ``ctx.agent_id`` at spend
    time — not cryptographically verified) against the current holder before extending the chain, so C
    cannot install itself as the new tail without ALSO successfully asserting a false identity (the same
    trust boundary :func:`check_caveats` already rests on) — but this does NOT defend against a caller
    sophisticated enough to hand-construct an ``AttenuatedCapability`` via ``dataclasses.replace``, the raw
    constructor, or the private ``_attenuate_unchecked`` helper (bypassing these entry points entirely; a
    known residual of a non-cryptographically-sealed caveat chain), and (3) the chain stays attributable.
    When a DelegateTo caveat is present, :func:`check_caveats` binds the principal to THIS caveat instead of
    the base token's original issuer (the capability has been delegated AWAY from the issuer to the
    delegate)."""

    agent_id: str
    name: str = field(default="delegate_to", init=False)

    def holds(self, ctx: RequestContext, now: float) -> bool:
        return bool(self.agent_id) and ctx.agent_id == self.agent_id

    def describe(self) -> str:
        return f"delegate_to({self.agent_id!r})"


@dataclass(frozen=True)
class AttenuatedCapability:
    """A base ``ExecutionToken`` plus an append-only list of narrowing caveats.

    Construct via :func:`attenuate`. Re-attenuating an existing capability appends to its
    caveat list (and never drops a caveat), so authority only ever shrinks down a chain
    of holders. Immutable: ``attenuate`` returns a new object. Identity rebinding
    (``DelegateTo``) is NOT appendable via :func:`attenuate` — use :func:`delegate`, which
    checks that a caller-asserted ``requester_agent_id`` matches the current holder before
    extending the chain. This API-level gate stops mere POSSESSION of a leaked reference from
    being enough to hijack a delegation (round9); it is not a cryptographic proof of identity,
    and it does not defend against hand-constructing an ``AttenuatedCapability`` directly
    (``dataclasses.replace``, the raw constructor, or the private ``_attenuate_unchecked``
    helper) — all bypass the gate and remain an out-of-scope residual of a non-HMAC-sealed
    caveat chain.
    """

    token: ExecutionToken
    caveats: tuple[Caveat, ...] = ()

    def describe(self) -> str:
        return " AND ".join(c.describe() for c in self.caveats) or "<no caveats>"


def attenuate(
    target: ExecutionToken | AttenuatedCapability,
    caveats: Caveat | list[Caveat] | tuple[Caveat, ...],
) -> AttenuatedCapability:
    """OFFLINE-attenuate a token (or already-attenuated capability) with more caveats.

    This NEVER contacts the ``TokenAuthority`` — it is a pure, local operation any holder
    can perform on a credential it already has. Appending caveats can only restrict; the
    returned capability authorizes a (non-strict) subset of what ``target`` did.

    A bare ``DelegateTo`` is REFUSED here with ``TypeError`` — it rebinds the principal rather
    than narrowing, so it cannot be added without checking a caller-asserted
    ``requester_agent_id`` against the current holder first; use :func:`delegate` instead.
    """
    if isinstance(caveats, Caveat):
        new = (caveats,)
    else:
        new = tuple(caveats)
    for c in new:
        if not isinstance(c, Caveat):
            raise TypeError(f"not a Caveat: {c!r}")
        if isinstance(c, DelegateTo):
            raise TypeError(
                "attenuate() cannot append DelegateTo directly (identity-rebinding, not narrowing) "
                "— use delegate(), which checks requester_agent_id against the current holder "
                "before extending the chain"
            )

    return _attenuate_unchecked(target, new)


def _attenuate_unchecked(
    target: ExecutionToken | AttenuatedCapability,
    new: tuple[Caveat, ...],
) -> AttenuatedCapability:
    """Append ``new`` caveats with NO DelegateTo / holder check — used internally by
    :func:`attenuate` (after its checks) and by :func:`delegate` (after its checks). Like
    ``dataclasses.replace``/the raw ``AttenuatedCapability`` constructor, calling this private
    helper directly bypasses the module's public safeguards entirely — it is not a security
    boundary, it is the un-gated primitive the gated public functions build on."""
    if isinstance(target, AttenuatedCapability):
        return replace(target, caveats=target.caveats + new)
    # The macaroon/delegation path validates+spends the base token as a RESOURCE scope (check_caveats expects
    # ScopeKind.RESOURCE). A CAPABILITY token (a single-use tool-name credential minted gate_policy=False) is
    # never delegated — it is consumed in place by the integration gate. Reject it HERE, fail-loud, so the
    # RESOURCE-only invariant is explicit rather than a silent always-deny downstream (ScopeKind audit, LOW).
    if target.scope_kind is not ScopeKind.RESOURCE:
        raise ValueError(f"cannot attenuate/delegate a {target.scope_kind.value} token; only RESOURCE scopes")
    return AttenuatedCapability(token=target, caveats=new)


def _current_holder_agent_id(target: ExecutionToken | AttenuatedCapability) -> str:
    """The agent_id that must currently present ctx.agent_id to further re-delegate ``target``: the tail
    of its existing DelegateTo chain if it has been delegated, else the base token's own committed
    agent_id (mirrors check_caveats' own delegates[-1]-wins precedent)."""
    if isinstance(target, AttenuatedCapability):
        delegates = [c for c in target.caveats if isinstance(c, DelegateTo)]
        if delegates:
            return delegates[-1].agent_id
        return target.token.agent_id
    return target.agent_id


def delegate(
    target: ExecutionToken | AttenuatedCapability,
    to_agent_id: str,
    caveats: Caveat | list[Caveat] | tuple[Caveat, ...] = (),
    *,
    requester_agent_id: str,
    max_depth: int = 3,
) -> AttenuatedCapability:
    """A2A DELEGATION: hand a SUBSET of ``target`` to agent ``to_agent_id``.

    Returns ``target`` attenuated with a :class:`DelegateTo` (binding it to that child principal) plus any
    additional narrowing ``caveats``. ``requester_agent_id`` is REQUIRED and must equal the current holder
    of ``target`` (the tail ``DelegateTo`` if it has been delegated, else the base token's committed
    ``agent_id``); otherwise ``PermissionError`` — only the current holder may extend the chain. Extra
    ``caveats`` must not include ``DelegateTo`` (smuggling a second identity rebind past the intended tail
    is refused). Because attenuation only ever SHRINKS authority, a delegated capability is a (non-strict)
    subset of the delegator's — so a delegation chain's effective authority is the INTERSECTION down the
    chain, never the UNION (closes the authority-union-escalation class: a narrow-capability child cannot
    acquire the broad authority of a parent). ``max_depth`` caps the chain length (counting the DelegateTo
    caveats already present); a deeper re-delegation raises ``ValueError`` (anti unbounded delegation /
    depth-confusion). Pure + offline like :func:`attenuate` — no ``TokenAuthority`` contact; the child
    agent later spends the result via :func:`check_caveats`, which enforces the DelegateTo principal
    binding. ``requester_agent_id`` is a CALLER-ASSERTED string (like ``ctx.agent_id`` at spend time),
    not a cryptographic proof — this check stops mere POSSESSION of a leaked reference from being enough
    to hijack a delegation (round9), but not a caller that can also assert a false identity, and not a
    caller that hand-constructs an ``AttenuatedCapability`` directly (``dataclasses.replace``, the raw
    constructor, or the private ``_attenuate_unchecked`` helper), all of which remain an out-of-scope
    residual of a non-HMAC-sealed caveat chain."""
    if not to_agent_id:
        raise ValueError("delegate requires a non-empty to_agent_id")
    extra = (caveats,) if isinstance(caveats, Caveat) else tuple(caveats)
    for c in extra:
        if isinstance(c, DelegateTo):
            raise TypeError("extra caveats passed to delegate() cannot include DelegateTo")
    holder = _current_holder_agent_id(target)
    if requester_agent_id != holder:
        raise PermissionError(
            f"delegate(): requester {requester_agent_id!r} is not the current holder "
            f"({holder!r}) — only the current holder may extend a delegation chain"
        )
    existing = target.caveats if isinstance(target, AttenuatedCapability) else ()
    depth = sum(1 for c in existing if isinstance(c, DelegateTo))
    if depth >= max_depth:
        raise ValueError(f"delegation chain too deep ({depth} >= max_depth {max_depth})")
    return _attenuate_unchecked(target, (DelegateTo(to_agent_id), *extra))


def check_caveats(
    attenuated: AttenuatedCapability,
    authority: TokenAuthority,
    ctx: RequestContext,
    now: float,
    *,
    consume: bool = False,
    amount: int = 1,
    kill_check=None,
) -> bool:
    """Authorize a request against an attenuated capability. Returns True iff ALL hold:

      1. the UNDERLYING token still validates against ``authority`` for the requested
         scope/action/args — AND, when ``ctx`` declares them, the spending episode/principal
         (the issuer's floor — caveats can never raise it), and
      2. every appended caveat holds for ``ctx`` at ``now``.

    Both must be true, so an attenuated capability is always a subset of the base token:
    attenuation only ever restricts, never widens.

    ``consume=True`` additionally spends ``amount`` of the base token's quota via
    ``TokenAuthority.consume`` (atomic), binding the spend to ``ctx.episode_id``/``ctx.agent_id`` and
    committing any stateful caveats (e.g. ``MaxUses``): such a caveat is RESERVED atomically before the
    spend and its reservation is RELEASED if the spend is denied (return-False) or raises, so a denied
    request never burns a use. On the return-False path the spend also deducted no quota (``consume``
    returns False before any deduct), so nothing at all is spent; on a raising spend the reservation is
    still released, but quota accounting on that path is ``TokenAuthority.consume``'s own concern, not
    something ``check_caveats`` unwinds.

    SCOPE of "never burns a use" (2026-07-18 verify leg, grounded): this holds for every caveat that
    reserves via ``_try_reserve`` — i.e. ALL stateful caveats today, since ``MaxUses`` is the only one
    and it reserves. It does NOT cover a hypothetical FUTURE stateful caveat that exposes ``_commit``
    but NOT ``_try_reserve``: such a caveat is committed in the trailing ``_commit`` loop AFTER a
    SUCCESSFUL spend, so if its ``_commit`` raises there, the quota is already spent and any prior
    commits stay applied — that trailing loop is not exception-safe. No such caveat exists (the loop is
    empty in practice: every current stateful caveat is skipped via ``reserved_ids``), so this is a
    contract note for future caveats, not a currently-reachable defect.

    KILL ENFORCEMENT: the kill switch lives on the Kernel, not the authority. A Kernel BINDS its kill
    state into its ``TokenAuthority`` at construction, so passing ``authority=kernel.tokens`` here makes
    this macaroon spend fail CLOSED under FREEZE/QUOTA_ZERO BY DEFAULT — even with ``kill_check=None`` —
    closing the ``kill_check=None`` DEFAULT fail-open on this exported path (the audit-C2 / REDTEAM #9
    residual, for a *kernel-bound* authority; NOT a blanket close — a standalone authority still
    fail-opens, and a per-call ``kill_check`` can still override). A per-call ``kill_check`` OVERRIDES the
    bound one; pass the PUBLIC ``kernel.kill_active`` (not the private ``_kill_active``) if you wire it
    explicitly, or to enforce a kill on a *standalone* authority (one built without a bound kill_check has
    no kill state to consult and stays fail-open).
    """
    # (1) Issuer's authority. The token's scope/action/args + episode/principal binding, TTL, quota, and
    #     HMAC signature are enforced by the AUTHORITY, which we do not loosen. A caveat cannot raise any of
    #     it. (Kill state is not intrinsic to the authority; a Kernel binds its _kill_active in at
    #     construction, and a per-call kill_check overrides it — both enforced on the spend below.)
    ep = ctx.episode_id or None
    # A2A: a DELEGATED capability rebinds the principal to its DelegateTo caveat (the delegate), NOT the
    # base token's issuer — so we must NOT also require ctx.agent_id == issuer on the base token, or the
    # legitimate delegate would be rejected. The DelegateTo caveat's holds() still enforces
    # ctx.agent_id == delegate in step (2), so the principal stays bound — just to the delegate. (Episode
    # binding is kept: a delegated cap is used within the token's episode.)
    # A2A: a delegated capability rebinds the principal to the TAIL of its DelegateTo chain (the current
    # holder); earlier DelegateTo links are provenance (re-delegation A->B->C: C is the holder, B is
    # history). So the LAST DelegateTo must match ctx.agent_id, and the base token is NOT also bound to its
    # original issuer (agent_id=None) — else the legitimate delegate would be rejected. A non-delegated cap
    # keeps the issuer binding (C1). Episode binding is kept either way.
    delegates = [c for c in attenuated.caveats if isinstance(c, DelegateTo)]
    if delegates and not delegates[-1].holds(ctx, now):
        return False
    ag = None if delegates else (ctx.agent_id or None)
    token_ok = authority.validate(
        attenuated.token.token_id, ctx.scope, ctx.action, ctx.args_digest, episode_id=ep, agent_id=ag
    )
    if not token_ok:
        return False

    # (2) Every NON-delegate caveat must hold. AND-composition: the first failing caveat denies. (The
    #     principal binding was handled above against the DelegateTo chain tail; the rest still narrow.)
    for caveat in attenuated.caveats:
        if isinstance(caveat, DelegateTo):
            continue
        if not caveat.holds(ctx, now):
            return False

    if not consume:
        return True

    # 2026-07-18 FIX (security audit + reproduced race): stateful caveats (currently only
    # MaxUses) must RESERVE their capacity atomically BEFORE authority.consume() spends real
    # token quota, not after. The OLD order — holds() peek for everyone, then consume, then
    # unconditional _commit() for everyone — left a TOCTOU window: N concurrent callers could
    # all pass the holds() peek (nothing had incremented yet), all successfully spend token
    # quota, and all commit, overshooting a MaxUses(1) limit to N successes. Reserving first
    # (atomically, under the caveat's own lock) closes that window: a loser is turned away
    # here, before it spends any quota via authority.consume (it has already passed
    # authority.validate above), so nothing needs to be refunded for the request that's
    # ultimately denied. If a LATER step (authority.consume) still fails for some other
    # reason, any reservation already made in THIS call is released again.
    #
    # A reservation may be denied two ways: reserve() returns False, OR — for a FUTURE
    # stateful caveat whose _try_reserve can raise — reserve() itself throws. BOTH must
    # unwind the reservations already taken in THIS call, symmetric with the try/except
    # around authority.consume below; otherwise a denied request permanently burns them.
    # (MaxUses' own _try_reserve — a bare ``with self._lock`` int-increment — cannot raise
    # today, so this exception arm is a contract guard for the generic ``_try_reserve``
    # protocol, not a fix for a currently-reachable bug; see test_max_uses_reservation_
    # released_when_a_reserve_raises.)
    reserved: list = []
    for caveat in attenuated.caveats:
        reserve = getattr(caveat, "_try_reserve", None)
        if callable(reserve):
            try:
                ok = reserve()
            except BaseException:
                for r in reserved:
                    r._release()
                raise
            if not ok:
                for r in reserved:
                    r._release()
                return False
            reserved.append(caveat)

    # Commit phase: only now that everything (including the atomic reservations above)
    # passes do we spend quota. consume() re-validates atomically under the authority's lock
    # (incl. the episode/principal binding) and evaluates kill_check UNDER that lock before
    # the deduct, so a kill landing concurrently refuses the spend.
    # A reservation made above must be released on EITHER a clean ``spent is False`` OR an
    # EXCEPTION out of consume(). NOTE the non-int ``amount`` case (bugs.log #8) is NOT a
    # raise — ``TokenAuthority.consume`` returns False for a non-int type (tokens.py), so it
    # takes the ``spent is False`` arm; the try/except here guards a GENUINELY raising
    # consume (a buggy/duck-typed authority, or any future raising path), so a losing
    # request never permanently burns the reserved use (a self-DoS on the cap). The
    # try/except restores the "no denied request permanently burns a use" invariant even on
    # the raising path; the exception itself still propagates unchanged (release then
    # re-raise, never swallow).
    try:
        spent = authority.consume(
            attenuated.token.token_id, ctx.scope, amount, ctx.action, ctx.args_digest,
            episode_id=ep, agent_id=ag, kill_check=kill_check,
        )
    except BaseException:
        for r in reserved:
            r._release()
        raise
    if not spent:
        for r in reserved:
            r._release()
        return False
    reserved_ids = {id(c) for c in reserved}
    for caveat in attenuated.caveats:
        if id(caveat) in reserved_ids:
            continue  # already atomically reserved above; do not double-increment
        commit = getattr(caveat, "_commit", None)
        if callable(commit):
            commit()
    return True
