"""Capability-token authority.

Issues HMAC-signed, quota- and TTL-bounded execution tokens and validates/consumes
them atomically. This is the heart of the "no token -> no privileged action" invariant.
Extracted and de-coupled from twin_shadow.tcb.control_plane (token logic + rate limiter).
"""

from __future__ import annotations

import hashlib
import hmac
import math
import secrets
import threading
import uuid
from collections import deque
from collections.abc import Callable

from keel.kernel.clock import Clock, SystemClock
from keel.kernel.types import ExecutionContext, ExecutionToken, ScopeKind


def args_digest(payload: object) -> str:
    """Canonical SHA-256 digest of an action's arguments, for action-bound tokens."""
    import hashlib as _h
    import json as _j

    blob = _j.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return _h.sha256(blob.encode()).hexdigest()


class RateLimiter:
    """Sliding-window limiter: at most `max_per_minute` allows per 60s."""

    def __init__(self, max_per_minute: int = 120, clock: Clock | None = None) -> None:
        # round6: max_per_minute=NaN/+inf defeats `len(events) >= self._max` (always False),
        # so the limiter never denies. 0 stays legal ("zero rate -> deny every call").
        if not math.isfinite(max_per_minute):
            raise ValueError("max_per_minute must be finite")
        self._max = max_per_minute
        self._clock = clock or SystemClock()
        self._events: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        now = self._clock.now()
        with self._lock:
            while self._events and now - self._events[0] >= 60.0:
                self._events.popleft()
            if len(self._events) >= self._max:
                return False
            self._events.append(now)
            return True


class TokenAuthority:
    """Mints and verifies execution tokens. Thread-safe."""

    def __repr__(self) -> str:
        # NEVER expose the HMAC signing secret via repr / str / log / exception traceback (canon Δ6, key
        # isolation): a leaked key forges every token in the TCB. Show only the non-sensitive shape.
        return f"<TokenAuthority tokens={len(getattr(self, '_tokens', {}))} secret=***>"

    def __init__(
        self,
        secret: bytes | None = None,
        clock: Clock | None = None,
        *,
        quota: int = 100,
        ttl_sec: int = 300,
        rate_per_minute: int = 120,
        kill_check: Callable[[], bool] | None = None,
    ) -> None:
        self._secret = secret or secrets.token_bytes(32)
        self._clock = clock or SystemClock()
        # round14: quota/ttl_sec=NaN/+inf defeats `_remaining <= 0` / TTL expiry (always False),
        # so a minted token never exhausts / never expires. 0 stays legal (out of scope here).
        if not math.isfinite(quota):
            raise ValueError("quota must be finite")
        if not math.isfinite(ttl_sec):
            raise ValueError("ttl_sec must be finite")
        self._default_quota = quota
        self._default_ttl = ttl_sec
        # BOUND kill state (audit C2, exported-API residual REDTEAM #9). The authority does not
        # itself own the kill switch (it lives on the Kernel), so a Kernel BINDS its kill state in
        # here at construction (``kill_check=self._kill_active``). ``consume`` then consults this by
        # DEFAULT, so the exported spend paths that funnel through it — a direct
        # ``TokenAuthority.consume(...)`` and ``check_caveats(..., consume=True)`` — fail CLOSED under
        # FREEZE/QUOTA_ZERO without the caller having to remember a hook. A STANDALONE
        # ``TokenAuthority()`` (no Kernel) leaves this ``None`` and stays fail-open (correct: there is
        # no killswitch to consult) — the honest residual. A per-call ``kill_check`` still overrides.
        self._bound_kill_check = kill_check
        self._lock = threading.RLock()
        self._tokens: dict[str, ExecutionToken] = {}
        # Immutable record of each token's quota ceiling and TTL/issued_at at mint time.
        # quota/ttl_sec/issued_at in ExecutionToken are mutable (quota decrements on
        # consume; an attacker who holds a reference could mutate the others).  We keep
        # the original values here so the HMAC can be verified against the as-issued
        # parameters rather than the mutable field, defeating in-memory escalation.
        self._issued_quota: dict[str, int] = {}
        self._issued_ttl: dict[str, int] = {}
        self._issued_at: dict[str, float] = {}
        # AUTHORITATIVE remaining quota, decremented on consume and immune to token mutation. The
        # mutable token.quota field is advisory only: a holder who resets it back to the ceiling cannot
        # replenish a spent capability, because enforcement reads THIS shadow, not the token.
        self._remaining: dict[str, int] = {}
        # AS-ISSUED episode, kept for AUDIT ATTRIBUTION only — never consulted by any authorization
        # predicate. Same motivation as the shadows above (the holder's ExecutionToken is mutable AND
        # is the same object this authority stores), but a different purpose: the kernel's spend-path
        # audit records must be attributable to the episode the authority COMMITTED, not to whatever
        # episode a caller's token object reports. PRE-FIX BEHAVIOUR, in the past tense because this
        # shadow is what changed it: a caller could hand over an ordinary
        # `dataclasses.replace(tok, episode_id=...)` copy carrying a real token_id and a real
        # signature, so authorization still succeeded (the authority re-looks-up its own object)
        # while the record landed in whatever episode's view the caller named.
        self._issued_episode: dict[str, str] = {}
        self._rate = RateLimiter(rate_per_minute, clock=self._clock)
        self._revoked = False

    # --- minting -------------------------------------------------------------
    def rate_ok(self) -> bool:
        return self._rate.allow()

    def issue(
        self,
        ctx: ExecutionContext,
        *,
        quota: int | None = None,
        ttl_sec: int | None = None,
        scope_kind: ScopeKind = ScopeKind.RESOURCE,
        kill_check: Callable[[], bool] | None = None,
    ) -> ExecutionToken | None:
        """Mint a capability token for ``ctx``.

        `kill_check`, when supplied, is evaluated UNDER the token lock immediately before the mint
        commit and must return True iff a kill (FREEZE/QUOTA_ZERO/...) is active; if it reports a kill
        the mint is refused (returns None, no token committed). This closes the kill<->mint TOCTOU: the
        kill flags are read and the token is committed inside ONE critical section, so a mint can no
        longer complete after the flags were set but before the commit. A `kill_check` that itself raises
        fails CLOSED (refused). When no per-call `kill_check` is passed, minting proceeds without
        consulting any construction-bound check — refusal is OPT-IN per call (Kernel.authorize and
        InterruptHandler.resolve(APPROVE) both pass `_kill_active` explicitly; a caller that omits
        `kill_check` entirely still mints unconditionally). `quota`/`ttl_sec` (per-call override, or
        the construction-time default) must be finite or this raises ``ValueError``."""
        resolved_quota = quota if quota is not None else self._default_quota
        resolved_ttl = ttl_sec if ttl_sec is not None else self._default_ttl
        if not math.isfinite(resolved_quota):
            raise ValueError("quota must be finite")
        if not math.isfinite(resolved_ttl):
            raise ValueError("ttl_sec must be finite")
        token_id = str(uuid.uuid4())
        issued_at = self._clock.now()
        sig = self._sign(
            token_id, ctx.episode_id, ctx.scope, ctx.action, ctx.args_digest,
            quota=resolved_quota, ttl_sec=resolved_ttl, issued_at=issued_at,
            agent_id=ctx.agent_id, scope_kind=scope_kind,
        )
        token = ExecutionToken(
            token_id=token_id,
            episode_id=ctx.episode_id,
            agent_id=ctx.agent_id,
            scope=ctx.scope,
            quota=resolved_quota,
            ttl_sec=resolved_ttl,
            issued_at=issued_at,
            signature=sig,
            action=ctx.action,
            args_digest=ctx.args_digest,
            scope_kind=scope_kind,
        )
        with self._lock:
            # Atomic kill re-check, INSIDE the token lock and immediately before the mint commit: a
            # FREEZE that lands after the kernel's pre-check but before this point still wins. Fail
            # closed on error. OPT-IN per call only — no fallback to self._bound_kill_check.
            if kill_check is not None:
                try:
                    if kill_check():
                        return None
                except Exception:
                    return None
            self._tokens[token_id] = token
            # Keep immutable shadow of the as-issued security parameters.
            # These are what the HMAC commits to; the mutable token.quota/ttl_sec/issued_at
            # are checked against these shadows in _valid_unlocked, so that any in-memory
            # mutation of the token fields is detected even after partial quota consumption.
            self._issued_quota[token_id] = resolved_quota
            self._issued_ttl[token_id] = resolved_ttl
            self._issued_at[token_id] = issued_at
            self._remaining[token_id] = resolved_quota
            # Commit the attribution episode in the SAME critical section as the token itself, so a
            # token minted HERE is never spendable while its attribution is unknown. Scoped to this
            # path on purpose (a verify leg flagged the unqualified "never"): anything that inserts
            # into `_tokens` without going through `issue` — test doubles do — stays spendable with
            # `attribution_episode` returning None, which the kernel then records as unattributed.
            self._issued_episode[token_id] = ctx.episode_id
        return token

    # --- verification --------------------------------------------------------
    def _invalid_reason(self, token: ExecutionToken | None, scope: str,
                        action: str = "", args_digest: str = "", episode_id: str | None = None,
                        agent_id: str | None = None,
                        expected_kind: ScopeKind = ScopeKind.RESOURCE) -> str | None:
        """Return the reason CODE of the FIRST failing check, or None iff the token is valid.

        The code is the FIRST failing check in a documented SEVERITY order (authority state ->
        authenticity AND FIELD TAMPER -> bindings -> lifecycle/budget), NOT a claim that it is the
        only or root cause; a token can fail several checks and only the first is reported. The
        ordering principle, learned by getting it wrong twice: a cause an ATTACKER produces must
        outrank one that ORDINARY OPERATION produces, or the order itself becomes a masking channel.

        ONE ORDERING RESIDUE, MEASURED AND LEFT IN PLACE rather than quietly reordered. This method
        runs BEFORE ``_consume_with_reason``'s kill check, so on the DIRECT ``TokenAuthority.consume``
        path (``check_caveats`` / the exported macaroon path) a token that is ALREADY exhausted AND
        under an active kill reports ``quota_exhausted``, not ``kill_active``. Probed at both call
        sites: direct -> ``quota_exhausted``, kernel -> ``kill_active`` (the Kernel's own top-level
        kill pre-check fires first, so the syscall every in-tree caller uses is correct). It is not a
        regression -- HEAD labelled neither -- and containment is OPERATOR-produced rather than
        attacker-produced, so it does not violate the rule above. It is left because moving the kill
        check would be a THIRD reorder of this function landed after its review round, which is the
        shape of change that injects the next defect; recorded as owed instead.

        OUTCOME PRESERVATION, stated as MEASURED rather than as the argument that motivated it.
        The order was changed so a TCB tamper alarm cannot be masked by a benign cause. Each
        predicate is an ATTRIBUTE READ plus a comparison, so for a WELL-TYPED token whose fields
        READ THE SAME EACH TIME the verdict is unchanged: an independent verify leg ran a 59-cell
        HEAD-vs-post grid and found 0 boolean differences with identical quota bookkeeping. That
        script was EPHEMERAL and is NOT in this repo -- the in-repo artifacts are
        ``research_kb/probes/d227_*`` (30 cells, both revisions) -- which pins refuse-vs-raise, NOT
        the booleans -- and the allow/deny table in ``tests/test_spend_reason_fidelity.py``, which is
        what pins the boolean verdicts going forward.
        TWO conditions in that sentence are load-bearing rather than decorative. "Reads the same
        each time": every committed field is now read EXACTLY ONCE into a local, and every
        predicate tests that materialised value, so the authenticated value and the tested value
        are the same object — a descriptor that returns A to ``_sign`` and B to a later binding
        check can no longer flip DENY into GRANT. Separately, a hostile field VALUE (a ``str`` /
        ``int`` subclass with a lying ``__ne__`` / ``__gt__``, installed by a plain field write on
        a real ``ExecutionToken``) was the strictly weaker attack that a read-once fix alone does
        NOT close — the local would hold the same lying object — which is why the exact-type gate
        (``type(...) is``, never ``isinstance``) exists below.

        RESIDUALS, MEASURED AND ATTRIBUTED TO THE RIGHT MECHANISM. (i) There is deliberately NO
        ``type(token) is ExecutionToken`` gate on the token OBJECT — it was considered and dropped
        on Occam grounds, because the read-once materialisation already closes the divergence class
        and an object-class gate would refuse legitimate subclassing. So a divergent descriptor
        passes the exact-type gate whether it is installed on ``ExecutionToken`` ITSELF **or on a
        subclass**: the gate never sees the object's CLASS, only its field VALUES. That a subclass
        carrying honest primitives is admitted at all is pinned in ``tests/test_token_field_snapshot
        .py`` by ``test_t1``'s census token (a subclass, verdict ``None``) — that token only COUNTS
        reads and is not itself the divergent case; the divergent case is ``test_t2``'s. The
        read-once materialisation is what contains BOTH descriptor placements, by making the value
        consistent across signing and testing. (ii) One diverging shape that the pre-fix double-read happened to flag
        is no longer flagged: a ``quota`` descriptor whose FIRST read is the honest ceiling and whose
        second is inflated reported ``quota_inflation_tamper`` before (the tamper check saw read #2)
        and is ALLOWED now (the single materialised value is the honest one). Its mirror image — the
        inflated value first — was GRANTED before and is DENIED now. Neither direction bypasses the
        budget (``_remaining`` is authoritative in both revisions); what changed is that the verdict
        is now a function of the value tested rather than of the read ORDER, which was never a
        property a caller could rely on. Stated as a disclosed trade, not smoothed away.
        (iii) CLOSED, and this paragraph is rewritten rather than annotated because it asserted a
        live defect that no longer exists. It used to read: "one out-of-scope read remains,
        ``kernel.py:578`` (``ep = token.episode_id ...``) reads the caller-supplied token for AUDIT
        ATTRIBUTION outside this function, so a hostile token can still mis-attribute an audit
        record's episode ... deliberately not fixed here." That read is GONE. The kernel now resolves
        its spend-path attribution through ``Kernel._attribution_episode``, which prefers this
        authority's ``attribution_episode`` commitment; measured, a ``dataclasses.replace`` decoy
        that previously recorded a successful spend under an attacker-chosen episode now records the
        committed one. The residual that remains is narrower and lives with that helper: an authority
        exposing no callable accessor still gets the old caller-object read.
        "Well-typed": the exception is
        the reason the guard below exists: ``_sign`` reads ``scope_kind.value`` and json-dumps
        the committed fields, and ``compare_digest`` demands str/bytes, so a token with a
        MUTATED field can make AUTHENTICITY RAISE rather than decide. Reaching it on every call
        exposes that on paths that previously short-circuited. An exception at this chokepoint
        is strictly WORSE than the reason-collapse this method was written to fix: no audit
        record is written at all, so the tamper attempt becomes INVISIBLE to the operator, and
        callers that contract for a bool (``memory_guard``, ``workers.base``, ``authorize_call``)
        get an unhandled error instead of a refusal. So authenticity FAILS CLOSED below: a token
        whose field read itself raised, or whose fields cannot even be signed or compared, is
        refused as ``token_malformed`` and audited, never raised. ``token_type_invalid`` is a
        DISTINCT code rather than folded into ``token_malformed``, because a constructed type
        violation is attacker-produced (measured: zero exact-type violations across four honest
        token shapes) while ``token_malformed`` means authenticity was UNDECIDABLE — collapsing
        them would repeat the audit-collapse defect this file just fixed.

        WHAT THE NEW CODE COSTS THE OPERATOR, measured rather than assumed to be free. The type
        gate runs BEFORE authenticity, so it RE-LABELS two families that previously surfaced
        differently: (a) a mutation that made signing/comparing RAISE (``scope_kind=None``,
        ``signature=b"..."``) used to read ``token_malformed`` and now reads
        ``token_type_invalid``; (b) a JSON-able wrong-type mutation that completed the HMAC and
        missed (``action=123``, ``scope=456``, ``agent_id=789``) used to read ``signature_invalid``
        and now reads ``token_type_invalid`` (probed at both revisions). Both stay DENIED — only the
        label moved — and the new label names the actual cause, but an operator whose runbook keys
        on ``signature_invalid`` for family (b) will not see it there any more. Consequently a token
        that is BOTH mis-typed AND forged now reports only the type violation, never
        ``signature_invalid``. ``token_malformed`` now has ONE producer with a known construction —
        the materialisation step, i.e. a field READ that raises — and that is deliberately NOT
        stated as its ONLY producer: the inner guard around ``_sign``/``compare_digest`` is KEPT as
        defence in depth and is NOT claimed unreachable. No construction that reaches it past the
        exact-type gate is known, which is not the same fact as proving none exists, and an
        exclusivity claim here would contradict that in the same breath.

        MEASURED, by ONE probe run at both revisions (``research_kb/probes/d227_*``, 30 mutation
        cells): HEAD raised out of ``consume()`` on 6 cells and out of ``validate()`` on 5; with
        this guard, 2 and 0. So the net effect on the crash surface is a REDUCTION, not a cost —
        but it is not zero, and the residue is named rather than rounded away. THOSE 2 CELLS ARE NOW
        0, and this paragraph is corrected rather than annotated because it described them as an open
        residual. They were both ``episode_id`` set to an object whose ``__str__`` raises, reaching
        the audit layer because ``Kernel.consume`` passed ``token.episode_id`` straight to
        ``record()``. That pass-through is gone: the kernel now takes its attribution from this
        authority's committed ``attribution_episode``, so re-running d227 UNCHANGED reports 28
        refused / 2 RAISED at the revision described above and 30 refused / 0 RAISED now. Scope of
        that claim, kept to what d227 computes: the probe tallies refuse-vs-raise out of
        ``consume()`` and does NOT itself attribute a raise to ``AuditChain._hash_record``'s json
        dump — that mechanism was identified by the iteration that first disclosed the residual. TWO
        DIFFERENT CLOSURES LIVE HERE AND MUST NOT BE CONFLATED (an earlier wording attached the wrong
        population limit to the wrong one, and a verify leg caught it): the CRASH closure covers EVERY
        authority, because both branches of ``Kernel._attribution_episode`` gate on
        ``type(...) is str``, so a hostile ``episode_id`` object reaches ``record()`` on neither —
        measured directly against an authority exposing NO accessor: ``ep=''``, no raise. The
        ATTRIBUTION-FORGERY closure is the narrower one: it holds only where a callable accessor
        exists, since the fallback still records whatever ``str`` the caller's object yields.
        ``validate()``, which
        never touches the audit chain, is clean on all 30. (An intermediate unguarded draft of
        this change was measured by a verify leg at 15 of 30 raising cells — quoted here only as
        the reason the guard was written, not as a property of the shipped code.)
        """
        if self._revoked:
            return "authority_revoked"
        if not token:
            return "token_unknown"
        try:
            t_id      = token.token_id
            t_episode = token.episode_id
            t_agent   = token.agent_id
            t_scope   = token.scope
            t_action  = token.action
            t_args    = token.args_digest
            t_kind    = token.scope_kind
            t_sig     = token.signature
            t_quota   = token.quota
            t_ttl     = token.ttl_sec
            t_issued  = token.issued_at
        except Exception:
            return "token_malformed"
        if (type(t_id) is not str or type(t_episode) is not str or type(t_agent) is not str
                or type(t_scope) is not str or type(t_action) is not str or type(t_args) is not str
                or type(t_sig) is not str or type(t_quota) is not int or type(t_ttl) is not int
                or type(t_issued) not in (int, float) or type(t_kind) is not ScopeKind):
            return "token_type_invalid"
        # Use the immutable as-issued shadow values (stored by the authority, not in the
        # mutable dataclass) for TTL and HMAC checks.  This means an attacker who
        # mutates ttl_sec or issued_at on the holder-visible object cannot bypass expiry:
        # we always check clock against _issued_at / _issued_ttl, not the mutable fields.
        orig_ttl = self._issued_ttl.get(t_id, t_ttl)
        orig_at = self._issued_at.get(t_id, t_issued)
        orig_quota = self._issued_quota.get(t_id, t_quota)
        # FAIL CLOSED, never raise (see the docstring's OUTCOME PRESERVATION paragraph): `_sign`
        # reads `scope_kind.value` and json-dumps the committed fields, and `compare_digest`
        # demands str/bytes — a holder who mutated any of them turns this into an exception on a
        # path that must return a verdict. Refuse such a token as `token_malformed`: authenticity
        # is UNDECIDABLE for it, which is not the same fact as a computed signature that did not
        # match, so it does not borrow `signature_invalid`'s label.
        try:
            expected = self._sign(t_id, t_episode, t_scope, t_action, t_args,
                                  quota=orig_quota, ttl_sec=orig_ttl, issued_at=orig_at,
                                  agent_id=t_agent, scope_kind=t_kind)
            authentic = secrets.compare_digest(expected, t_sig)
        except Exception:
            return "token_malformed"
        if not authentic:
            return "signature_invalid"
        # TAMPER BAND, and it sits here on purpose. An upward mutation of the advisory quota
        # field is a tamper signal of the same family as a bad signature (the HMAC commits the AS-ISSUED
        # quota, not this mutable field, so inflating it does not break the signature and this is the only
        # check that sees it). It was originally LAST, after ttl/exhaustion; moving it merely ahead of
        # exhaustion was NOT enough — two model families independently constructed the residue: inflate
        # the quota on a token that is ALSO expired (or spent at the wrong scope) and the benign
        # `ttl_expired` / `scope_mismatch` label won, so the escalation attempt was never recorded. The
        # rule that generalises: a cause an ATTACKER produces must outrank one that ordinary operation
        # produces, or the ordering itself becomes the masking channel.
        if t_quota > orig_quota:
            return "quota_inflation_tamper"
        if t_scope != scope:
            return "scope_mismatch"
        # scope-KIND binding (decay audit, semantic drift): the spending SITE declares which MEANING of
        # `scope` it expects (RESOURCE pattern vs CAPABILITY tool-name). A token of the other kind is
        # refused, so a tool-name-scoped token (policy NOT applied to it) can never be spent where a
        # resource-scoped token is expected. The kind is committed in the HMAC, is materialised once,
        # and is exact-type gated to ScopeKind, so a lying comparator is refused as
        # `token_type_invalid` before this line.
        # The old note here said this compare was "safe even if ever deserialized to a raw str". That
        # is now MISLEADING rather than reassuring: a raw `str` never reaches this line at all — the
        # exact-type gate refuses it as `token_type_invalid` — so this compare only ever sees a real
        # ScopeKind. Deserializing to a raw str is now a REFUSAL, not a tolerated case.
        if t_kind != expected_kind:
            return "scope_kind_mismatch"
        # episode-binding (external-threat #5: cross-episode/cross-audience token replay). The token's
        # HMAC commits its issuing episode_id; if the SPENDING context declares an episode, it must match,
        # so a token minted for episode A cannot be spent in episode B even if its id leaks across the
        # boundary. None = caller did not declare an episode (same-context spend) -> no cross-check.
        if episode_id is not None and t_episode != episode_id:
            return "episode_mismatch"
        # principal-binding (cross-PRINCIPAL token replay, audit C1): the token's HMAC also commits the
        # agent_id it was minted for; if the SPENDING context declares an agent, it must match, so a token
        # minted for agent A cannot be spent by agent B even if A's token_id leaks. None = caller did not
        # declare a principal (same pattern as episode_id) -> no cross-check.
        if agent_id is not None and t_agent != agent_id:
            return "agent_mismatch"
        # action-binding: a bound token authorizes ONLY the matching action/args.
        if t_action and action != t_action:
            return "action_mismatch"
        if t_args and args_digest != t_args:
            return "args_digest_mismatch"
        if self._clock.now() - orig_at >= orig_ttl:
            return "ttl_expired"
        # Enforce against the AUTHORITATIVE remaining shadow, not the mutable quota field: a holder who
        # resets the advisory quota back to the ceiling cannot replenish a spent capability. (The
        # upward-mutation tamper half of the old combined comment here now lives with the other TAMPER
        # checks above, so a benign lifecycle failure cannot mask it.)
        if self._remaining.get(t_id, 0) <= 0:
            return "quota_exhausted"
        return None

    def _valid_unlocked(self, token: ExecutionToken | None, scope: str,
                        action: str = "", args_digest: str = "", episode_id: str | None = None,
                        agent_id: str | None = None,
                        expected_kind: ScopeKind = ScopeKind.RESOURCE) -> bool:
        return self._invalid_reason(token, scope, action, args_digest, episode_id, agent_id, expected_kind) is None

    def validate(self, token_id: str, scope: str, action: str = "", args_digest: str = "",
                 episode_id: str | None = None, agent_id: str | None = None,
                 expected_kind: ScopeKind = ScopeKind.RESOURCE) -> bool:
        with self._lock:
            return self._valid_unlocked(self._tokens.get(token_id), scope, action, args_digest,
                                        episode_id, agent_id, expected_kind)

    def consume(self, token_id: str, scope: str, amount: int = 1,
                action: str = "", args_digest: str = "", episode_id: str | None = None,
                agent_id: str | None = None,
                kill_check: Callable[[], bool] | None = None,
                expected_kind: ScopeKind = ScopeKind.RESOURCE) -> bool:
        """Validate and atomically deduct quota. Returns False if invalid/exhausted.

        If the token is action-bound, `action`/`args_digest` must match or it is refused. If `episode_id`
        / `agent_id` is given, it must match the token's committed issuing episode / principal (anti
        cross-episode and cross-principal replay).

        `kill_check`, when supplied, is evaluated UNDER the token lock immediately before the quota
        deduct and must return True iff a kill (FREEZE/QUOTA_ZERO/...) is active; if it reports a kill the
        spend is refused. This closes the kill<->spend TOCTOU (audit C2): the kill flags are read and the
        quota is decremented inside ONE critical section, so a spend can no longer complete after the
        flags were set but before the deduct. A `kill_check` that itself raises fails CLOSED (refused).
        When no per-call `kill_check` is passed, the authority falls back to the one BOUND at construction
        (a Kernel binds its own `_kill_active`), so a direct `TokenAuthority.consume(...)` and the
        `check_caveats(..., consume=True)` macaroon path both fail CLOSED under kill BY DEFAULT on a
        kernel-bound authority (REDTEAM #9 exported-API residual). A standalone authority with neither a
        per-call nor a bound kill_check has no kill state to consult and stays fail-open."""
        # The bare-bool return is the DOCUMENTED contract and is deliberately unchanged; the private
        # tuple form exists only so the kernel can audit the cause.
        return self._consume_with_reason(token_id, scope, amount, action, args_digest, episode_id,
                                         agent_id, kill_check, expected_kind)[0]

    def _consume_with_reason(self, token_id: str, scope: str, amount: int = 1,
                             action: str = "", args_digest: str = "", episode_id: str | None = None,
                             agent_id: str | None = None,
                             kill_check: Callable[[], bool] | None = None,
                             expected_kind: ScopeKind = ScopeKind.RESOURCE) -> tuple[bool, str | None]:
        with self._lock:
            token = self._tokens.get(token_id)
            if type(self)._valid_unlocked is not TokenAuthority._valid_unlocked:
                # A subclass overrode the DECISION method: its verdict wins and we do NOT relabel it.
                if not self._valid_unlocked(token, scope, action, args_digest, episode_id, agent_id,
                                            expected_kind):
                    return False, None
            else:
                reason = self._invalid_reason(token, scope, action, args_digest, episode_id, agent_id,
                                              expected_kind)
                if reason is not None:
                    return False, reason
            assert token is not None
            # Atomic kill re-check, INSIDE the token lock and immediately before the deduct: a FREEZE that
            # lands after the kernel's pre-check but before this point still wins. Fail closed on error.
            # A per-call kill_check OVERRIDES the bound one (the Kernel's own consume passes
            # self._kill_active explicitly — unchanged path); otherwise fall back to the construction-bound
            # kill_check so the EXPORTED spend paths fail closed by default (see __init__).
            effective_kill_check = kill_check if kill_check is not None else self._bound_kill_check
            if effective_kill_check is not None:
                try:
                    if effective_kill_check():
                        return False, "kill_active"
                except Exception:
                    return False, "kill_check_error"
            # INTEGER-AMOUNT CHOKEPOINT (bugs.log #8). `amount` is a quota COUNT typed `int`, but a FINITE
            # non-integer NUMERIC (float `0.5`, Decimal, Fraction) defeats the `amount <= 0 or remaining <
            # amount` predicate below and fractionally deducts, so a quota=2 token completes 4 spends
            # (probe-grounded), a count-ceiling bypass (`0.01` -> 100x), and drifts this `dict[str, int]`
            # `_remaining` shadow off int. (A `bool` amount does neither — `True` deducts exactly 1, `False`
            # dies on `amount <= 0` — but is still refused below as a non-`int` type because a boolean is not
            # a count.) Kernel.consume guards its OWN syscall with a diagnostic audit
            # reason, but the deduct is ALSO reached WITHOUT the kernel — by check_caveats() (the exported
            # macaroon/A2A commit path, grounded) and any direct TokenAuthority.consume() caller — so the
            # contract must be enforced HERE, at the one chokepoint every spend funnels through
            # ([[fix-at-chokepoint-not-surface]]). Reject any non-`int` (exact type: no numeric-TYPE trust,
            # so bool/float/Decimal/Fraction/numpy/int-subclasses all fail closed) BEFORE the deduct. This
            # also rejects a non-finite amount (NaN/inf are not int), closing the same-class hole on the
            # macaroon path that the kernel-only non-finite guard left; the kernel's spend syscall still
            # rejects non-finite FIRST (with its specific `amount_non_finite` audit reason), so this layer
            # never changes that path's outcome. A huge Python int stays a valid finite integer and is
            # correctly refused just below by `remaining < amount`.
            if type(amount) is not int:
                return False, "amount_not_integer"
            # a non-positive amount must never INCREASE quota (consume(-10) would amplify it). Deduct
            # from the authoritative remaining shadow; keep the advisory token.quota in sync for reads.
            remaining = self._remaining.get(token_id, 0)
            if amount <= 0:
                return False, "amount_non_positive"
            if remaining < amount:
                return False, "insufficient_quota"
            self._remaining[token_id] = remaining - amount
            token.quota = self._remaining[token_id]
            return True, None

    def revoke_all(self) -> None:
        """Invalidate every outstanding token (kill-switch QUOTA_ZERO)."""
        with self._lock:
            self._revoked = True
            # Purge immutable shadow maps so revoked tokens can't be re-verified
            # if restore() is called and an attacker retains a token reference.
            self._issued_quota.clear()
            self._issued_ttl.clear()
            self._issued_at.clear()
            self._tokens.clear()
            # `_issued_episode` is deliberately NOT cleared. The purge above exists so a revoked token
            # cannot be re-VERIFIED; attribution is not a verification input (no authorization
            # predicate reads it), so clearing it would buy nothing and would cost the forensics of
            # exactly the moment they matter most: every post-revoke denial (`authority_revoked`,
            # `kill_active`) would go out UNATTRIBUTED. Stated precisely, because an earlier draft of
            # this comment overstated the cost and a verify leg caught it: clearing would NOT reopen
            # the caller-supplied read — the accessor would still exist and return `None`, which the
            # kernel resolves to `""` — so the loss is the episode itself, not a fall back to a
            # forgeable value. Retention parity with `_remaining`, which this method already leaves
            # populated; both therefore grow with the number of tokens ever minted.

    def restore(self) -> None:
        with self._lock:
            self._revoked = False

    def remaining_quota(self, token_id: str) -> int:
        with self._lock:
            # LIVENESS GATE (preserves the pre-existing contract): a token ABSENT from `_tokens` — never
            # issued, or purged by `revoke_all()` (QUOTA_ZERO), which clears `_tokens` but not `_remaining`
            # — reports 0, exactly as the old `_tokens.get(token_id)`-based accessor did. We do NOT read
            # `_remaining` unconditionally because its keys currently outlive `_tokens` across a revoke: the
            # existing design leaves `_remaining` populated after `revoke_all()`, its safety resting on
            # `_remaining` being unreachable once `_tokens` is empty (test_kernel_containment_regression).
            # This gate upholds exactly that unreachability, so a revoked token can't leak its stale
            # pre-revoke book value (the no-gate mutant, pinned failing by
            # `test_s3b_remaining_quota_reports_zero_for_a_revoked_token`). (A future hygiene option is to
            # clear `_remaining` in `revoke_all` too, after which the gate would be redundant — logged, not
            # done here: it touches the kill path and is a separate concern from this introspection read.)
            if token_id not in self._tokens:
                return 0
            # For a LIVE token, report the AUTHORITATIVE `_remaining` shadow — the same source `consume`
            # deducts from and `_valid_unlocked` bounds the budget on — NOT the advisory, holder-mutable
            # `token.quota` field. This is a CONSISTENCY / single-source-of-truth alignment (the same design
            # `_valid_unlocked` already applies: it reads the as-issued / `_remaining` shadows, not the
            # mutable token fields, for TTL and the budget bound), NOT a security boundary: an in-process
            # holder that can mutate `token.quota` can reach `_remaining` directly, and enforcement is
            # `_remaining`-bounded regardless, so this accessor divergence only affects the READ. `token.quota`
            # and `_remaining` are set EQUAL at mint and re-synced on every successful consume (failed spends
            # and TTL-expiry touch neither), so a live, NON-MUTATING holder reports an identical value
            # before/after this change — a no-op for honest callers. It matters only when a caller mutated
            # `token.quota` out of sync with the ledger: the old accessor then reported the mutated field (a
            # still-valid reset-to-ceiling over-reported; a deflated field under-reported), the new one
            # reports the authoritative book.
            # HONEST SCOPE: `_remaining` is the BOOK ledger, NOT a "spendable RIGHT NOW" oracle — for a LIVE
            # token it ignores every `_valid_unlocked`/kill refusal (TTL-expiry, the above-ceiling tripwire,
            # an active FREEZE/kill_check, and any scope/action/episode/agent/kind or signature mismatch), so
            # a token `consume` would refuse can still report book `> 0`; and on a non-spendable + DEFLATED
            # token the new read can read HIGHER than the old (probe-grounded, deep-pass #21). The accessor
            # aligns LIVE tokens with the spend ledger while masking revoked/absent tokens to 0 — it is not a
            # full per-call admissibility check. The `.get(..., 0)` default is unreachable here (mint sets
            # `_remaining[id]` under the same lock as `_tokens[id]` and nothing deletes from `_remaining`);
            # 0 is the fail-closed value should that invariant ever break.
            return self._remaining.get(token_id, 0)

    def attribution_episode(self, token_id: str) -> str | None:
        """The AS-ISSUED episode committed for ``token_id``, or ``None`` if this authority never
        issued it. AUDIT ATTRIBUTION ONLY — no authorization predicate reads this.

        ``None`` (unknown) and ``""`` (a token genuinely minted with an empty ``episode_id``, which
        ``issue``/``authorize`` accept without complaint) are DISTINCT return values on purpose, and
        that distinction is the whole point of the signature. A caller that collapses them — e.g.
        `if not ep: fall back to the caller's token` — reopens the forgery this shadow exists to
        close for BOTH an empty-episode mint AND a never-issued token_id, because in both cases the
        attacker's value wins the fallback. Three independent model families constructed exactly that
        bypass against an earlier draft of this change; the ``None`` sentinel is what makes
        "the authority has no commitment" expressible instead of guessable.

        Retained across ``revoke_all()`` (see the comment there), so a post-revoke denial is still
        attributable. PUBLIC, and the reason is stated exactly rather than by a borrowed precedent: a
        first draft justified it as "the same reason ``Kernel.remaining_quota`` is public — so a
        caller need not reach through ``.tokens``", which a verify leg correctly killed, because
        there is no ``Kernel.attribution_episode`` wrapper and the kernel does reach the authority for
        it. The real reason is narrower — it is a read-only accessor over data the authority already
        committed, and it is NOT a security boundary either way: an in-process caller holding this
        authority can read ``_issued_episode`` directly regardless, so public-vs-private here is API
        hygiene, not defence.
        """
        with self._lock:
            return self._issued_episode.get(token_id)

    def _sign(
        self,
        token_id: str,
        episode_id: str,
        scope: str,
        action: str = "",
        args_digest: str = "",
        quota: int = 0,
        ttl_sec: int = 0,
        issued_at: float = 0.0,
        agent_id: str = "",
        scope_kind: ScopeKind = ScopeKind.RESOURCE,
    ) -> str:
        """HMAC-SHA256 over all security-relevant token fields.

        quota, ttl_sec, and issued_at are included so that any in-memory mutation
        of those fields (quota escalation, TTL extension) is detected by validate().
        agent_id binds the PRINCIPAL the token was minted for (anti cross-principal replay, C1).
        The fields are joined via JSON (sorted keys) to eliminate ambiguity from
        colon-separated concatenation when field values themselves contain colons.

        agent_id is only added to the signed body when NON-EMPTY, so a scope-only token with no
        declared principal (and every previously-persisted signature, which predates this field)
        signs byte-identically to before — the wire format stays stable while real principals get bound.
        """
        import json as _json
        payload = {
            "token_id": token_id,
            "episode_id": episode_id,
            "scope": scope,
            "action": action,
            "args_digest": args_digest,
            "quota": quota,
            "ttl_sec": ttl_sec,
            "issued_at": issued_at,
        }
        if agent_id:
            payload["agent_id"] = agent_id
        # scope_kind is added ONLY when non-default (CAPABILITY) so RESOURCE tokens — the overwhelming
        # majority, and every signature minted before this field existed — sign byte-identically to before.
        # A CAPABILITY token gets a DISTINCT body, so its signature can never be replayed at a RESOURCE site.
        if scope_kind is not ScopeKind.RESOURCE:
            payload["scope_kind"] = scope_kind.value
        body = _json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hmac.new(self._secret, body.encode(), hashlib.sha256).hexdigest()
