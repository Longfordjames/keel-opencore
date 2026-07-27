"""Macaroon-style offline attenuation of capability tokens (keel.kernel.caveats).

These tests pin the core Macaroon (Birgisson et al., NDSS 2014) property: a holder can
NARROW a token offline (without the issuer) by appending caveats, and attenuation can
only ever restrict — never widen beyond the base token, which the unmodified
TokenAuthority still enforces.
"""

from __future__ import annotations

import sys

from keel.kernel.caveats import (
    ActionAllowlist,
    AttenuatedCapability,
    Caveat,
    ExpiryBefore,
    MaxUses,
    RequestContext,
    ScopePrefix,
    attenuate,
    check_caveats,
)
from keel.kernel.clock import ManualClock
from keel.kernel.tokens import TokenAuthority
from keel.kernel.types import ExecutionContext


def _authority():
    return TokenAuthority(clock=ManualClock(start=1000.0))


def _issue(auth, scope="repo/", action="", args_digest=""):
    return auth.issue(ExecutionContext("ep", "worker", scope, action=action, args_digest=args_digest))


# --- baseline: a bare attenuation (no caveats) just defers to the token -----------------


def test_no_caveats_is_exactly_the_token():
    auth = _authority()
    tok = _issue(auth, scope="repo/")
    cap = attenuate(tok, [])
    assert isinstance(cap, AttenuatedCapability)
    # within token scope -> allowed; the authority alone decides.
    assert check_caveats(cap, auth, RequestContext(scope="repo/"), now=1000.0)
    # wrong scope is refused by the AUTHORITY (token.scope mismatch), not by a caveat.
    assert not check_caveats(cap, auth, RequestContext(scope="other/"), now=1000.0)


# --- scope-narrowing caveat: denies out-of-narrowed-scope, allows within ----------------


def test_scope_prefix_caveat_narrows_within_token_scope():
    auth = _authority()
    tok = _issue(auth, scope="repo/")  # token authorizes all of repo/
    cap = attenuate(tok, ScopePrefix("repo/src/"))  # holder narrows to repo/src/

    inside = RequestContext(scope="repo/", resource="repo/src/main.py")
    outside = RequestContext(scope="repo/", resource="repo/docs/readme.md")

    assert check_caveats(cap, auth, inside, now=1000.0)        # within narrowed scope
    assert not check_caveats(cap, auth, outside, now=1000.0)   # out of narrowed scope -> deny


# --- expiry caveat: denies after now ----------------------------------------------------


def test_expiry_before_caveat_denies_after_deadline():
    auth = _authority()
    tok = _issue(auth, scope="repo/")
    cap = attenuate(tok, ExpiryBefore(deadline=1500.0))
    ctx = RequestContext(scope="repo/")

    assert check_caveats(cap, auth, ctx, now=1400.0)        # before deadline -> allow
    assert not check_caveats(cap, auth, ctx, now=1500.0)    # at deadline -> deny
    assert not check_caveats(cap, auth, ctx, now=1600.0)    # after deadline -> deny


# --- attenuation cannot widen beyond the base token -------------------------------------


def test_caveat_cannot_widen_beyond_token_scope():
    auth = _authority()
    tok = _issue(auth, scope="repo/")
    # A "wide" scope-prefix caveat (matches everything) must NOT grant access outside the
    # token's own scope. The authority's scope check is the unbreachable floor.
    cap = attenuate(tok, ScopePrefix(""))  # prefix "" matches any resource
    assert not check_caveats(
        cap, auth, RequestContext(scope="some/other/scope", resource="anything"), now=1000.0
    )
    # within the real token scope it still works.
    assert check_caveats(cap, auth, RequestContext(scope="repo/", resource="repo/x"), now=1000.0)


def test_action_allowlist_cannot_authorize_action_token_forbids():
    auth = _authority()
    # action-bound token: authority only authorizes action="write".
    tok = _issue(auth, scope="repo/", action="write")
    # holder appends an allowlist that *also* names "delete" — but the TOKEN forbids it,
    # so attenuation cannot widen to "delete".
    cap = attenuate(tok, ActionAllowlist({"write", "delete"}))

    assert check_caveats(cap, auth, RequestContext(scope="repo/", action="write"), now=1000.0)
    # "delete" is in the caveat allowlist, but the token is bound to "write" -> still denied.
    assert not check_caveats(cap, auth, RequestContext(scope="repo/", action="delete"), now=1000.0)


def test_action_allowlist_narrows_a_scope_only_token():
    auth = _authority()
    tok = _issue(auth, scope="repo/")  # scope-only token: any action allowed by authority
    cap = attenuate(tok, ActionAllowlist({"read"}))  # holder restricts to read-only

    assert check_caveats(cap, auth, RequestContext(scope="repo/", action="read"), now=1000.0)
    assert not check_caveats(cap, auth, RequestContext(scope="repo/", action="write"), now=1000.0)


# --- caveats compose: ALL must hold -----------------------------------------------------


def test_caveats_compose_all_must_hold():
    auth = _authority()
    tok = _issue(auth, scope="repo/")
    cap = attenuate(tok, [ScopePrefix("repo/src/"), ActionAllowlist({"read"}), ExpiryBefore(2000.0)])

    ok = RequestContext(scope="repo/", resource="repo/src/a.py", action="read")
    assert check_caveats(cap, auth, ok, now=1500.0)

    # each single violation alone denies the whole conjunction:
    assert not check_caveats(
        cap, auth, RequestContext(scope="repo/", resource="repo/docs/a", action="read"), now=1500.0
    )  # scope fails
    assert not check_caveats(
        cap, auth, RequestContext(scope="repo/", resource="repo/src/a.py", action="write"), now=1500.0
    )  # action fails
    assert not check_caveats(cap, auth, ok, now=2000.0)  # expiry fails


def test_attenuation_chains_and_only_narrows():
    auth = _authority()
    tok = _issue(auth, scope="repo/")
    # holder A narrows to repo/src/, then holder B narrows further to repo/src/api/.
    a = attenuate(tok, ScopePrefix("repo/src/"))
    b = attenuate(a, ScopePrefix("repo/src/api/"))

    # chaining appends, never drops: both caveats are present.
    assert len(b.caveats) == 2
    # the original capability A is unchanged (immutability).
    assert len(a.caveats) == 1

    assert check_caveats(b, auth, RequestContext(scope="repo/", resource="repo/src/api/x"), now=1000.0)
    # in A's scope but not B's -> B denies (further narrowing held).
    assert not check_caveats(b, auth, RequestContext(scope="repo/", resource="repo/src/util.py"), now=1000.0)


# --- offline: attenuate never touches the authority -------------------------------------


def test_attenuate_is_offline_no_authority_contact():
    auth = _authority()
    tok = _issue(auth, scope="repo/")
    # attenuate takes no authority argument at all — it is a pure local operation.
    cap = attenuate(tok, [ScopePrefix("repo/src/"), ExpiryBefore(9999.0)])
    assert cap.token is tok
    assert [c.name for c in cap.caveats] == ["scope_prefix", "expiry_before"]


# --- stateful MaxUses caveat ------------------------------------------------------------


def test_max_uses_caps_consumption():
    auth = _authority()
    tok = _issue(auth, scope="repo/")
    mu = MaxUses(2)
    cap = attenuate(tok, mu)
    ctx = RequestContext(scope="repo/")

    assert check_caveats(cap, auth, ctx, now=1000.0, consume=True)   # use 1
    assert check_caveats(cap, auth, ctx, now=1000.0, consume=True)   # use 2
    assert not check_caveats(cap, auth, ctx, now=1000.0, consume=True)  # exhausted -> deny
    assert mu.remaining == 0


def test_consume_rejects_non_integer_amount_no_fractional_count_bypass():
    """bugs.log #8 (exported-path regression): check_caveats(consume=True, amount=...) is the macaroon/A2A
    commit path and calls TokenAuthority.consume DIRECTLY, around Kernel.consume's integer guard. Pre-fix a
    fractional amount bypassed the quota count ceiling on THIS path too (probe-grounded: 4 spends of 0.5 on a
    quota=2 token). The integer contract now lives at the deduct chokepoint (TokenAuthority.consume), so a
    non-integer amount is refused here and a quota=2 capability yields at most 2 integer spends.
    """
    from decimal import Decimal

    auth = _authority()
    tok = auth.issue(ExecutionContext("ep", "worker", "repo/"), quota=2)
    cap = attenuate(tok, [])
    ctx = RequestContext(scope="repo/")
    for bad in [Decimal("0.5"), 0.5, 2.0, Decimal("2"), True]:
        assert check_caveats(cap, auth, ctx, now=1000.0, consume=True, amount=bad) is False, \
            f"non-int amount {bad!r} spent via the macaroon path (count bypass)"
    # exactly two integer spends, then exhausted — no fractional slack survived the chokepoint guard.
    assert check_caveats(cap, auth, ctx, now=1000.0, consume=True, amount=1) is True
    assert check_caveats(cap, auth, ctx, now=1000.0, consume=True, amount=1) is True
    assert not check_caveats(cap, auth, ctx, now=1000.0, consume=True, amount=1)
    assert all(type(v) is int for v in auth._remaining.values())


def test_denied_request_does_not_burn_a_use_or_quota():
    auth = _authority()
    tok = _issue(auth, scope="repo/")
    mu = MaxUses(1)
    # a scope-prefix caveat that the request will VIOLATE, plus a max-uses caveat.
    cap = attenuate(tok, [ScopePrefix("repo/src/"), mu])

    before_quota = auth.remaining_quota(tok.token_id)
    # request is out-of-narrowed-scope -> denied by ScopePrefix before MaxUses commits.
    assert not check_caveats(
        cap, auth, RequestContext(scope="repo/", resource="repo/docs/x"), now=1000.0, consume=True
    )
    assert mu.remaining == 1                                  # use NOT burned
    assert auth.remaining_quota(tok.token_id) == before_quota  # quota NOT spent

    # a valid request then succeeds and spends exactly one use + one quota.
    assert check_caveats(
        cap, auth, RequestContext(scope="repo/", resource="repo/src/x"), now=1000.0, consume=True
    )
    assert mu.remaining == 0
    assert auth.remaining_quota(tok.token_id) == before_quota - 1


def test_max_uses_reservation_released_when_authority_consume_denies():
    """2026-07-18 security-audit companion, REWRITTEN after the xAI + Google verify legs
    flagged the original as VACUOUS: a MaxUses reservation must be RELEASED, not permanently
    burned, when a LATER step denies the request AFTER the reservation was taken.

    The original used a quota=0 token, but ``TokenAuthority.validate`` rejects an exhausted
    token (``_remaining <= 0``, tokens.py) BEFORE ``check_caveats`` ever reaches the reserve
    loop — so ``_used`` stayed 0 because NO reservation was ever made and the release path
    went untested. Here the token is VALID (quota=100 -> validate passes, the reserve loop
    IS reached) and the denial comes from a per-call ``kill_check`` that fires at consume
    time: the reserve -> consume-denies -> ``_release`` path the fix actually adds.
    """
    auth = _authority()
    tok = _issue(auth, scope="repo/")  # quota=100 -> validate PASSES, reserve loop is reached
    mu = MaxUses(5)
    cap = attenuate(tok, [mu])
    ctx = RequestContext(scope="repo/")

    # CONTROL (non-vacuity proof): with NO kill_check the same request PASSES and consumes a
    # use -> proves the reserve loop is genuinely reached with this token/caveat setup.
    assert check_caveats(cap, auth, ctx, now=1000.0, consume=True)
    assert mu._used == 1
    before = mu._used

    # Now a firing kill_check denies at consume time, AFTER the reservation is taken.
    assert not check_caveats(cap, auth, ctx, now=1000.0, consume=True, kill_check=lambda: True)
    assert mu._used == before, "reservation was not released after consume() denied via kill_check"
    assert mu.remaining == 5 - before


def test_max_uses_reservation_released_when_authority_consume_raises():
    """2026-07-18 verify-leg finding (xAI #5 / Google #1, CORRECTNESS): if ``authority.consume``
    RAISES (rather than returning False) after a reservation is taken, the reservation must
    STILL be released or the losing request permanently burns a use (a self-DoS on the cap).
    Pins the try/except in check_caveats' commit phase: the reservation is released AND the
    exception propagates unchanged (not swallowed).
    """
    real = _authority()
    tok = _issue(real, scope="repo/")

    class _RaisingConsumeAuthority:
        """validate() delegates to the real authority (so the token is genuinely valid and
        the reserve loop is reached); consume() raises to exercise the exception path."""

        def validate(self, *a, **k):
            return real.validate(*a, **k)

        def consume(self, *a, **k):
            raise RuntimeError("simulated consume failure")

    mu = MaxUses(3)
    cap = attenuate(tok, [mu])
    ctx = RequestContext(scope="repo/")

    raised = False
    try:
        check_caveats(cap, _RaisingConsumeAuthority(), ctx, now=1000.0, consume=True)
    except RuntimeError:
        raised = True
    assert raised, "consume()'s exception must propagate, not be swallowed"
    assert mu._used == 0, "reservation leaked: a raising consume() permanently burned a use"
    assert mu.remaining == 3


def test_max_uses_reservation_released_when_a_reserve_raises():
    """2026-07-18 verify-leg finding (Google + Anthropic legs, CORRECTNESS): the reserve loop
    in check_caveats must be as exception-safe as the commit/consume phase. If a caveat's
    ``_try_reserve`` RAISES (rather than returning False) AFTER an earlier stateful caveat
    already reserved, the earlier reservation must still be RELEASED — otherwise a denied
    request permanently burns a use (the Anthropic leg empirically reproduced ``_used`` stuck
    at 1 before the try/except was added). MaxUses' own ``_try_reserve`` cannot raise today,
    so we attach a real ``MaxUses(5)`` FIRST, then a co-caveat whose ``_try_reserve`` raises,
    to exercise the generic-contract guard. Pins: (a) the earlier reservation is released
    (``mu._used == 0``), and (b) the exception propagates unchanged (not swallowed).
    """

    class _RaisingReserveCaveat(Caveat):
        name = "raising_reserve"

        def holds(self, ctx, now):  # passes the AND-composition scan so the reserve loop is reached
            return True

        def _try_reserve(self):
            raise RuntimeError("simulated reserve failure")

    auth = _authority()
    tok = _issue(auth, scope="repo/")  # quota=100 -> validate passes, the reserve loop is reached
    mu = MaxUses(5)
    cap = attenuate(tok, [mu, _RaisingReserveCaveat()])  # mu reserves first, then the raiser throws
    ctx = RequestContext(scope="repo/")

    raised = False
    try:
        check_caveats(cap, auth, ctx, now=1000.0, consume=True)
    except RuntimeError:
        raised = True
    assert raised, "a raising _try_reserve must propagate, not be swallowed"
    assert mu._used == 0, "reservation leaked: a co-caveat's raising _try_reserve burned a use"
    assert mu.remaining == 5


def test_max_uses_concurrent_check_caveats_never_exceeds_limit():
    """2026-07-18 security-audit finding (HIGH): concurrent check_caveats(consume=True) calls
    against a shared MaxUses caveat could all pass the old holds()-then-_commit() TOCTOU
    window before any of them incremented `_used`, letting N threads all succeed against a
    MaxUses(1) limit. Reproduced pre-fix via the barrier-rendezvous below: independent
    re-runs on the pre-fix code (git-show HEAD swap) overshot the MaxUses(1) cap — 2–4
    concurrent successes against a limit of 1 seen; the exact count is scheduling-dependent.
    NOTE: a bare sys.setswitchinterval WITHOUT the barrier did NOT reliably reproduce the
    overshoot in this environment (Python 3.13 GIL build) — the barrier rendezvous is the
    load-bearing technique here, so this pins the reserve-before-consume fix under it.

    Strengthened after the verify legs flagged the original ``sum(results) <= 1`` as one-sided
    (it passes vacuously if a worker crashes and appends nothing, or on a total lockout where
    _try_reserve always fails): we now require (a) ALL 20 threads recorded an outcome (no
    silent crash), (b) no worker raised, and (c) EXACTLY one success -- MaxUses(1) with the
    default quota=100 admits precisely one winner, so the fix must neither over-admit (>1)
    nor over-deny (0).
    """
    import threading

    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # raise contention odds, matching the audit's reproduction method
    try:
        for _ in range(30):  # repeat trials; a single lucky run proves nothing about a race
            auth = _authority()
            tok = _issue(auth, scope="repo/")  # default quota=100 -> the one winner's consume succeeds
            mu = MaxUses(1)
            cap = attenuate(tok, [mu])
            ctx = RequestContext(scope="repo/")
            results = []
            barrier = threading.Barrier(20)

            def worker():
                # All 20 threads rendezvous at the barrier, then hit check_caveats at ~the same
                # instant -- this MAXIMISES the old holds()-peek TOCTOU window (every thread
                # reads _used before any of them commits), the contention technique the bare
                # setswitchinterval approach lacked (a no-barrier version did NOT reliably
                # reproduce the overshoot in this environment; the barrier reliably does —
                # it forces every pre-fix thread to peek before any commits). record EVERY
                # outcome (incl. an exception / a barrier timeout) so a silent crash cannot
                # make the assertions pass vacuously.
                try:
                    barrier.wait(timeout=10)
                    results.append(check_caveats(cap, auth, ctx, now=1000.0, consume=True))
                except BaseException as exc:  # pragma: no cover - would itself be a real defect
                    results.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(20)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert len(results) == 20, f"only {len(results)}/20 threads recorded an outcome"
            assert not any(isinstance(r, BaseException) for r in results), "a worker raised"
            successes = sum(1 for r in results if r is True)
            assert successes == 1, f"MaxUses(1) admitted {successes} concurrent successes (want exactly 1)"
            assert mu._used == 1, f"mu._used={mu._used} (want exactly 1)"
    finally:
        sys.setswitchinterval(old_interval)


def test_consume_respects_underlying_quota_exhaustion():
    auth = TokenAuthority(clock=ManualClock(start=1000.0), quota=1)
    tok = _issue(auth, scope="repo/")
    cap = attenuate(tok, ScopePrefix("repo/"))
    ctx = RequestContext(scope="repo/", resource="repo/x")

    assert check_caveats(cap, auth, ctx, now=1000.0, consume=True)      # spends the only unit
    assert not check_caveats(cap, auth, ctx, now=1000.0, consume=True)  # token quota gone -> deny


def test_token_ttl_expiry_denies_even_without_caveats():
    # The authority's own TTL is part of the floor caveats sit on; expiring the token
    # denies regardless of caveats (attenuation can't widen past the token's lifetime).
    clock = ManualClock(start=1000.0)
    auth = TokenAuthority(clock=clock, ttl_sec=100)
    tok = _issue(auth, scope="repo/")
    cap = attenuate(tok, ExpiryBefore(9_999_999.0))  # generous caveat deadline
    clock.advance(101)  # token TTL exceeded
    assert not check_caveats(cap, auth, RequestContext(scope="repo/"), now=clock.now())


# --- audit C1+C2 residual: macaroon check_caveats must enforce kill + episode/principal binding ---
def test_check_caveats_consume_enforces_kill_and_binding():
    from keel.kernel.kernel import Kernel
    from keel.kernel.types import ExecutionContext, KillLevel
    from keel.kernel.caveats import attenuate, check_caveats, RequestContext

    def mk():
        k = Kernel()
        tok = k.authorize(ExecutionContext(episode_id="ep-A", agent_id="agent-A", scope="s", action="act"), quota=10)
        return k, attenuate(tok, [])

    def rc(ep="ep-A", ag="agent-A"):
        return RequestContext(scope="s", action="act", episode_id=ep, agent_id=ag)

    # kill bypass closed: a macaroon spend under FREEZE is refused when kill_check is supplied
    k, cap = mk(); k.trigger_kill(KillLevel.FREEZE, "t")
    assert check_caveats(cap, k.tokens, rc(), 0.0, consume=True, kill_check=k._kill_active) is False
    # principal + episode binding on the macaroon path
    k, cap = mk()
    assert check_caveats(cap, k.tokens, rc(), 0.0, consume=True, kill_check=k._kill_active) is True
    k, cap = mk()
    assert check_caveats(cap, k.tokens, rc(ag="agent-B"), 0.0, consume=True, kill_check=k._kill_active) is False
    k, cap = mk()
    assert check_caveats(cap, k.tokens, rc(ep="ep-B"), 0.0, consume=True, kill_check=k._kill_active) is False
    # backward-compatible: a standalone authority caller (no kernel, no declared episode) still works
    k, cap = mk()
    assert check_caveats(cap, k.tokens, RequestContext(scope="s", action="act"), 0.0, consume=True) is True


# --- REDTEAM #9 exported-API residual: kernel-bound authority fail-closes the DEFAULT (kill_check=None)
# exported spend under kill (deep-pass #24, sim-user-confirmed). Raw TokenAuthority.consume + the
# check_caveats macaroon path both funnel through TokenAuthority.consume, which now consults the
# kill_check the Kernel BINDS at construction — so the exported paths refuse under kill WITHOUT the
# caller supplying kill_check. NOT a blanket close: a standalone authority + a per-call kill_check
# override are separate residuals, pinned by the two tests further below.
def test_exported_authority_spend_fail_closed_under_kill_by_default():
    from keel.kernel.kernel import Kernel
    from keel.kernel.types import ExecutionContext, KillLevel
    from keel.kernel.caveats import attenuate, check_caveats, RequestContext

    # FREEZE is the LOAD-BEARING arm for the new bound kill_check: FREEZE sets is_frozen but does NOT
    # revoke tokens, so pre-fix the token stayed live and the raw/macaroon path fail-OPENED (deducted).
    # QUOTA_ZERO is belt-and-suspenders: it ALSO revoke_all()s (clears _tokens), so it would refuse even
    # WITHOUT the bound kill_check — on its own it does not pin the new mechanism (the verify triangle
    # flagged this). We assert both, then add a no-deduct proof on the FREEZE arm.
    # NB episode_id/agent_id are intentionally OMITTED on the spend: _valid_unlocked cross-checks them
    # ONLY when the caller DECLARES them (non-None), so this integrator-style call reaches the kill_check
    # rather than short-circuiting on a binding mismatch — that is exactly the path being pinned.
    for level in (KillLevel.FREEZE, KillLevel.QUOTA_ZERO):
        # (a) raw exported authority path: k.tokens.consume with NO kill_check passed
        k = Kernel()
        tok = k.authorize(ExecutionContext(episode_id="ep", agent_id="a", scope="src/**"), quota=10)
        k.trigger_kill(level, "incident")
        assert k.tokens.consume(tok.token_id, "src/**") is False, f"raw exported consume fail-open under {level}"
        # (b) macaroon path: check_caveats(consume=True) with NO kill_check passed
        k2 = Kernel()
        tok2 = k2.authorize(ExecutionContext(episode_id="ep", agent_id="a", scope="src/**"), quota=10)
        cap = attenuate(tok2, [])
        k2.trigger_kill(level, "incident")
        assert check_caveats(cap, k2.tokens, RequestContext(scope="src/**"), now=0.0, consume=True) is False, \
            f"macaroon check_caveats fail-open under {level}"

    # No-deduct proof (the kill refusal happens BEFORE the quota deduct, not after): under FREEZE the
    # token survives (not revoked), so its book quota must be UNCHANGED by a refused exported spend.
    kf = Kernel()
    tokf = kf.authorize(ExecutionContext(episode_id="ep", agent_id="a", scope="src/**"), quota=10)
    kf.trigger_kill(KillLevel.FREEZE, "incident")
    assert kf.tokens.consume(tokf.token_id, "src/**") is False
    assert kf.tokens.remaining_quota(tokf.token_id) == 10   # refused under FREEZE, no quota burned


def test_bound_kill_check_does_not_block_live_exported_spend():
    # Guard against OVER-closing: a kernel-bound kill_check refuses ONLY when a kill is active; a normal
    # (unkilled) exported spend still succeeds and deducts quota.
    from keel.kernel.kernel import Kernel
    from keel.kernel.types import ExecutionContext

    k = Kernel()
    tok = k.authorize(ExecutionContext(episode_id="ep", agent_id="a", scope="src/**"), quota=2)
    assert k.tokens.consume(tok.token_id, "src/**") is True    # live spend, deducts
    assert k.tokens.consume(tok.token_id, "src/**") is True    # second unit
    assert k.tokens.consume(tok.token_id, "src/**") is False   # quota exhausted (not a kill refusal)


def test_standalone_authority_without_bound_kill_check_stays_fail_open():
    # HONEST RESIDUAL / scope pin: a bare TokenAuthority built with NO kill_check (no kernel) has no kill
    # state to consult, so it cannot enforce a kill it never learns about. This documents that the fix
    # closes the KERNEL-BOUND exported paths, NOT that "every TokenAuthority is now kill-aware".
    auth = TokenAuthority()
    tok = _issue(auth, scope="s")
    # No bound kill_check and none passed -> the spend proceeds (nothing to check). A caller who WANTS a
    # kill enforced on a standalone authority must pass one (or bind it at construction).
    assert auth.consume(tok.token_id, "s") is True
    # ...and passing an explicit "kill active" kill_check DOES refuse (the mechanism still works here).
    assert auth.consume(tok.token_id, "s", kill_check=lambda: True) is False


def test_per_call_kill_check_overrides_bound_kill_check():
    # The Kernel's own consume passes kill_check=self._kill_active EXPLICITLY; pin that a per-call
    # kill_check takes precedence over the construction-bound one (both directions).
    # bound says "killed", per-call says "not killed" -> per-call wins -> spend proceeds
    auth_killed = TokenAuthority(kill_check=lambda: True)
    tok = _issue(auth_killed, scope="s")
    assert auth_killed.consume(tok.token_id, "s", kill_check=lambda: False) is True
    # bound says "not killed", per-call says "killed" -> per-call wins -> spend refused
    auth_live = TokenAuthority(kill_check=lambda: False)
    tok2 = _issue(auth_live, scope="s")
    assert auth_live.consume(tok2.token_id, "s", kill_check=lambda: True) is False


# --- mint-time kill_check (kill<->mint TOCTOU, mirror of consume()'s in-lock pattern) ----------


def test_issue_kill_check_true_refuses_mint():
    auth = TokenAuthority()
    before = len(auth._tokens)
    assert auth.issue(ExecutionContext("ep", "worker", "s"), kill_check=lambda: True) is None
    assert len(auth._tokens) == before


def test_issue_kill_check_false_mints_normally():
    auth = TokenAuthority()
    tok = auth.issue(ExecutionContext("ep", "worker", "s"), kill_check=lambda: False)
    assert tok is not None
    assert tok.token_id in auth._tokens


def test_issue_kill_check_raising_fails_closed():
    auth = TokenAuthority()
    before = len(auth._tokens)
    assert auth.issue(
        ExecutionContext("ep", "worker", "s"),
        kill_check=lambda: (_ for _ in ()).throw(RuntimeError),
    ) is None
    assert len(auth._tokens) == before


def test_issue_does_not_fall_back_to_bound_kill_check():
    # Pin that issue() is OPT-IN per-call only: a construction-bound kill_check must NOT refuse mint
    # when no per-call kill_check is passed (unlike consume(), which falls back to the bound check).
    auth = TokenAuthority(kill_check=lambda: True)
    tok = auth.issue(ExecutionContext("ep", "worker", "s"))
    assert tok is not None
    assert tok.token_id in auth._tokens


# --- ScopePrefix path normalization: block traversal / sibling-prefix collision ----------


def test_scope_prefix_holds_blocks_traversal_and_sibling_collision():
    """Unit: ScopePrefix.holds must normalize like GateChain (no bare startswith)."""
    inside = ScopePrefix("s/shared/")
    assert inside.holds(RequestContext(scope="s/", resource="s/shared/x"), 0.0)
    assert not inside.holds(RequestContext(scope="s/", resource="s/private/y"), 0.0)
    # Attack 1: textual prefix match, but `..` escapes the delegated subtree.
    assert not inside.holds(RequestContext(scope="s/", resource="s/shared/../private/y"), 0.0)
    # Attack 2: percent-encoded `..` (decoded by _normalize_resource).
    assert not inside.holds(
        RequestContext(scope="s/", resource="s/shared/%2e%2e/private/y"), 0.0
    )
    # Attack 3: sibling prefix collision when the caveat omits a trailing slash.
    assert not ScopePrefix("s/shared").holds(
        RequestContext(scope="s/", resource="s/shared_evil/z"), 0.0
    )


def test_scope_prefix_traversal_collapsed_prefix_fails_closed_not_allow_all():
    """A non-empty prefix that only collapses to empty via `..`/`.` resolution must fail
    closed, not be treated the same as an explicitly declared "" / "/" no-narrowing prefix.
    """
    assert not ScopePrefix("/repo/..").holds(
        RequestContext(scope="s/", resource="anything"), 0.0
    )
    assert not ScopePrefix("/repo/./..").holds(
        RequestContext(scope="s/", resource="anything"), 0.0
    )
    # "/." also collapses to empty via normalization and was never declared as
    # no-narrowing -- same fail-closed category as the "/repo/.." cases above.
    assert not ScopePrefix("/.").holds(RequestContext(scope="s/", resource="anything"), 0.0)
    # A genuinely declared empty/root prefix must remain unaffected (no narrowing).
    assert ScopePrefix("").holds(RequestContext(scope="s/", resource="anything"), 0.0)
    assert ScopePrefix("/").holds(RequestContext(scope="s/", resource="anything"), 0.0)
    # "//" is already empty at rstrip("/") time, before any traversal collapsing -- a
    # benign syntactic variant of "/", not an attacker-crafted traversal string.
    assert ScopePrefix("//").holds(RequestContext(scope="s/", resource="anything"), 0.0)


def test_scope_prefix_check_caveats_blocks_traversal_end_to_end():
    """E2E: attenuated cap + check_caveats(consume=True) must deny the three attacks."""
    auth = _authority()
    tok = _issue(auth, scope="s/")
    cap = attenuate(tok, ScopePrefix("s/shared/"))

    # Positive / negative controls (legacy semantics preserved).
    assert check_caveats(
        cap, auth, RequestContext(scope="s/", resource="s/shared/x"), now=1000.0, consume=True
    )
    assert not check_caveats(
        cap, auth, RequestContext(scope="s/", resource="s/private/y"), now=1000.0, consume=True
    )

    # Attack 1: `..` traversal out of the delegated subtree.
    assert not check_caveats(
        cap,
        auth,
        RequestContext(scope="s/", resource="s/shared/../private/y"),
        now=1000.0,
        consume=True,
    )
    # Attack 2: percent-encoded traversal.
    assert not check_caveats(
        cap,
        auth,
        RequestContext(scope="s/", resource="s/shared/%2e%2e/private/y"),
        now=1000.0,
        consume=True,
    )

    # Attack 3 needs a no-trailing-slash prefix (sibling collision).
    auth2 = _authority()
    tok2 = _issue(auth2, scope="s/")
    cap2 = attenuate(tok2, ScopePrefix("s/shared"))
    assert not check_caveats(
        cap2,
        auth2,
        RequestContext(scope="s/", resource="s/shared_evil/z"),
        now=1000.0,
        consume=True,
    )
    # Sibling denial must not break a true child of the unslashed prefix.
    assert check_caveats(
        cap2, auth2, RequestContext(scope="s/", resource="s/shared/x"), now=1000.0, consume=True
    )
