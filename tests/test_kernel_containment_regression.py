"""Regression tests that pin two LOAD-BEARING Keel-kernel containment invariants which the
existing suite documents but does NOT actually have teeth for (Goal-1 keel-base hardening).

Both invariants are implemented and asserted in code comments, but a refactor could silently
violate either while every *existing* test still passes — the classic "asserted-in-a-comment,
enforced-only-by-inspection" gap. Each test here was verified to go RED under a one-line mutation
of the invariant it guards (see the dossier / PROGRESS record for the mutation-check evidence),
so it is a genuine regression fence, not ceremony.

Scope note (honest): these are DETERMINISTIC single-thread regressions of the *ordering / purge*
logic, not concurrency stress tests — the kill<->spend race itself is already covered by
test_fuzz_kernel (I3), test_tcb_invariants_property, test_caveats and test_redteam_audit. What
those do NOT pin is (1) the restore()-window re-validation attack and (2) that the containment
flags are set BEFORE the enforcers run. That is exactly what this file adds.
"""

from __future__ import annotations

import pytest

from keel.kernel import (
    ExecutionContext,
    Kernel,
    KillLevel,
    KillSwitch,
    TokenAuthority,
)


# --- Invariant 1: revoke_all() PURGES the shadow maps (survives restore()) ----------------------
#
# The existing test_revoke_all_invalidates_tokens() checks validate()/consume() only in the
# _revoked=True window. In THAT window `_valid_unlocked` is blocked by the `_revoked` flag alone,
# so the test passes EVEN IF the shadow-map purge is deleted. The purge exists for a different
# threat: an operator restore() (reset, _revoked=False) after a QUOTA_ZERO kill, while an attacker
# still holds a token reference. If revoke_all() had only flipped `_revoked` and not cleared
# `_tokens`, that retained token would re-validate the instant restore() ran. This test closes the
# restore()-window gap.

def test_revoke_all_purge_survives_restore():
    auth = TokenAuthority()
    tok = auth.issue(ExecutionContext("ep", "w", "s"))
    assert auth.validate(tok.token_id, "s")

    auth.revoke_all()   # QUOTA_ZERO containment: sets _revoked AND purges the issuance shadows
    auth.restore()      # operator reset (simulates physical intervention): clears _revoked

    # LOAD-BEARING: a token an attacker retained must STILL be dead after restore(). This fails if
    # `_tokens.clear()` is ever dropped from revoke_all() — _revoked is False again, so ONLY the
    # purge stands between the retained token and a fresh, valid spend.
    assert not auth.validate(tok.token_id, "s")
    assert not auth.consume(tok.token_id, "s")

    # DEFENCE-IN-DEPTH (honestly scoped): the four issuance shadows revoke_all() clears must be
    # empty, so no stale issuance metadata survives a revoke/restore cycle. Only `_tokens` being
    # cleared is independently exploitable (the assertions above); the other three are consulted by
    # `_valid_unlocked` only when a token row exists, so clearing them is metadata hygiene, not a
    # second exploit path. `_remaining` is intentionally NOT asserted here — revoke_all() does not
    # clear it, and it is unreachable once `_tokens` is empty (guarded, not leaked to an attacker).
    assert auth._tokens == {}
    assert auth._issued_quota == {}
    assert auth._issued_ttl == {}
    assert auth._issued_at == {}


# --- Invariant 2: containment flags are set BEFORE enforcers run --------------------------------
#
# KillSwitch.trigger() sets _frozen/_quota_zeroed/_network_cut under the lock and THEN runs the
# enforcers (outside the lock, because they may be slow or re-enter the kernel). The ordering is
# the write side of the C2 kill<->spend fix: an enforcer that re-enters the kernel must see
# containment ALREADY in force. test_enforcer_fires_with_level_and_reason checks the enforcer
# receives (level, reason) but NOT that is_frozen/quota_zeroed were already True when it ran.

def test_containment_flags_set_before_enforcers_run():
    k = KillSwitch()
    observed: dict[str, bool] = {}

    def enforcer(level: KillLevel, reason: str) -> None:
        # Read the containment state at the moment the enforcer is invoked.
        observed["frozen"] = k.is_frozen
        observed["quota_zeroed"] = k.quota_zeroed

    k.register_enforcer(enforcer)
    k.trigger(KillLevel.QUOTA_ZERO, "containment")

    # LOAD-BEARING: both flags must have been observed as ALREADY True inside the enforcer. This
    # fails if the flag-setting is ever moved to AFTER the enforcer loop (or the lock is narrowed
    # so a flag is unset when the enforcer runs) — which would let a re-entrant enforcer act during
    # a kill as though containment were not yet in force.
    assert observed["frozen"] is True
    assert observed["quota_zeroed"] is True


# --- Invariant 3: trigger_kill() rejects a non-KillLevel and never loses its own audit record ---
#
# round13-killswitch-trigger-level-not-validated-audit-loss-or-crash: KillLevel is an IntEnum, so a
# bare int (e.g. from a future CLI/config/API caller that hands in an unvalidated int) compared fine
# via `>=` against the KillLevel thresholds -- Kernel().trigger_kill(5, "x") used to apply FULL real
# containment (every flag True) while the finally block's own audit write crashed on `level.name`
# (plain ints have no .name), losing the 'kill_triggered' record entirely and masking the failure
# behind an unrelated AttributeError. The fix moves validation into KillSwitch.trigger() (fail
# closed, before any flag mutation) and makes trigger_kill()'s finally block audit-safe regardless
# of what `level` turned out to be.

def test_trigger_kill_rejects_bare_int_and_writes_audit_record():
    k = Kernel()
    with pytest.raises(ValueError):
        k.trigger_kill(5, "x")                            # not a KillLevel member, fail closed
    # No containment was applied -- validation happens before any flag mutation.
    assert not k.kill.is_frozen and not k.kill.quota_zeroed and not k.kill.network_cut
    # The attempt must still be audited, even though the trigger itself was refused.
    records = [r for r in k.audit.records() if r.action == "kill_triggered"]
    assert len(records) == 1
    assert records[0].payload["level"] == 5
    assert records[0].payload["name"] == "5"
    assert records[0].payload["reason"] == "x"


def test_trigger_kill_pathological_level_still_audits_without_masking():
    # Round-2 hardening: a caller-supplied object whose .name / __int__ raise RuntimeError (not the
    # AttributeError / TypeError / ValueError the round-1 finally handled) must not crash the finally
    # block -- that would mask KillSwitch.trigger()'s ValueError and lose the kill_triggered record.
    class _BadLevel:
        @property
        def name(self):
            raise RuntimeError("broken name")

        def __int__(self):
            raise RuntimeError("broken int")

    k = Kernel()
    bad = _BadLevel()
    with pytest.raises(ValueError):
        k.trigger_kill(bad, "x")
    records = [r for r in k.audit.records() if r.action == "kill_triggered"]
    assert len(records) == 1
    assert records[0].payload["name"] == "<unrepresentable>"
    assert records[0].payload["level"] is None
    assert records[0].payload["reason"] == "x"


def test_trigger_kill_valid_level_still_audits_normally():
    k = Kernel()
    k.trigger_kill(KillLevel.FREEZE, "legit")
    assert k.kill.is_frozen
    records = [r for r in k.audit.records() if r.action == "kill_triggered"]
    assert len(records) == 1
    assert records[0].payload["level"] == int(KillLevel.FREEZE)
    assert records[0].payload["name"] == "FREEZE"
    assert records[0].payload["reason"] == "legit"


def test_trigger_kill_disarmed_writes_distinct_failure_marker():
    k = Kernel()
    k.kill._armed = False
    with pytest.raises(RuntimeError):
        k.trigger_kill(KillLevel.FREEZE, "op-reason")
    # no containment was applied
    assert not k.kill.is_frozen and not k.kill.quota_zeroed and not k.kill.network_cut
    # the attempt is still logged as kill_triggered (existing contract, unchanged)...
    triggered = [r for r in k.audit.records() if r.action == "kill_triggered"]
    assert len(triggered) == 1
    # ...but MUST now be paired with a distinct failure marker an auditor can use to tell this
    # apart from a real successful kill.
    failed = [r for r in k.audit.records() if r.action == "kill_trigger_failed"]
    assert len(failed) == 1
    assert failed[0].payload["level"] == int(KillLevel.FREEZE)
    assert failed[0].payload["name"] == "FREEZE"
    assert failed[0].payload["reason"] == "op-reason"
    assert "disarmed" in failed[0].payload["error"]


def test_trigger_kill_rejects_bare_int_also_writes_failure_marker():
    k = Kernel()
    with pytest.raises(ValueError):
        k.trigger_kill(5, "x")
    failed = [r for r in k.audit.records() if r.action == "kill_trigger_failed"]
    assert len(failed) == 1
    assert failed[0].payload["level"] == 5
    assert failed[0].payload["name"] == "5"
    assert failed[0].payload["reason"] == "x"
    assert failed[0].payload["error"] is not None


def test_trigger_kill_valid_level_never_writes_failure_marker():
    k = Kernel()
    k.trigger_kill(KillLevel.FREEZE, "legit")
    assert k.kill.is_frozen
    failed = [r for r in k.audit.records() if r.action == "kill_trigger_failed"]
    assert len(failed) == 0


def test_trigger_kill_broken_exception_repr_still_writes_failure_marker():
    # Round-2 hardening: a trigger exception whose __repr__ itself raises must not crash the
    # finally block — that would mask the original exception and lose kill_trigger_failed.
    class BrokenRepr(RuntimeError):
        def __repr__(self):
            raise TypeError("broken repr")

    k = Kernel()

    def _boom(level, reason_code):
        raise BrokenRepr("trigger boom")

    k.kill.trigger = _boom
    with pytest.raises(BrokenRepr):
        k.trigger_kill(KillLevel.FREEZE, "x")
    failed = [r for r in k.audit.records() if r.action == "kill_trigger_failed"]
    assert len(failed) == 1
    err = failed[0].payload["error"]
    assert isinstance(err, str)
    assert "unrepresentable" in err
    assert "BrokenRepr" in err


def test_trigger_kill_ignores_unrelated_surrounding_exception_context():
    # Explicit local capture must not confuse a success path with an unrelated exception
    # sitting in the caller's surrounding except-block exception-state stack.
    k = Kernel()
    try:
        raise ValueError("unrelated")
    except ValueError:
        k.trigger_kill(KillLevel.FREEZE, "legit")
    assert k.kill.is_frozen
    failed = [r for r in k.audit.records() if r.action == "kill_trigger_failed"]
    assert len(failed) == 0


# --- Invariant 4: authorize() mint refuses a kill that races past the pre-check ---------------
#
# Mirror of the consume() kill_check TOCTOU close: Kernel.authorize() used to read kill flags once,
# then do rate/policy work, then call tokens.issue() — a FREEZE landing in that window minted a real
# token and audited token_issued. issue(kill_check=...) now re-checks under the token lock at the
# commit point; authorize must treat a None return as kill_active denial (no token_issued record).


def test_authorize_mint_race_with_kill_refuses_and_audits_denied():
    k = Kernel()
    ctx = ExecutionContext("ep", "worker", "scope1")
    orig_issue = k.tokens.issue

    def racing_issue(*a, **kw):
        k.trigger_kill(KillLevel.FREEZE, "test-race")
        return orig_issue(*a, **kw)

    k.tokens.issue = racing_issue
    tok = k.authorize(ctx)
    assert tok is None
    issued = [r for r in k.audit.records() if r.action == "token_issued"]
    assert issued == []
    denied = [r for r in k.audit.records() if r.action == "token_denied"]
    assert any(r.payload.get("reason") == "kill_active" for r in denied)


def test_authorize_happy_path_still_mints():
    k = Kernel()
    ctx = ExecutionContext("ep", "worker", "scope1")
    tok = k.authorize(ctx)
    assert tok is not None
    issued = [r for r in k.audit.records() if r.action == "token_issued"]
    assert len(issued) == 1
    assert issued[0].payload["token_id"] == tok.token_id
