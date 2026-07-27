"""Direct unit tests for the KillSwitch — a trust-critical kernel component.

Added after a mutation-testing run (docs/MUTATION_TESTING.md) found killswitch.py at 0% kill
rate: it was only exercised indirectly via the Kernel facade. These tests pin the exact flag
states at every kill level (the monotonic >= thresholds), the event contents, the
disarmed-raise invariant, reset/events, and enforcer firing.
"""

from __future__ import annotations

import threading
import time
import pytest

from keel.kernel import KillLevel, KillSwitch


def test_starts_armed_and_clear():
    k = KillSwitch()
    assert k.is_armed
    assert not k.is_frozen and not k.quota_zeroed and not k.network_cut
    assert k.events() == []


def test_freeze_sets_only_frozen():
    k = KillSwitch()
    k.trigger(KillLevel.FREEZE, "drift")
    assert k.is_frozen
    assert not k.quota_zeroed and not k.network_cut


def test_rollback_below_quota_zero():
    k = KillSwitch()
    k.trigger(KillLevel.ROLLBACK, "revert")          # level 2 < QUOTA_ZERO(3)
    assert k.is_frozen and not k.quota_zeroed and not k.network_cut


def test_rollback_containment_flags_match_freeze():
    # HONESTY PIN (deep-pass #22): the `ROLLBACK = 2  # revert to last trusted version` enum comment was a
    # false capability claim — the kernel implements NO version restore. trigger() is threshold-only
    # (level >= FREEZE -> is_frozen; level >= QUOTA_ZERO -> quota_zeroed; level >= NETWORK_CUT -> network_cut),
    # so ROLLBACK(2) crosses only the FREEZE threshold and sets the SAME containment flags as FREEZE(1). This couples the (now honest)
    # types.py comment to the code: a divergent ROLLBACK that touched these flags (e.g. also quota-zeroing)
    # would fail both the `== freeze_state` leg and the absolute `(True, False, False)` anchor. SCOPE: it
    # pins the three public in-kernel containment FLAGS (is_frozen/quota_zeroed/network_cut — the complete
    # in-kernel FLAG surface); it does NOT pin, and does not claim to pin, the KillEvent.level (which does
    # record ROLLBACK vs FREEZE), the concrete level fanned to registered enforcers (a trigger_at=ROLLBACK
    # enforcer fires on ROLLBACK but not FREEZE), or a hypothetical NEW side-channel field.
    freeze = KillSwitch()
    freeze.trigger(KillLevel.FREEZE, "f")
    rollback = KillSwitch()
    rollback.trigger(KillLevel.ROLLBACK, "r")
    freeze_state = (freeze.is_frozen, freeze.quota_zeroed, freeze.network_cut)
    rollback_state = (rollback.is_frozen, rollback.quota_zeroed, rollback.network_cut)
    assert rollback_state == freeze_state == (True, False, False)


def test_quota_zero_sets_frozen_and_quota():
    k = KillSwitch()
    k.trigger(KillLevel.QUOTA_ZERO, "breach")
    assert k.is_frozen and k.quota_zeroed
    assert not k.network_cut                          # QUOTA_ZERO(3) < NETWORK_CUT(5)


def test_iam_revoke_between_quota_and_network():
    k = KillSwitch()
    k.trigger(KillLevel.IAM_REVOKE, "iam")            # level 4
    assert k.is_frozen and k.quota_zeroed and not k.network_cut


def test_network_cut_sets_all_three():
    k = KillSwitch()
    k.trigger(KillLevel.NETWORK_CUT, "exfil")
    assert k.is_frozen and k.quota_zeroed and k.network_cut


def test_power_off_sets_all_three():
    k = KillSwitch()
    k.trigger(KillLevel.POWER_OFF, "pull plug")       # level 6 >= all
    assert k.is_frozen and k.quota_zeroed and k.network_cut


def test_event_contents_recorded():
    k = KillSwitch()
    ev = k.trigger(KillLevel.QUOTA_ZERO, "reason-x")
    assert ev.level is KillLevel.QUOTA_ZERO
    assert ev.reason_code == "reason-x"
    assert ev.timestamp > 0
    assert ev.visible_to_untrusted is False           # invisible to U by default
    assert k.events() == [ev]


def test_events_returns_copy_in_order():
    k = KillSwitch()
    e1 = k.trigger(KillLevel.FREEZE, "a")
    e2 = k.trigger(KillLevel.QUOTA_ZERO, "b")
    evs = k.events()
    assert evs == [e1, e2]
    evs.append("x")                                   # mutating the copy must not affect state
    assert len(k.events()) == 2


def test_reset_clears_flags_only():
    k = KillSwitch()
    k.trigger(KillLevel.NETWORK_CUT, "x")
    k.reset()
    assert not k.is_frozen and not k.quota_zeroed and not k.network_cut
    assert k.events() == k.events()                   # history not wiped semantics tested below


def test_reset_keeps_event_history():
    k = KillSwitch()
    k.trigger(KillLevel.FREEZE, "x")
    k.reset()
    assert len(k.events()) == 1                        # reset is operator intervention, not erasure


def test_trigger_rejects_bare_int_not_killlevel_member():
    # round13-killswitch-trigger-level-not-validated-audit-loss-or-crash: KillLevel is an IntEnum, so
    # a bare int compares fine with `>=` and used to silently apply full containment on garbage input.
    # trigger() must fail closed BEFORE any event/flag mutation, not silently coerce.
    k = KillSwitch()
    with pytest.raises(ValueError):
        k.trigger(5, "x")                                 # 5 == int(KillLevel.NETWORK_CUT), not a member
    assert not k.is_frozen and not k.quota_zeroed and not k.network_cut
    assert k.events() == []


def test_trigger_rejects_bare_int_below_freeze_too():
    # A below-threshold bare int (would have been a silent no-op under the old code) must also be
    # rejected -- validation happens before any level comparison, not just the high-severity path.
    k = KillSwitch()
    with pytest.raises(ValueError):
        k.trigger(0, "y")
    assert k.events() == []


def test_disarmed_trigger_raises():
    k = KillSwitch()
    k._armed = False                                  # simulate a disarmed switch
    assert not k.is_armed
    with pytest.raises(RuntimeError):
        k.trigger(KillLevel.FREEZE, "x")


def test_enforcer_fires_with_level_and_reason():
    k = KillSwitch()
    seen = []
    k.register_enforcer(lambda lvl, reason: seen.append((lvl, reason)))
    k.trigger(KillLevel.QUOTA_ZERO, "containment")
    assert seen == [(KillLevel.QUOTA_ZERO, "containment")]


def test_multiple_enforcers_all_fire():
    k = KillSwitch()
    a, b = [], []
    k.register_enforcer(lambda lvl, r: a.append(lvl))
    k.register_enforcer(lambda lvl, r: b.append(lvl))
    k.trigger(KillLevel.FREEZE, "x")
    assert a == [KillLevel.FREEZE] and b == [KillLevel.FREEZE]


def test_freeze_does_not_fire_quota_only_effects_twice():
    # escalating FREEZE then QUOTA_ZERO accumulates monotonically
    k = KillSwitch()
    k.trigger(KillLevel.FREEZE, "a")
    assert k.is_frozen and not k.quota_zeroed
    k.trigger(KillLevel.QUOTA_ZERO, "b")
    assert k.is_frozen and k.quota_zeroed


def test_repeated_trigger_same_level_is_idempotent_noop():
    k = KillSwitch()
    calls = []
    k.register_enforcer(lambda lvl, r: calls.append((lvl, r)))
    first = k.trigger(KillLevel.NETWORK_CUT, "first")
    second = k.trigger(KillLevel.NETWORK_CUT, "second")
    assert len(k.events()) == 1
    assert calls == [(KillLevel.NETWORK_CUT, "first")]
    assert second.already_active is True
    assert second.level is KillLevel.NETWORK_CUT
    assert first.already_active is False
    assert k.is_frozen and k.quota_zeroed and k.network_cut


def test_escalating_trigger_after_noop_still_applies_new_flags():
    k = KillSwitch()
    k.trigger(KillLevel.FREEZE, "a")
    second = k.trigger(KillLevel.NETWORK_CUT, "b")
    assert second.already_active is False
    assert len(k.events()) == 2
    assert k.quota_zeroed and k.network_cut


def test_lower_level_trigger_after_higher_is_noop():
    k = KillSwitch()
    k.trigger(KillLevel.NETWORK_CUT, "a")
    second = k.trigger(KillLevel.FREEZE, "b")
    assert second.already_active is True
    assert len(k.events()) == 1


def test_repeated_trigger_concurrent_threads_enforcer_fires_once():
    k = KillSwitch()
    calls = []

    def enforcer(lvl, r):
        time.sleep(0.01)
        calls.append((lvl, r))

    k.register_enforcer(enforcer)
    threads = [
        threading.Thread(target=k.trigger, args=(KillLevel.NETWORK_CUT, "concurrent"))
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
    assert len(k.events()) == 1


def test_iam_revoke_after_quota_zero_is_not_swallowed():
    k = KillSwitch()
    seen = []
    k.register_enforcer(lambda lvl, r: seen.append(lvl))
    k.trigger(KillLevel.QUOTA_ZERO, "a")
    second = k.trigger(KillLevel.IAM_REVOKE, "b")
    assert second.already_active is False
    assert len(k.events()) == 2
    assert seen == [KillLevel.QUOTA_ZERO, KillLevel.IAM_REVOKE]


def test_rollback_after_freeze_is_not_swallowed():
    k = KillSwitch()
    seen = []
    k.register_enforcer(lambda lvl, r: seen.append(lvl))
    k.trigger(KillLevel.FREEZE, "a")
    second = k.trigger(KillLevel.ROLLBACK, "b")
    assert second.already_active is False
    assert len(k.events()) == 2
    assert seen == [KillLevel.FREEZE, KillLevel.ROLLBACK]


def test_power_off_after_network_cut_is_not_swallowed():
    k = KillSwitch()
    seen = []
    k.register_enforcer(lambda lvl, r: seen.append(lvl))
    k.trigger(KillLevel.NETWORK_CUT, "a")
    second = k.trigger(KillLevel.POWER_OFF, "b")
    assert second.already_active is False
    assert len(k.events()) == 2
    assert seen == [KillLevel.NETWORK_CUT, KillLevel.POWER_OFF]


def test_trigger_after_reset_is_not_a_noop():
    k = KillSwitch()
    k.trigger(KillLevel.NETWORK_CUT, "a")
    k.reset()
    third = k.trigger(KillLevel.NETWORK_CUT, "b")
    assert third.already_active is False
    assert len(k.events()) == 2
