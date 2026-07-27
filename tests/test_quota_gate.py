"""Tests for QuotaGate and EpisodeQuotaStore."""

from __future__ import annotations

import math
import threading

import pytest

from keel.kernel.quota_gate import EpisodeQuotaStore, QuotaGate
from keel.kernel.policy import GateChain
from keel.kernel.kernel import Kernel
from keel.kernel.types import GateOutcome, GateRequest


def make_req(episode_id: str = "ep1") -> GateRequest:
    return GateRequest(
        episode_id=episode_id,
        agent_id="agent-test",
        resource="tool:action",
        requires_token=False,
        has_token=True,
        risk=0.0,
    )


# ---------------------------------------------------------------------------
# EpisodeQuotaStore basics
# ---------------------------------------------------------------------------

def test_store_starts_at_zero():
    store = EpisodeQuotaStore()
    assert store.consumed("ep1") == 0


def test_store_record_and_consumed():
    store = EpisodeQuotaStore()
    store.record_consume("ep1")
    assert store.consumed("ep1") == 1
    store.record_consume("ep1", amount=3)
    assert store.consumed("ep1") == 4


def test_store_reset():
    store = EpisodeQuotaStore()
    store.record_consume("ep1", 5)
    store.reset("ep1")
    assert store.consumed("ep1") == 0


def test_store_independent_episodes():
    store = EpisodeQuotaStore()
    store.record_consume("ep1", 2)
    store.record_consume("ep2", 7)
    assert store.consumed("ep1") == 2
    assert store.consumed("ep2") == 7


def test_store_record_consume_rejects_nan_amount():
    store = EpisodeQuotaStore()
    with pytest.raises(ValueError):
        store.record_consume('ep1', float('nan'))
    # counter must NOT have been mutated/poisoned by the rejected call
    assert store.consumed('ep1') == 0


def test_store_record_consume_rejects_negative_amount():
    store = EpisodeQuotaStore()
    store.record_consume('ep1', 3)
    with pytest.raises(ValueError):
        store.record_consume('ep1', -100)
    # counter must be unchanged after the rejected call, not underflowed
    assert store.consumed('ep1') == 3


def test_store_record_consume_rejects_unhashable_episode_id():
    store = EpisodeQuotaStore()
    with pytest.raises(TypeError):
        store.record_consume(["not", "hashable"], 1)
    # rejected call must be a complete no-op — no entry written under any key
    assert len(store._counts) == 0


def test_store_consumed_rejects_unhashable_episode_id():
    store = EpisodeQuotaStore()
    with pytest.raises(TypeError):
        store.consumed(["x"])


def test_store_consumed_rejects_unhashable_episode_id_when_store_nonempty():
    store = EpisodeQuotaStore()
    store.record_consume("ep1", 1)
    with pytest.raises(TypeError):
        store.consumed(["x"])
    assert store.consumed("ep1") == 1


def test_store_reset_rejects_unhashable_episode_id():
    store = EpisodeQuotaStore()
    with pytest.raises(TypeError):
        store.reset(["x"])


def test_store_record_consume_still_accepts_non_str_hashable_episode_id():
    store = EpisodeQuotaStore()
    store.record_consume(42, 2)
    assert store.consumed(42) == 2


def test_store_reset_rejects_unhashable_episode_id_when_store_nonempty():
    store = EpisodeQuotaStore()
    store.record_consume("ep1", 1)
    with pytest.raises(TypeError):
        store.reset(["x"])
    assert store.consumed("ep1") == 1


def test_store_record_consume_accepts_zero_amount_as_noop():
    store = EpisodeQuotaStore()
    store.record_consume('ep1', 0)
    assert store.consumed('ep1') == 0


@pytest.mark.parametrize("bad_amount", [math.inf, -math.inf])
def test_store_record_consume_rejects_infinite_amount(bad_amount):
    store = EpisodeQuotaStore()
    store.record_consume('ep1', 3)
    with pytest.raises(ValueError):
        store.record_consume('ep1', bad_amount)
    assert store.consumed('ep1') == 3


# ---------------------------------------------------------------------------
# QuotaGate evaluate
# ---------------------------------------------------------------------------

def test_gate_allows_when_quota_not_reached():
    store = EpisodeQuotaStore()
    gate = QuotaGate(store, max_actions=2)
    req = make_req()

    # consumed=0 → allow
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None

    # consumed=1 → still below quota
    store.record_consume("ep1")
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None


def test_gate_denies_when_quota_exhausted():
    store = EpisodeQuotaStore()
    gate = QuotaGate(store, max_actions=2)
    req = make_req()

    store.record_consume("ep1", 2)
    decision = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.DENY
    assert "2" in decision.reason
    assert decision.gate == "episode_quota"


def test_gate_allow_after_reset():
    store = EpisodeQuotaStore()
    gate = QuotaGate(store, max_actions=2)
    req = make_req()

    store.record_consume("ep1", 2)
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is not None  # DENY

    store.reset("ep1")
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None  # allow again


def test_gate_empty_episode_id_still_enforced():
    store = EpisodeQuotaStore()
    gate = QuotaGate(store, max_actions=1)
    req = make_req(episode_id="")

    store.record_consume("", 1)
    decision = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.DENY


def test_quota_gate_rejects_nan_max_actions():
    with pytest.raises(ValueError):
        QuotaGate(EpisodeQuotaStore(), max_actions=float('nan'))


def test_quota_gate_rejects_negative_max_actions():
    with pytest.raises(ValueError):
        QuotaGate(EpisodeQuotaStore(), max_actions=-1)


@pytest.mark.parametrize("bad_max_actions", [math.inf, -math.inf])
def test_quota_gate_rejects_infinite_max_actions(bad_max_actions):
    with pytest.raises(ValueError):
        QuotaGate(EpisodeQuotaStore(), max_actions=bad_max_actions)


def test_quota_gate_accepts_zero_max_actions_and_denies_immediately():
    # 0 is a legitimate "no privileged actions allowed" config, must NOT raise, and must deny
    # the very first evaluate() since consumed(0) >= 0.
    store = EpisodeQuotaStore()
    gate = QuotaGate(store, max_actions=0)
    decision = gate.evaluate(make_req(), killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.DENY


# ---------------------------------------------------------------------------
# GateChain + Kernel integration
# ---------------------------------------------------------------------------

def test_kernel_check_denies_when_quota_exhausted():
    store = EpisodeQuotaStore()
    chain = GateChain([QuotaGate(store, max_actions=1)])
    kernel = Kernel(policy=chain)

    req = make_req("ep-k")
    # Not yet consumed — should allow
    assert kernel.check(req).outcome is GateOutcome.ALLOW

    # Consume up to quota
    store.record_consume("ep-k", 1)

    # Now kernel should deny
    decision = kernel.check(req)
    assert decision.outcome is GateOutcome.DENY
    assert decision.gate == "episode_quota"


def test_gate_chain_add_fluent():
    store = EpisodeQuotaStore()
    chain = GateChain()
    chain.add(QuotaGate(store, max_actions=1))

    req = make_req("ep-chain")
    store.record_consume("ep-chain", 1)
    decision = chain.evaluate(req)
    assert decision.outcome is GateOutcome.DENY


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------

def test_thread_safety():
    store = EpisodeQuotaStore()
    ep = "ep-threads"

    def worker():
        for _ in range(10):
            store.record_consume(ep)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert store.consumed(ep) == 100


# ---------------------------------------------------------------------------
# round13: max_actions must stay validated after construction too
# (round13-rate-window-quota-gate-public-attrs-no-revalidation-on-mutation)
# ---------------------------------------------------------------------------

def test_max_actions_post_construct_mutation_to_nan_is_rejected_not_silently_stored():
    """Pre-fix: max_actions was a plain public attribute, so `gate.max_actions = float('nan')`
    silently succeeded and permanently disabled the cap (`consumed(...) >= nan` is always
    False). Post-fix: the same assignment must raise, and the cap must remain enforced."""
    store = EpisodeQuotaStore()
    gate = QuotaGate(store, max_actions=1)
    req = make_req("ep-mutate")
    store.record_consume("ep-mutate", 1)
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is not None  # cap already hit

    with pytest.raises(ValueError, match="max_actions must be finite"):
        gate.max_actions = float("nan")

    assert gate.max_actions == 1
    decision = gate.evaluate(req, killed=False, quota_zeroed=False)
    assert decision is not None
    assert decision.outcome is GateOutcome.DENY


def test_max_actions_post_construct_mutation_to_negative_is_rejected():
    store = EpisodeQuotaStore()
    gate = QuotaGate(store, max_actions=1)
    with pytest.raises(ValueError, match="max_actions must be >= 0"):
        gate.max_actions = -1
    assert gate.max_actions == 1


def test_max_actions_valid_post_construct_mutation_still_works_and_is_enforced():
    store = EpisodeQuotaStore()
    gate = QuotaGate(store, max_actions=1)
    req = make_req("ep-retune")
    store.record_consume("ep-retune", 1)
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is not None  # cap=1 hit

    gate.max_actions = 5
    assert gate.max_actions == 5
    assert gate.evaluate(req, killed=False, quota_zeroed=False) is None  # 1 consumed < 5 now
