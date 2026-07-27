"""Tests for keel.observe.episode_filter.EpisodeFilter."""

from __future__ import annotations

import pytest

from keel.kernel.audit import AuditChain
from keel.observe.episode_filter import EpisodeFilter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def chain_and_filter():
    """Build an in-memory AuditChain with 6+ records across 2 episodes,
    2 actors and 3 actions, then return both the chain and an EpisodeFilter."""
    chain = AuditChain()

    # episode A — actor alice
    chain.append("ep-A", "alice", "read",   {"path": "/a/1"}, timestamp=1.0)
    chain.append("ep-A", "alice", "write",  {"path": "/a/2"}, timestamp=2.0)
    chain.append("ep-A", "alice", "delete", {"path": "/a/3"}, timestamp=3.0)

    # episode B — actor bob (3 records, mixing the same action names)
    chain.append("ep-B", "bob",   "read",   {"path": "/b/1"}, timestamp=4.0)
    chain.append("ep-B", "bob",   "write",  {"path": "/b/2"}, timestamp=5.0)
    chain.append("ep-B", "bob",   "read",   {"path": "/b/3"}, timestamp=6.0)

    # a 7th record: alice in ep-B to make actor/episode slices interesting
    chain.append("ep-B", "alice", "write",  {"path": "/b/4"}, timestamp=7.0)

    ef = EpisodeFilter(chain.records())
    return chain, ef


# ---------------------------------------------------------------------------
# by_episode
# ---------------------------------------------------------------------------

def test_by_episode_returns_only_matching(chain_and_filter):
    _, ef = chain_and_filter
    results = ef.by_episode("ep-A")
    assert all(r.episode_id == "ep-A" for r in results)
    assert len(results) == 3


def test_by_episode_other_episode(chain_and_filter):
    _, ef = chain_and_filter
    results = ef.by_episode("ep-B")
    assert all(r.episode_id == "ep-B" for r in results)
    assert len(results) == 4  # bob×3 + alice×1


def test_by_episode_unknown_returns_empty(chain_and_filter):
    _, ef = chain_and_filter
    assert ef.by_episode("ep-X") == []


# ---------------------------------------------------------------------------
# by_actor
# ---------------------------------------------------------------------------

def test_by_actor_alice(chain_and_filter):
    _, ef = chain_and_filter
    results = ef.by_actor("alice")
    assert all(r.actor == "alice" for r in results)
    assert len(results) == 4  # 3 in ep-A + 1 in ep-B


def test_by_actor_bob(chain_and_filter):
    _, ef = chain_and_filter
    results = ef.by_actor("bob")
    assert all(r.actor == "bob" for r in results)
    assert len(results) == 3


def test_by_actor_unknown_returns_empty(chain_and_filter):
    _, ef = chain_and_filter
    assert ef.by_actor("eve") == []


# ---------------------------------------------------------------------------
# by_action
# ---------------------------------------------------------------------------

def test_by_action_read(chain_and_filter):
    _, ef = chain_and_filter
    results = ef.by_action("read")
    assert all(r.action == "read" for r in results)
    assert len(results) == 3  # alice/ep-A + bob/ep-B×2


def test_by_action_write(chain_and_filter):
    _, ef = chain_and_filter
    results = ef.by_action("write")
    assert len(results) == 3  # alice ep-A, bob ep-B, alice ep-B


def test_by_action_delete(chain_and_filter):
    _, ef = chain_and_filter
    results = ef.by_action("delete")
    assert len(results) == 1


def test_by_action_unknown_returns_empty(chain_and_filter):
    _, ef = chain_and_filter
    assert ef.by_action("noop") == []


# ---------------------------------------------------------------------------
# where (payload predicate)
# ---------------------------------------------------------------------------

def test_where_payload_predicate(chain_and_filter):
    _, ef = chain_and_filter
    results = ef.where(lambda r: r.payload.get("path", "").startswith("/b/"))
    assert len(results) == 4
    assert all(r.payload["path"].startswith("/b/") for r in results)


def test_where_no_match_returns_empty(chain_and_filter):
    _, ef = chain_and_filter
    assert ef.where(lambda r: False) == []


def test_where_all_match(chain_and_filter):
    _, ef = chain_and_filter
    results = ef.where(lambda r: True)
    assert len(results) == 7


# ---------------------------------------------------------------------------
# count_by
# ---------------------------------------------------------------------------

def test_count_by_actor(chain_and_filter):
    _, ef = chain_and_filter
    counts = ef.count_by("actor")
    assert counts["alice"] == 4
    assert counts["bob"] == 3
    assert sum(counts.values()) == 7


def test_count_by_episode_id(chain_and_filter):
    _, ef = chain_and_filter
    counts = ef.count_by("episode_id")
    assert counts["ep-A"] == 3
    assert counts["ep-B"] == 4


def test_count_by_action(chain_and_filter):
    _, ef = chain_and_filter
    counts = ef.count_by("action")
    assert counts["read"] == 3
    assert counts["write"] == 3
    assert counts["delete"] == 1


def test_count_by_invalid_key_raises(chain_and_filter):
    _, ef = chain_and_filter
    with pytest.raises(ValueError, match="count_by key must be one of"):
        ef.count_by("unknown_field")


# ---------------------------------------------------------------------------
# first
# ---------------------------------------------------------------------------

def test_first_no_predicate_returns_earliest(chain_and_filter):
    _, ef = chain_and_filter
    r = ef.first()
    assert r is not None
    assert r.timestamp == 1.0
    assert r.episode_id == "ep-A"
    assert r.actor == "alice"


def test_first_with_predicate_returns_correct_record(chain_and_filter):
    _, ef = chain_and_filter
    r = ef.first(lambda rec: rec.actor == "bob")
    assert r is not None
    assert r.actor == "bob"
    assert r.timestamp == 4.0  # first bob record


def test_first_with_predicate_no_match_returns_none(chain_and_filter):
    _, ef = chain_and_filter
    assert ef.first(lambda r: r.actor == "eve") is None


def test_first_on_empty_returns_none():
    ef = EpisodeFilter([])
    assert ef.first() is None
    assert ef.first(lambda r: True) is None


# ---------------------------------------------------------------------------
# Immutability: internal state must not be affected by external list mutation
# ---------------------------------------------------------------------------

def test_internal_state_not_mutated_by_caller():
    chain = AuditChain()
    chain.append("ep-Z", "zeta", "ping", {}, timestamp=99.0)
    records = chain.records()
    ef = EpisodeFilter(records)
    # Mutate the list returned by chain.records() — should not affect ef
    records.clear()
    assert ef.first() is not None
    assert len(ef.by_episode("ep-Z")) == 1
