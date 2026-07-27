"""Adversarial security tests — TCB crypto/forgery/replay review.

These tests exercise findings from the second independent security review of
keel/keel/kernel/{tokens,signing,audit,anchor,witness,merkle,clock,types,policy}.

Each test proves a concrete, exploitable property (or absence of one).
Tests marked CONFIRMED are real bugs; tests marked SAFE document hardened behaviour.

Run:
    cd keel && PYTHONPATH=. python -m pytest tests/test_tcb_crypto_review.py -q
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from keel.kernel.audit import AuditChain
from keel.kernel.clock import ManualClock
from keel.kernel.signing import Checkpoint, external_verify, sign_checkpoint, verify_checkpoint
from keel.kernel.tokens import TokenAuthority
from keel.kernel.types import AuditRecord, ExecutionContext


# ---------------------------------------------------------------------------
# F1 — CRITICAL: quota and ttl_sec NOT covered by token HMAC (tokens.py:155)
#
# _sign(token_id, episode_id, scope, action, args_digest) omits quota, ttl_sec,
# issued_at.  Any code that holds a reference to an ExecutionToken (a plain
# dataclass, no __slots__, no frozen=True) can mutate those fields; the
# HMAC-based validate() and consume() will not detect the change.
# ---------------------------------------------------------------------------

class TestF1_QuotaInHMAC:
    """F1 (FIXED): quota, ttl_sec, and issued_at are now covered by the token HMAC.

    Prior to the fix, _sign() only covered (token_id, episode_id, scope, action,
    args_digest).  The fix adds quota, ttl_sec, and issued_at to the signed JSON body.
    These tests confirm that mutation of any of those fields is now detected.
    """

    def _ta(self, quota: int = 5, ttl: int = 60) -> tuple[TokenAuthority, ManualClock]:
        clk = ManualClock(0.0)
        return TokenAuthority(clock=clk, quota=quota, ttl_sec=ttl), clk

    def test_quota_inflation_now_detected(self):
        """After fix: mutating tok.quota invalidates the HMAC; validate() returns False."""
        ta, _ = self._ta(quota=5)
        tok = ta.issue(ExecutionContext("ep", "agent", "read"))
        assert ta.validate(tok.token_id, "read"), "baseline should validate"

        # ATTEMPTED ATTACK: escalate quota — now caught
        tok.quota = 999_999
        assert not ta.validate(tok.token_id, "read"), (
            "validate() must return False after quota mutation — quota is in HMAC"
        )

    def test_quota_inflation_blocks_consume(self):
        """After fix: inflated quota does not allow extra consumes."""
        ta, _ = self._ta(quota=5)
        tok = ta.issue(ExecutionContext("ep", "agent", "write"))
        tok.quota = 500  # attempted inflation

        # consume() calls _valid_unlocked which checks HMAC — mutation is caught
        consumed = sum(1 for _ in range(200) if ta.consume(tok.token_id, "write"))
        assert consumed == 0, (
            f"consume() must refuse all attempts when quota was mutated; got {consumed}"
        )

    def test_ttl_extension_now_detected(self):
        """After fix: mutating tok.ttl_sec on an expired token does not revive it."""
        ta, clk = self._ta(ttl=60)
        tok = ta.issue(ExecutionContext("ep", "agent", "read"))

        # Let the token expire normally
        clk.advance(300)
        assert not ta.validate(tok.token_id, "read"), "Token should be expired"

        # ATTEMPTED ATTACK: extend TTL — caught by HMAC
        tok.ttl_sec = 999_999
        assert not ta.validate(tok.token_id, "read"), (
            "validate() must return False after ttl_sec mutation — ttl_sec is in HMAC"
        )

    def test_issued_at_backdating_now_detected(self):
        """After fix: mutating tok.issued_at on an expired token does not revive it."""
        ta, clk = self._ta(ttl=60)
        tok = ta.issue(ExecutionContext("ep", "agent", "read"))
        clk.advance(300)
        assert not ta.validate(tok.token_id, "read"), "Token should be expired"

        # ATTEMPTED ATTACK: backdate issued_at — caught by HMAC
        tok.issued_at = clk.now() - 10
        assert not ta.validate(tok.token_id, "read"), (
            "validate() must return False after issued_at mutation — issued_at is in HMAC"
        )

    def test_legitimate_consumption_still_works(self):
        """After fix: normal token issuance and consumption are unaffected."""
        ta, _ = self._ta(quota=10)
        tok = ta.issue(ExecutionContext("ep", "agent", "read"))
        assert ta.validate(tok.token_id, "read")
        for _ in range(10):
            assert ta.consume(tok.token_id, "read")
        # Quota exhausted
        assert not ta.consume(tok.token_id, "read")


# ---------------------------------------------------------------------------
# F2 — HIGH: cross-episode token reuse within a shared TokenAuthority
#
# validate() and consume() accept (token_id, scope, action, args_digest) but
# NOT an episode_id parameter.  The HMAC covers episode_id in the stored
# token, but the caller-side check never binds the presented scope/action to
# the episode the token was issued for.  Any agent that obtains another
# episode's token_id can use it freely as long as the scope matches.
# ---------------------------------------------------------------------------

class TestF2_CrossEpisodeReplay:
    """F2: cross-episode token reuse — validate() takes no episode_id."""

    def test_token_from_episode_a_accepted_in_episode_b_context(self):
        """A valid token issued for episode-A is accepted when presented in episode-B code."""
        ta = TokenAuthority()
        tok_a = ta.issue(ExecutionContext("episode-A", "agent", "write"))
        # episode-B code calls consume without knowing the token came from episode-A
        assert ta.consume(tok_a.token_id, "write"), (
            "Token from episode-A consumed successfully in episode-B context — "
            "no episode isolation at the API boundary"
        )

    def test_episode_id_in_hmac_but_not_checked_at_callsite(self):
        """The HMAC covers episode_id but validate() doesn't receive it from the caller."""
        ta = TokenAuthority()
        tok = ta.issue(ExecutionContext("ep-ALPHA", "agent", "read"))
        # Calling validate without supplying episode — accepted
        assert ta.validate(tok.token_id, "read"), (
            "validate() ignores which episode the token was issued for"
        )
        # The stored token.episode_id='ep-ALPHA' is in the HMAC — but the caller
        # has no way to assert 'this must be used only in ep-BETA'.
        assert tok.episode_id == "ep-ALPHA"


# ---------------------------------------------------------------------------
# F3 — MEDIUM: TTL boundary off-by-one (> vs >=) (tokens.py:111)
#
# The expiry predicate is:
#   if self._clock.now() - token.issued_at > token.ttl_sec:
# A token is VALID at exactly issued_at + ttl_sec (strict inequality).
# For a security kernel, the safer boundary is >=: expire AT ttl_sec, not after.
# ---------------------------------------------------------------------------

class TestF3_TTLBoundary:
    """F3: token is valid at the exact TTL boundary (> vs >=)."""

    def test_token_expires_at_exact_ttl_boundary(self):
        """Token is INVALID at elapsed == ttl_sec exactly (>= boundary, fixed from >).

        The prior code used ``>`` so a token lived for ttl_sec + epsilon seconds.
        The fix uses ``>=`` so the token expires at exactly ttl_sec elapsed.
        """
        clk = ManualClock(1000.0)
        ta = TokenAuthority(clock=clk, ttl_sec=60)
        tok = ta.issue(ExecutionContext("ep", "a", "read"))

        # Advance to EXACTLY the TTL
        clk._t = tok.issued_at + tok.ttl_sec  # elapsed == 60.0 exactly
        elapsed = clk.now() - tok.issued_at
        assert elapsed == tok.ttl_sec

        # With >= the token expires at the boundary (not after)
        assert not ta.validate(tok.token_id, "read"), (
            "Token must be invalid at exact TTL boundary (>= expiry check)"
        )

    def test_token_valid_just_before_ttl(self):
        """Token is valid one epsilon before the TTL boundary."""
        clk = ManualClock(1000.0)
        ta = TokenAuthority(clock=clk, ttl_sec=60)
        tok = ta.issue(ExecutionContext("ep", "a", "read"))
        clk._t = tok.issued_at + tok.ttl_sec - 0.001  # 59.999 seconds elapsed
        assert ta.validate(tok.token_id, "read")

    def test_token_expires_one_epsilon_past_ttl(self):
        """Token is also invalid just past the TTL boundary."""
        clk = ManualClock(1000.0)
        ta = TokenAuthority(clock=clk, ttl_sec=60)
        tok = ta.issue(ExecutionContext("ep", "a", "read"))
        clk._t = tok.issued_at + tok.ttl_sec + 0.001
        assert not ta.validate(tok.token_id, "read")


# ---------------------------------------------------------------------------
# F4 — MEDIUM: AuditChain.load() raises JSONDecodeError on corrupt input,
#              leaving the chain in a half-loaded, un-verified state.
#
# load() calls json.loads(line) without exception handling.  A corrupt or
# attacker-controlled JSONL file (e.g., injected NUL byte, truncated record)
# causes an unhandled exception that propagates to the caller.  At that point
# self._records has N records loaded (not verified), self._tail_hash is set
# to the Nth record's disk-supplied record_hash, and verify() has NOT run.
# Code that catches the exception and then reads the chain will see untrusted
# state without the API contract ("returns False if invalid") being met.
# ---------------------------------------------------------------------------

class TestF4_AuditLoadExceptionLeavesHalfLoadedState:
    """F4 (FIXED): load() returns False (not raises) on corrupt JSONL."""

    def test_corrupt_jsonl_returns_false_not_raises(self, tmp_path: Path):
        """FIXED (F4): a corrupt JSONL line yields False, not a JSONDecodeError."""
        p = tmp_path / "audit.jsonl"
        chain = AuditChain(p)
        for i in range(5):
            chain.append("ep", "actor", f"action_{i}", {"i": i})

        with p.open("a") as f:
            f.write("NOT VALID JSON\n")

        chain2 = AuditChain(p)
        assert chain2.load() is False           # returns False — no exception escapes

    def test_chain_state_after_exception_is_unverified(self, tmp_path: Path):
        """After load() raises, the chain's _tail_hash is untrusted (from disk)."""
        p = tmp_path / "audit.jsonl"
        chain = AuditChain(p)
        for i in range(3):
            chain.append("ep", "actor", f"act_{i}", {})
        legitimate_tail = chain.tail_hash

        # Corrupt: add a record with a wrong record_hash (tampering attempt)
        with p.open("a") as f:
            tampered = {
                "episode_id": "ep", "actor": "EVIL", "action": "tampered",
                "payload": {}, "timestamp": 9999.0,
                "prev_hash": legitimate_tail,
                "record_hash": "a" * 64,   # forged hash
            }
            f.write(json.dumps(tampered) + "\n")

        chain2 = AuditChain(p)
        result = chain2.load()
        # This should return False because the forged hash won't match verify()
        assert result is False, (
            "load() should return False when a record's hash doesn't verify"
        )


# ---------------------------------------------------------------------------
# SAFE — cross-authority replay blocked by HMAC
# ---------------------------------------------------------------------------

class TestSafe_CrossAuthorityReplayBlocked:
    """Verify that a token from authority A is rejected by authority B."""

    def test_token_rejected_by_different_authority(self):
        """Different TokenAuthority instances use different secrets; replay fails."""
        ta1 = TokenAuthority()
        ta2 = TokenAuthority()  # different secret

        tok = ta1.issue(ExecutionContext("ep", "agent", "read"))
        assert ta1.validate(tok.token_id, "read")
        assert not ta2.validate(tok.token_id, "read"), (
            "Token from ta1 must be rejected by ta2 (different HMAC key)"
        )


# ---------------------------------------------------------------------------
# SAFE — wholesale audit chain rewrite is caught by signing.external_verify
# ---------------------------------------------------------------------------

class TestSafe_WholesaleChainRewriteCaught:
    """verify_checkpoint catches a fully-recomputed forged chain."""

    def test_forged_chain_same_length_rejected(self):
        chain = AuditChain()
        for i in range(3):
            chain.append("ep", "C", f"real-{i}", {})
        key = b"out-of-process-key-32bytes-xxxxxx"
        cp = sign_checkpoint(chain, key)

        forged = AuditChain()
        for i in range(3):
            forged.append("ep", "C", f"evil-{i}", {})
        assert forged.verify()           # hash chain alone: PASSES
        assert not verify_checkpoint(forged, cp, key)  # signature: REJECTS


# ---------------------------------------------------------------------------
# SAFE — payload key 'prev_hash' does NOT collide with top-level field
# ---------------------------------------------------------------------------

class TestSafe_AuditPayloadInjectionImpossible:
    """JSON nesting ensures payload{'prev_hash': x} can't shadow top-level prev_hash."""

    def test_payload_with_prev_hash_key_still_verifies_correctly(self):
        chain = AuditChain()
        chain.append("ep", "actor", "action", {"prev_hash": "injected"})
        assert chain.verify(), (
            "Chain with {'prev_hash': ...} in payload should still verify "
            "(JSON nesting prevents field collision)"
        )
        # And the record's hash must differ from one without that key
        chain2 = AuditChain()
        chain2.append("ep", "actor", "action", {})
        assert chain._records[0].record_hash != chain2._records[0].record_hash


# ---------------------------------------------------------------------------
# SAFE — action-bound token rejects wrong action
# ---------------------------------------------------------------------------

class TestSafe_ActionBindingEnforced:
    """Action-bound tokens correctly reject wrong action or args_digest."""

    def test_action_bound_token_rejects_wrong_action(self):
        ta = TokenAuthority()
        ctx = ExecutionContext("ep", "a", "write", action="write_file", args_digest="abc")
        tok = ta.issue(ctx)
        assert ta.validate(tok.token_id, "write", "write_file", "abc")
        assert not ta.validate(tok.token_id, "write", "delete_file", "abc")

    def test_action_bound_token_rejects_wrong_digest(self):
        ta = TokenAuthority()
        ctx = ExecutionContext("ep", "a", "write", action="write_file", args_digest="abc")
        tok = ta.issue(ctx)
        assert not ta.validate(tok.token_id, "write", "write_file", "WRONG")

    def test_scope_only_token_accepts_any_action(self):
        """Documented: empty action = scope-only, no action binding."""
        ta = TokenAuthority()
        tok = ta.issue(ExecutionContext("ep", "a", "exec"))
        # This is the documented design — scope-only tokens are unrestricted.
        assert ta.validate(tok.token_id, "exec", "any_action", "")
        assert ta.validate(tok.token_id, "exec", "another_action", "")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
