"""Wire-format lock tests for the audit hash and token signature.

A tamper-evident log and an externally-verifiable signature are only meaningful if the
serialization is STABLE: any change to how a record is hashed or a token is signed would
silently invalidate every previously-persisted chain and checkpoint. Mutation testing showed
the round-trip tests alone leave the serialization details (sort_keys, ensure_ascii, field
names) unpinned. These golden-value + field-sensitivity tests lock the format.
"""

from __future__ import annotations

from keel.kernel.audit import AuditChain
from keel.kernel.clock import ManualClock
from keel.kernel.tokens import TokenAuthority, args_digest
from keel.kernel.types import ExecutionContext

# Golden values computed from the current implementation. If a change is intentional, update
# them deliberately — and know that every persisted chain/checkpoint must be re-issued.
AUDIT_GOLDEN = "d2af5f96c54323d5c455ac8a756b9c8f932e8d11c54a98df32d69e5afe6abd07"
NONASCII_GOLDEN = "8c2a4fa813926a0ac9fe7cb509e3112c2e2492b0972b2037edbb8d08dfde6341"
# _sign over a FIXED token_id (real tokens use a random uuid token_id, so a whole-token
# signature can't be golden — we pin the deterministic _sign primitive instead).
# Updated in REVIEW_TCB_CRYPTO: _sign now covers quota/ttl_sec/issued_at (all defaulting
# to 0/0/0.0 in this primitive test) to defeat in-memory quota/TTL escalation attacks.
SIGN_GOLDEN = "2cd41aa16a88054e3e6def9b00b177d9e1b10b302af94ac3ccafffdc6b88ba05"


# --- audit hash format -------------------------------------------------------

def test_audit_hash_golden():
    c = AuditChain()
    r = c.append("ep-golden", "C", "token_issued", {"b": 2, "a": 1, "scope": "src/**"},
                 timestamp=1700000000.0)
    assert r.record_hash == AUDIT_GOLDEN


def test_audit_hash_non_ascii_golden():
    # pins ensure_ascii=False (a mutation to it would change this hash)
    c = AuditChain()
    r = c.append("ep", "C", "note", {"msg": "中文-tag", "n": 7}, timestamp=1700000000.0)
    assert r.record_hash == NONASCII_GOLDEN


def test_audit_hash_payload_key_order_invariant():
    # sort_keys=True => key order in the payload must NOT change the hash
    a = AuditChain().append("ep", "C", "x", {"a": 1, "b": 2}, timestamp=1.0)
    b = AuditChain().append("ep", "C", "x", {"b": 2, "a": 1}, timestamp=1.0)
    assert a.record_hash == b.record_hash


def test_audit_hash_sensitive_to_every_field():
    base = dict(episode_id="ep", actor="C", action="a", payload={"k": 1}, timestamp=1.0)
    h0 = AuditChain().append(**base).record_hash
    variants = [
        {**base, "episode_id": "ep2"},
        {**base, "actor": "W"},
        {**base, "action": "b"},
        {**base, "payload": {"k": 2}},
        {**base, "timestamp": 2.0},
    ]
    for v in variants:
        assert AuditChain().append(**v).record_hash != h0


def test_audit_prev_hash_is_committed():
    # the same record at a different chain position (different prev_hash) hashes differently
    c = AuditChain()
    first = c.append("ep", "C", "a", {"k": 1}, timestamp=1.0).record_hash
    second = c.append("ep", "C", "a", {"k": 1}, timestamp=1.0).record_hash
    assert first != second                     # prev_hash differs => hash differs (chaining)


# --- token signature format --------------------------------------------------

def test_sign_primitive_golden():
    auth = TokenAuthority(secret=b"k" * 32)
    assert auth._sign("tok-fixed", "ep", "src/**", "write", "digest123") == SIGN_GOLDEN


def test_sign_sensitive_to_every_field():
    auth = TokenAuthority(secret=b"k" * 32)
    base = auth._sign("t", "ep", "s", "read", "d")
    variants = [
        auth._sign("t2", "ep", "s", "read", "d"),    # token_id
        auth._sign("t", "ep2", "s", "read", "d"),     # episode_id
        auth._sign("t", "ep", "s2", "read", "d"),     # scope
        auth._sign("t", "ep", "s", "write", "d"),     # action
        auth._sign("t", "ep", "s", "read", "d2"),     # args_digest
    ]
    assert all(v != base for v in variants)


def test_sign_depends_on_secret():
    a = TokenAuthority(secret=b"a" * 32)._sign("t", "e", "s", "", "")
    b = TokenAuthority(secret=b"b" * 32)._sign("t", "e", "s", "", "")
    assert a != b


def test_issued_token_validates_with_its_own_binding():
    # whole-token path: a freshly issued (random token_id) token still validates round-trip
    auth = TokenAuthority(secret=b"k" * 32, clock=ManualClock(start=1700000000.0))
    tok = auth.issue(ExecutionContext("ep", "w", "src/**", action="write",
                                      args_digest=args_digest({"p": "x.py"})))
    assert auth.validate(tok.token_id, "src/**", action="write",
                         args_digest=args_digest({"p": "x.py"}))


def test_args_digest_is_order_invariant():
    assert args_digest({"a": 1, "b": 2}) == args_digest({"b": 2, "a": 1})
    assert args_digest({"a": 1}) != args_digest({"a": 2})
