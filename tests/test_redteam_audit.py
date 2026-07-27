"""Regression tests for the audit/kill TCB red-team (tamper-evidence + kill foundation)."""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path

from keel.kernel.anchor import Anchor, _sign, verify_anchor_sig
from keel.kernel.audit import AuditChain
from keel.kernel.kernel import Kernel
from keel.kernel.merkle import inclusion_proof, merkle_tree_hash, verify_inclusion
from keel.kernel.types import ExecutionContext, KillLevel


def test_kill_blocks_consume_of_an_outstanding_token():        # #9 HIGH (kill-evasion)
    k = Kernel()
    tok = k.authorize(ExecutionContext("ep", "a", "s"), quota=10)
    assert k.consume(tok, "s")
    k.trigger_kill(KillLevel.FREEZE, "incident")               # FREEZE does not revoke tokens...
    assert not any(k.consume(tok, "s") for _ in range(10))     # ...but consume must refuse anyway


def test_kill_check_is_evaluated_under_the_token_lock_before_deduct():   # C2 (kill<->spend TOCTOU)
    """The kill<->spend race: TokenAuthority.consume must evaluate the kill_check INSIDE its lock,
    immediately before the quota deduct, so a FREEZE that lands after the kernel's pre-check but before
    the deduct still refuses the spend AND does not burn quota."""
    from keel.kernel.tokens import TokenAuthority
    auth = TokenAuthority(secret=b"k", quota=5, ttl_sec=10**9)
    tok = auth.issue(ExecutionContext("ep", "a", "s"))
    # kill_check reports "kill active" exactly when consume() evaluates it under the lock.
    calls = {"n": 0}

    def kill_landed() -> bool:
        calls["n"] += 1
        return True

    assert auth.consume(tok.token_id, "s", 1, kill_check=kill_landed) is False
    assert calls["n"] == 1                                   # it was actually consulted
    assert auth.remaining_quota(tok.token_id) == 5           # and NO quota was burned by the refused spend
    # with no kill, the same spend goes through and the check is consulted (returns "not killed")
    assert auth.consume(tok.token_id, "s", 1, kill_check=lambda: False) is True
    assert auth.remaining_quota(tok.token_id) == 4


def test_spend_racing_a_freeze_is_refused_concurrently():    # C2 (kill<->spend TOCTOU, concurrent)
    """Stress the kill<->spend race directly: while four threads hammer consume() on a live token, another
    triggers FREEZE. The invariant: once the kill flag (`is_frozen`) is observably set, no consume that was
    issued while it was set may succeed — the in-lock kill_check (kernel._kill_active) closes the window
    where a spend completed after containment. We sample `is_frozen` BEFORE each consume (not a test-local
    flag set after trigger_kill) so a success that was legitimately decided pre-freeze is not miscounted."""
    import threading

    k = Kernel()
    tok = k.authorize(ExecutionContext("ep", "a", "s"), quota=100_000)
    stop = threading.Event()
    violations = []

    def spender() -> None:
        while not stop.is_set():
            frozen_before = k.kill.is_frozen
            ok = k.consume(tok, "s")
            # if the kill flag was ALREADY set when this consume began, it MUST be refused; a True here is
            # the TOCTOU (a spend deducted quota after containment was in force).
            if frozen_before and ok:
                violations.append(True)
            if k.kill.is_frozen and not ok:
                return                                       # confirmed refusal post-freeze -> done

    threads = [threading.Thread(target=spender) for _ in range(4)]
    for t in threads:
        t.start()
    k.trigger_kill(KillLevel.FREEZE, "incident")
    for t in threads:
        t.join(timeout=5.0)
    stop.set()
    assert k.kill.is_frozen
    assert not violations, "a spend succeeded though the FREEZE flag was already set (kill<->spend TOCTOU)"
    assert not k.consume(tok, "s")                            # and no spend succeeds once frozen


def test_concurrent_append_does_not_fork_the_chain():          # #4
    ch = AuditChain(Path(tempfile.mkdtemp()) / "a.jsonl")
    ch.append("e", "a", "genesis", {})

    def w():
        for _ in range(50):
            ch.append("e", "a", "x", {})

    ts = [threading.Thread(target=w) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(ch) == 401 and ch.verify()


def test_trigger_kill_returns_event_signalling_enforcer_failure():   # #10
    k = Kernel()
    k.kill.register_enforcer(lambda lvl, r: (_ for _ in ()).throw(RuntimeError("cut failed")))
    ev = k.trigger_kill(KillLevel.QUOTA_ZERO, "x")
    assert ev is not None and ev.enforcer_errors                # caller can detect a swallowed failure


def test_inclusion_proof_length_is_bound_to_m_n():             # #5 HIGH
    leaves = [f"l{i}".encode() for i in range(4)]
    root = merkle_tree_hash(leaves)
    p = inclusion_proof(3, leaves)
    assert verify_inclusion(leaves[3], 3, 4, p, root)
    assert not verify_inclusion(leaves[3], 3, 4, p[:-1], root)         # too short rejected
    assert not verify_inclusion(leaves[3], 3, 4, p + [b"x" * 32], root)  # too long rejected


def test_anchor_signature_is_not_malleable():                  # #6
    root_hex = merkle_tree_hash([b"a", b"b"]).hex()            # anchors carry the hex-string root
    sig = _sign(2, root_hex, "k")
    assert verify_anchor_sig(Anchor(2, root_hex, sig), "k")               # canonical root verifies
    assert not verify_anchor_sig(Anchor(2, root_hex.upper(), sig), "k")   # uppercased (malleable) rejected


def test_witness_reusing_the_log_key_is_not_an_independent_witness():   # #8
    from keel.kernel.witness import WitnessedCheckpoint, cosign, sign_log, verify_witnessed
    size = 4
    root = merkle_tree_hash([b"a", b"b"]).hex()
    log_key = b"log-operator-key-0123456789abcdef"
    wk = b"independent-witness-key-0123456789"
    # operator self-witnessing with its OWN log key must NOT satisfy a 1-witness quorum
    cp_self = WitnessedCheckpoint(size=size, root_hex=root, log_sig=sign_log(size, root, log_key),
                                  witness_sigs=[cosign(size, root, log_key)])
    assert verify_witnessed(cp_self, log_key, [log_key], min_witnesses=1) is False
    # an INDEPENDENT witness does count
    cp_ok = WitnessedCheckpoint(size=size, root_hex=root, log_sig=sign_log(size, root, log_key),
                                witness_sigs=[cosign(size, root, wk)])
    assert verify_witnessed(cp_ok, log_key, [wk], min_witnesses=1) is True


def test_verify_extends_returns_bool_for_size0_anchor():   # R6 LOW (verifier robustness)
    from keel.kernel.anchor import anchor, verify_extends
    from keel.kernel.merkle import MerkleLog
    key = b"k"
    a0 = anchor(MerkleLog(), key)                      # signed size-0 anchor over the empty log
    log = MerkleLog()
    for i in range(3):
        log.append(f"r{i}".encode())
    assert verify_extends(log, a0, key) is False       # size-0 anchor does not vouch for non-empty log
    assert verify_extends(MerkleLog(), a0, key) is True  # empty log matches empty anchor
    # a real anchor truncated to a shorter log is still fail-closed
    log2 = MerkleLog()
    for i in range(20):
        log2.append(f"r{i}".encode())
    a20 = anchor(log2, key)
    trunc = MerkleLog()
    for i in range(5):
        trunc.append(f"r{i}".encode())
    assert verify_extends(trunc, a20, key) is False


def test_trigger_kill_serializes_with_token_lock_no_dual_lock_toctou():
    """C2 (3-family re-audit): the kill FLAG SET must be serialized with consume()'s critical section on
    the SAME TokenAuthority lock, so a FREEZE cannot land between a consume's kill-check and its deduct."""
    import threading
    from keel.kernel.kernel import Kernel
    from keel.kernel.types import KillLevel

    k = Kernel()
    holding, release, kill_done = threading.Event(), threading.Event(), threading.Event()

    def hold_token_critsec():                 # stand in for an in-progress consume() holding the token lock
        with k.tokens._lock:
            holding.set()
            release.wait(3)

    def do_kill():
        holding.wait(3)
        k.trigger_kill(KillLevel.FREEZE, "race")   # must BLOCK on tokens._lock until released
        kill_done.set()

    t1 = threading.Thread(target=hold_token_critsec); t2 = threading.Thread(target=do_kill)
    t1.start(); t2.start()
    assert holding.wait(3)
    # while the token lock is held, the kill cannot be set (proves the serialization that closes the TOCTOU)
    assert not kill_done.wait(0.3), "trigger_kill set the kill WITHOUT the token lock — C2 TOCTOU still open"
    release.set()
    assert kill_done.wait(3), "trigger_kill never completed after the lock released"
    t1.join(3); t2.join(3)
    assert k.kill.is_frozen


# --- load_error: distinguish an UNREADABLE file from a CHAIN-INCONSISTENT one -----------------
# Regression for ~/keel_bugs.log finding [F] (opaque `verified=False` with no `reason=`): a keyless
# load()==False previously collapsed two genuinely-different failures into one bool — a file that
# could not be PARSED (malformed / mid-line-truncated JSONL, bad record shape, IO) vs a file that parsed
# cleanly but whose hash chain does not self-verify (a non-re-chained edit/insert/delete/reorder OR
# accidental corruption). `AuditChain.load_error` now names WHICH one, WITHOUT changing load()'s bool
# contract, so `keel verify` can print an honest `reason=`. Neither label asserts intent (chain_inconsistent
# is tamper-EVIDENT not tamper-PROOF; unreadable can be benign or adversarial — and a clean PREFIX
# truncation stays keyless-green, undetectable, so it is NOT flagged unreadable).
def _persisted_chain(path: Path, n: int = 3) -> AuditChain:
    c = AuditChain(path)
    for i in range(n):
        c.append(episode_id=f"e{i}", actor="AGENT", action="act", payload={"i": i})
    return c


def test_load_error_none_on_valid_chain(tmp_path: Path):
    p = tmp_path / "run.jsonl"
    _persisted_chain(p, 3)
    c = AuditChain(p)
    assert c.load_and_verify() is True
    assert c.load_error is None


def test_load_error_chain_inconsistent_on_non_rechained_edit(tmp_path: Path):
    import json
    p = tmp_path / "run.jsonl"
    _persisted_chain(p, 3)
    lines = p.read_text().splitlines()
    rec = json.loads(lines[1])
    rec["payload"] = {"i": 999}          # edit WITHOUT recomputing record_hash / downstream links
    lines[1] = json.dumps(rec)
    p.write_text("\n".join(lines) + "\n")
    c = AuditChain(p)
    assert c.load_and_verify() is False
    assert c.load_error == "chain_inconsistent"


def test_load_error_unreadable_on_malformed_json(tmp_path: Path):
    p = tmp_path / "corrupt.jsonl"
    p.write_text("{ this is not valid json\n")
    c = AuditChain(p)
    assert c.load_and_verify() is False
    assert c.load_error == "unreadable"


def test_load_error_unreadable_on_bad_record_shape(tmp_path: Path):
    import json
    p = tmp_path / "badshape.jsonl"
    p.write_text(json.dumps({"not": "a record"}) + "\n")   # valid JSON, wrong fields -> TypeError
    c = AuditChain(p)
    assert c.load_and_verify() is False
    assert c.load_error == "unreadable"


def test_load_error_none_on_empty_and_missing(tmp_path: Path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")               # a legitimately-empty chain verifies vacuously
    c = AuditChain(empty)
    assert c.load_and_verify() is True
    assert c.load_error is None
    # nonexistent path is writer-semantics True, not a load failure
    c2 = AuditChain(tmp_path / "missing.jsonl")
    assert c2.load_and_verify() is True
    assert c2.load_error is None


def test_load_error_resets_per_call(tmp_path: Path):
    # a failed load sets load_error; a subsequent successful load on the SAME object clears it
    bad = tmp_path / "bad.jsonl"; bad.write_text("garbage\n")
    good = tmp_path / "good.jsonl"; _persisted_chain(good, 2)
    c = AuditChain(bad)
    assert c.load_and_verify() is False and c.load_error == "unreadable"
    c.path = good
    assert c.load_and_verify() is True and c.load_error is None


# --- audit-serialization robustness: the "never fail to record" invariant (bugs.log #7) -------------

def test_hash_record_does_not_crash_on_a_non_encodable_payload_value():
    """The fail-closed audit chain must not crash mid-record on a non-JSON-encodable payload VALUE
    (bugs.log #7, deep-pass #20 Explore Obs A). A caller-supplied Decimal `amount` reaching a
    kernel.record() call would else raise TypeError inside _hash_record's json.dumps and crash the TCB —
    for a FINITE Decimal that torn-fails an already-happened spend (un-audited spend + exception to caller).

    Grounded pre-fix live: `json.dumps({"amount": Decimal("2")})` raises 'Object of type Decimal is not
    JSON serializable'. The default=str root fix stringifies any non-encodable VALUE instead of raising —
    an AVAILABILITY fix (record something, don't crash), not integrity against a hostile __str__.
    SCOPE: default= intercepts non-encodable VALUES only — a non-ENCODABLE dict key (object/tuple; int/bool/
    None/float keys are coerced by the encoder), a circular reference, or a value whose __str__ itself raises
    would still propagate; kernel record() payloads are flat str-keyed dicts, so the value case is the surface."""
    from decimal import Decimal

    ch = AuditChain(path=None)
    # a FINITE exotic (the path-a case), a non-finite exotic, and a plain custom object all record cleanly
    ch.append("ep", "kernel", "token_quota_consumed", {"amount": Decimal("2"), "ok": True})
    ch.append("ep", "kernel", "token_quota_denied", {"amount": Decimal("NaN"), "ok": False})
    ch.append("ep", "kernel", "x", {"blob": object()})
    # a non-finite FLOAT never crashed (json emits NaN) — pin that it still records, alongside the exotics
    ch.append("ep", "kernel", "y", {"amount": float("nan")})
    assert len(ch) == 4
    assert ch.verify() is True
    # default=str is a SERIALIZATION-layer robustness: the in-memory payload keeps the original object; the
    # stringified form appears only in the hashed/persisted bytes (see the round-trip test below for the
    # on-disk string). A string form is recorded (the record is never dropped/crashed); for an opaque object
    # that string is a process-local repr, not a stable forensic identity.
    from decimal import Decimal as _D
    assert ch.records()[0].payload["amount"] == _D("2")
    assert ch.records()[1].payload["amount"].is_nan()


def test_exotic_payload_round_trips_persist_load_verify(tmp_path: Path):
    """default=str is SELF-CONSISTENT across append -> persist -> load -> verify for an exotic value:
    persist writes the same stringified form _hash_record hashed, load reads it back as that str, and
    verify() re-hashes the str identically. A mid-write crash is impossible because the write no longer
    raises. This pins that the root fix does not break the on-disk chain's self-verification."""
    from decimal import Decimal

    p = tmp_path / "exotic.jsonl"
    c1 = AuditChain(p)
    c1.append("ep", "kernel", "token_quota_consumed", {"amount": Decimal("2.0"), "ok": True})
    c1.append("ep", "kernel", "token_quota_denied", {"amount": Decimal("-Infinity"), "ok": False})
    # reload from disk in a FRESH chain and verify the persisted, stringified records self-verify
    c2 = AuditChain(p)
    assert c2.load_and_verify() is True
    assert c2.load_error is None
    assert c2.records()[0].payload["amount"] == "2.0"
    assert c2.records()[1].payload["amount"] == "-Infinity"


def test_default_str_leaves_native_payload_hashes_byte_identical():
    """DETERMINISM PIN: default=str must fire ONLY for non-native values, so every JSON-native payload
    (the only shape any PRE-EXISTING chain contains — a non-native value used to crash on write) hashes to
    BYTE-IDENTICALLY the same record_hash it did before the fix, i.e. no cross-version verify regression.

    We assert the property that guarantees it: for native payloads json.dumps(..., default=str) produces the
    exact same bytes as without default=str, so _hash_record (which now always passes default=str) is
    unchanged on them. Cover the real audit payload shapes plus float NaN/inf (native, encoded as NaN/Infinity)."""
    import json

    natives = [
        {"token_id": "t", "scope": "src/**", "amount": 1, "ok": True},
        {"reason": "kill_active", "amount": 3, "ok": False},
        {"a": 1.5, "b": None, "c": [1, 2, {"d": "e"}], "nan": float("nan"), "inf": float("inf")},
        {},
    ]
    for payload in natives:
        with_default = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        without = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        assert with_default == without, f"default=str changed a NATIVE payload's bytes: {payload!r}"
