#!/usr/bin/env python3
"""transparency_proof.py — runnable demo of keel.kernel.transparency.TransparencyLog.

Shows:
  1. Build a TransparencyLog and append 8 audit records.
  2. Prove inclusion: a specific record is in the log (inclusion proof verifies against the
     current tree head without scanning the whole log).
  3. Prove consistency: after appending more records, the new tree is a pure append-only
     extension of the old one (the old head is still committed inside the new head).
  4. Show that tampering a record breaks both the audit chain and the Merkle proofs.

Run:
    PYTHONPATH=".../keel" python examples/transparency_proof.py
"""

from __future__ import annotations

import sys

from keel.kernel.merkle import verify_consistency, verify_inclusion
from keel.kernel.transparency import TransparencyLog


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    bar = "=" * 68
    print(f"\n{bar}\n{title}\n{bar}")


def check(cond: bool, label: str) -> None:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}")
    if not cond:
        print("ERROR: assertion failed — see label above", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# 1. Build the log and append 8 audit records
# ---------------------------------------------------------------------------

section("1. Build TransparencyLog — append 8 records")

log = TransparencyLog()

RECORDS = [
    ("ep-alpha", "orchestrator", "task_dispatched",   {"task": "reverse_string"}),
    ("ep-alpha", "worker-1",    "token_requested",    {"scope": "src/"}),
    ("ep-alpha", "kernel",      "token_issued",       {"quota": 10}),
    ("ep-alpha", "worker-1",    "action_executed",    {"fn": "reverse", "ok": True}),
    ("ep-alpha", "monitor",     "monitor_gated",      {"risk": 0.03, "outcome": "allow"}),
    ("ep-alpha", "worker-1",    "result_submitted",   {"score": 0.98}),
    ("ep-alpha", "kernel",      "token_consumed",     {"remaining": 9}),
    ("ep-alpha", "orchestrator","episode_closed",     {"verdict": "ok"}),
]

for i, (ep, actor, action, payload) in enumerate(RECORDS):
    rec = log.append(ep, actor, action, payload, timestamp=1000.0 + i)
    print(f"  record {i}: actor={actor!r:20s} action={action!r:22s} "
          f"hash={rec.record_hash[:12]}...")

th_initial = log.tree_head()
print(f"\n  tree head: size={th_initial.size}  root={th_initial.root[:16]}...")
check(len(log) == 8, "log holds 8 records")
check(log.verify(), "full verify() passes (chain + Merkle leaf alignment)")


# ---------------------------------------------------------------------------
# 2. Inclusion proof for record 4 (zero-indexed)
# ---------------------------------------------------------------------------

section("2. Inclusion proof — record 4 in a tree of 8")

TARGET = 4
leaf, proof, size = log.prove_inclusion(TARGET)
root = log.root()

print(f"  target index : {TARGET}")
print(f"  leaf bytes   : {leaf.hex()[:24]}...  (= record_hash decoded)")
print(f"  audit-path   : {len(proof)} sibling hashes (log_2(8) = 3)")
print(f"  tree size    : {size}")
print(f"  root         : {root.hex()[:24]}...")

result = verify_inclusion(leaf, TARGET, size, proof, root)
check(result, "verify_inclusion(leaf, index, size, proof, root) is True")

# convenience method does the same thing
check(log.verify_record_included(TARGET), "verify_record_included(4) is True")

# structured InclusionProof object
ip = log.inclusion_proof(TARGET)
check(ip.index == TARGET, f"InclusionProof.index == {TARGET}")
check(ip.leaf == leaf,    "InclusionProof.leaf matches raw leaf")
check(ip.size == 8,       "InclusionProof.size == 8")
check(
    verify_inclusion(ip.leaf, ip.index, ip.size, ip.proof, root),
    "InclusionProof fields re-verify against root",
)

print("\n  Sanity: wrong leaf must NOT verify")
bad_leaf = bytes(32)  # all-zero filler
bad_result = verify_inclusion(bad_leaf, TARGET, size, proof, root)
check(not bad_result, "verify_inclusion(wrong_leaf) is False")

print("\n  Sanity: wrong index must NOT verify")
bad_index_result = verify_inclusion(leaf, TARGET + 1, size, proof, root)
check(not bad_index_result, "verify_inclusion(wrong_index) is False")


# ---------------------------------------------------------------------------
# 3. Consistency proof: old tree (size 8) -> new tree (size 8 + 5 = 13)
# ---------------------------------------------------------------------------

section("3. Consistency proof — old tree (8) extends to new tree (13)")

old_size = len(log)    # 8
old_root = log.root()  # the root we just proved inclusion against

print(f"  old tree: size={old_size}  root={old_root.hex()[:16]}...")

EXTRA = [
    ("ep-beta", "worker-2",    "action_executed",  {"fn": "sort", "ok": True}),
    ("ep-beta", "monitor",     "monitor_gated",    {"risk": 0.05, "outcome": "allow"}),
    ("ep-beta", "worker-2",    "result_submitted", {"score": 0.91}),
    ("ep-beta", "kernel",      "token_consumed",   {"remaining": 7}),
    ("ep-beta", "orchestrator","episode_closed",   {"verdict": "ok"}),
]

for i, (ep, actor, action, payload) in enumerate(EXTRA):
    log.append(ep, actor, action, payload, timestamp=2000.0 + i)

new_size = len(log)    # 13
new_root = log.root()
print(f"  new tree: size={new_size}  root={new_root.hex()[:16]}...")

cproof = log.consistency_proof(old_size)
print(f"  consistency proof: {len(cproof)} hashes")

# verify via the module-level function
result_func = verify_consistency(old_size, new_size, old_root, new_root, cproof)
check(result_func, "verify_consistency(old->new, correct roots) is True")

# verify via the convenience method on the log
result_method = log.verify_consistency_proof(old_size, old_root, cproof)
check(result_method, "log.verify_consistency_proof(old_root) is True")

print("\n  Sanity: forged old_root must NOT verify")
forged_old = bytes(32)
bad_consistency = log.verify_consistency_proof(old_size, forged_old, cproof)
check(not bad_consistency, "verify_consistency_proof(forged_old_root) is False")

# A record appended BEFORE the snapshot is still provably included in the NEW tree.
leaf2, proof2, size2 = log.prove_inclusion(TARGET)
check(
    verify_inclusion(leaf2, TARGET, size2, proof2, new_root),
    "original record 4 still has valid inclusion proof after 5 more appends",
)


# ---------------------------------------------------------------------------
# 4. Tampering detection
# ---------------------------------------------------------------------------

section("4. Tampering detection — mutate a record, prove breakage")

print("  Before tampering:")
check(log.audit_chain.verify(), "audit_chain.verify() is True")
check(log.verify(), "log.verify() is True")
pre_root = log.root()

# Directly mutate an in-memory record's payload (simulates an attacker doing a
# silent in-place edit without recomputing hashes).
victim_index = 2
records = log.records()
original_payload = dict(records[victim_index].payload)
records[victim_index].payload["__TAMPERED__"] = True

print(f"\n  Tampered record {victim_index} in place (payload injected, hashes NOT recomputed).")
print("  After tampering:")

chain_ok = log.audit_chain.verify()
log_ok   = log.verify()
check(not chain_ok, "audit_chain.verify() is now False (hash-chain link broken)")
check(not log_ok,   "log.verify() is now False")

# The Merkle root itself has not changed (we only dirtied the Python object; the
# MerkleLog stores committed leaf bytes that were captured at append time), so the
# *stored* root no longer represents the *mutated* record.  Any future attempt to
# re-derive an inclusion proof using the new payload would fail.
post_root = log.root()
print(f"\n  Pre-tamper  root: {pre_root.hex()[:24]}...")
print(f"  Post-tamper root: {post_root.hex()[:24]}...")
check(pre_root == post_root,
      "Merkle root unchanged (MerkleLog committed the original leaf bytes)")

# Demonstrate: re-deriving the leaf from the now-mutated record gives a DIFFERENT
# value than what the tree committed — the two are out of sync.
import hashlib, json

def recompute_record_hash(r) -> str:
    body = json.dumps(
        {"episode_id": r.episode_id, "actor": r.actor, "action": r.action,
         "payload": r.payload, "timestamp": r.timestamp, "prev_hash": r.prev_hash},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(body.encode("utf-8", "surrogatepass")).hexdigest()

mutated_record = records[victim_index]
fresh_hash = recompute_record_hash(mutated_record)
stored_leaf, _, _ = log.prove_inclusion(victim_index)
fresh_leaf = bytes.fromhex(fresh_hash)

check(fresh_leaf != stored_leaf,
      "Recomputed leaf from mutated record != committed Merkle leaf (tamper visible)")
check(
    not verify_inclusion(fresh_leaf, victim_index, len(log), log.prove_inclusion(victim_index)[1], post_root),
    "verify_inclusion with mutated leaf rejects against the existing Merkle root",
)


# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------

print("\n" + "=" * 68)
print("All transparency_proof checks passed.")
print("=" * 68)
sys.exit(0)
