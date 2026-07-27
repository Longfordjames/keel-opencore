"""Pure-stdlib diff between two AuditChain snapshots with chain-break detection."""

from __future__ import annotations

from dataclasses import dataclass, field

from keel.kernel.types import AuditRecord

_ZERO_HASH = "0" * 64


@dataclass
class AuditDiff:
    added: list[AuditRecord]       # records in `new` not in `old` (by record_hash)
    removed: list[AuditRecord]     # records in `old` not in `new` (by record_hash)
    chain_extended: bool           # True if old tail_hash appears as prev_hash in new records
    chain_broken: bool             # True if old records are present but old tail is not linked
    old_size: int
    new_size: int
    delta_size: int                # new_size - old_size
    action_delta: dict[str, int]   # action -> net count change (added - removed per action)


def old_tail_hash(records: list[AuditRecord]) -> str:
    """Returns the record_hash of the last record, or the zero hash if empty."""
    if not records:
        return _ZERO_HASH
    return records[-1].record_hash


def audit_diff(old_records: list[AuditRecord], new_records: list[AuditRecord]) -> AuditDiff:
    """Compare two AuditChain snapshots and return an AuditDiff."""
    old_hashes: set[str] = {r.record_hash for r in old_records}
    new_hashes: set[str] = {r.record_hash for r in new_records}

    added = [r for r in new_records if r.record_hash not in old_hashes]
    removed = [r for r in old_records if r.record_hash not in new_hashes]

    # chain_extended: old is non-empty AND the old tail's record_hash equals
    # the prev_hash of the first record in `added`.
    if old_records and added:
        tail = old_records[-1].record_hash
        chain_extended = added[0].prev_hash == tail
    else:
        chain_extended = False

    # chain_broken: old is non-empty, added is non-empty, chain is NOT extended,
    # AND at least one old record is still present in new (partial rewrite).
    if old_records and added and not chain_extended:
        any_old_remaining = bool(old_hashes & new_hashes)
        chain_broken = any_old_remaining
    else:
        chain_broken = False

    # action_delta: count occurrences per action in added minus removed
    from collections import Counter  # stdlib, loaded lazily per project convention
    added_counts: Counter[str] = Counter(r.action for r in added)
    removed_counts: Counter[str] = Counter(r.action for r in removed)
    all_actions = set(added_counts) | set(removed_counts)
    action_delta = {
        action: added_counts[action] - removed_counts[action]
        for action in all_actions
        if added_counts[action] - removed_counts[action] != 0
    }

    old_size = len(old_records)
    new_size = len(new_records)

    return AuditDiff(
        added=added,
        removed=removed,
        chain_extended=chain_extended,
        chain_broken=chain_broken,
        old_size=old_size,
        new_size=new_size,
        delta_size=new_size - old_size,
        action_delta=action_delta,
    )
