"""Append-only, hash-chained audit log.

Every record commits to the previous record's hash (SHA-256), so a retroactive edit by someone who does
NOT re-chain, or accidental corruption, breaks the chain and is caught by verify(). Optionally persisted
as JSONL. Ported from twin_shadow.audit.chain (tested).

HONEST GUARANTEE (audit/kill red-team): ``verify()`` is a KEYLESS self-CONSISTENCY check. It is NOT
tamper-PROOF against an adversary who knows this code (Kerckhoffs): such an attacker can edit a record,
re-hash the whole chain forward with the public ``_hash_record``, and ``verify()`` still passes; likewise
a tail-truncation (a prefix of a valid chain is itself a valid chain) and full deletion (an empty chain
verifies) are NOT detected here. Detecting THOSE requires the out-of-process, key-bound layer that
already exists but is OPT-IN: an HMAC-signed checkpoint (``signing.external_verify``) that commits to the
head AND the length, and a Merkle ``anchor`` append-only-extension proof (``anchor.py``) — with witness cosigning
(``witness.py``) additionally defeating a split-view. (Truncation/deletion/rewrite are caught by the
checkpoint+anchor, not by witness alone.) Security-critical verification (promotion gates, incident response) MUST use that
attested path, not bare ``verify()``. DISCLOSED GAP: the built-in ``keel.eval.promotion.PromotionGate`` currently
reads bare keyless ``verify()`` (via ``RunReport.audit_verified``, set from ``kernel.verify()``) and does NOT yet
consume a checkpoint/anchor — so a tail-truncation or a re-chained rewrite, which keyless ``verify()`` passes, would be
PROMOTED, not quarantined, unless you wire the attested path into your promotion/incident flow yourself. See docs/TAMPER_EVIDENCE.md.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

from keel.kernel.redact import redact_payload
from keel.kernel.types import AuditRecord

_ZERO = "0" * 64


class AuditChain:
    """Append-only tamper-evident log."""

    def __init__(self, path: Path | str | None = None, *, redact: bool = True) -> None:
        self.path = Path(path) if path is not None else None
        self._records: list[AuditRecord] = []
        self._tail_hash = _ZERO
        # WHY the last load() returned False, or None if it succeeded / has not run. load() collapses two
        # genuinely-different failures into its bool return: a file that could not be PARSED at all
        # (malformed JSONL / bad record shape / OSError -> "unreadable") vs a file that parsed cleanly but
        # whose hash chain does not self-verify (a non-re-chained edit/insert/delete/reorder OR accidental
        # in-place corruption -> "chain_inconsistent"). Neither label asserts intent — "chain_inconsistent"
        # is tamper-EVIDENT, not tamper-PROOF (see verify()'s HONEST GUARANTEE); "unreadable" means the JSONL
        # could not be parsed (a malformed / MID-LINE-truncated line, benign or adversarial). NOTE a CLEAN
        # prefix truncation at a line boundary leaves a valid prefix that still self-verifies -> load()==True,
        # NO load_error (the documented keyless-undetectable case) — it is NOT reported as "unreadable". This
        # attribute lets a caller (cmd_verify) report an honest `reason=` diagnosing WHICH detected failure
        # occurred without changing load()'s bool contract.
        self._load_error: str | None = None
        # append() does a read-modify-write of _tail_hash; without this lock concurrent appends read the
        # same prev_hash and FORK the chain (audit/kill red-team #4 — corruption, though fail-closed).
        self._lock = threading.Lock()
        # scrub high-confidence secrets from payloads before they are hashed/persisted, so the
        # tamper-evident log can't become a secrets sink. Deterministic, so the chain still verifies.
        self._redact = redact

    @property
    def tail_hash(self) -> str:
        return self._tail_hash

    @property
    def load_error(self) -> str | None:
        """WHY the last :meth:`load` returned False, or ``None`` if it passed / never ran.

        One of ``"unreadable"`` (the JSONL could not be parsed — malformed line / bad record shape /
        OSError) or ``"chain_inconsistent"`` (parsed, but the keyless hash-chain self-check failed).
        A SUCCESSFUL load (incl. a vacuously-consistent empty or nonexistent-path chain) leaves this
        ``None``. It refines only the FALSE verdict; it does not itself attest anything (a keyless
        ``load()==True`` still cannot detect a re-chained forge or tail-truncation — that needs the
        signed checkpoint/anchor). See :meth:`load`."""
        return self._load_error

    def records(self) -> list[AuditRecord]:
        return list(self._records)

    @staticmethod
    def _hash_record(record: AuditRecord) -> str:
        # default=str HARDENS the AVAILABILITY of the "the fail-closed audit chain must not fail to record"
        # invariant against the realistic crash surface: a payload VALUE json cannot natively encode (an exotic
        # numeric like Decimal, a datetime/Path/set/bytes, or any custom object) is stringified rather than
        # raising TypeError and crashing the TCB mid-record (bugs.log #7 — a caller-supplied Decimal `amount`
        # reaching kernel.record() would else torn-fail an already-happened spend). It is an AVAILABILITY fix,
        # NOT a value-INTEGRITY guarantee: it records SOME string for a non-native value, but a hostile object's
        # __str__ can misrepresent it, and — since default=str always yields a JSON STRING — an exotic collides
        # with the native string of the same text (Decimal("1") and "1" both hash as "1"; type-erasure is a
        # value-integrity non-goal), though it can NOT masquerade as a native NON-string type ("1" hashes unlike
        # int 1. For Decimal — the #7 vector — str()!=repr(), so it records differently here than at the finiteness
        # guard's repr(amount) path; other exotics may have str()==repr()).
        # Enforcing the `amount:int` contract is a SEPARATE pre-existing concern (bugs.log #8) that this fix no
        # longer masks with an incidental crash.
        # SCOPE of what default= does NOT catch (so it is not "any conceivable json.dumps input"): non-ENCODABLE
        # dict KEYS (an object/tuple key — but int/bool/None/float keys are COERCED to str by the encoder, not
        # raised), a circular reference, and a value whose __str__ ITSELF raises — all still propagate. Kernel
        # record() payloads are flat str-keyed dicts, so the non-native VALUE case (the #7 vector) is the crash
        # surface this closes. It is DETERMINISM-PRESERVING: default= fires ONLY for a value the encoder can't
        # handle, so for every JSON-native payload (str/int/float incl. NaN/inf/bool/None/list/dict — and no
        # persisted chain can hold anything else: JSON has no exotic types and append used to crash on one) the
        # bytes — and thus the hash — are BYTE-IDENTICAL to before, so existing chains verify unchanged. For an
        # exotic value with a STABLE __str__ (Decimal — the #7 vector — is pure) it is self-consistent across
        # append->persist->load->verify: persist writes the same str, load reads it back as that str, verify()
        # re-hashes the str identically. (_hash_record and _persist call str() SEPARATELY, so a NON-deterministic
        # or mutating __str__ would decouple the hashed and persisted forms -> verify() fails CLOSED when the
        # persisted chain is reloaded — an availability failure, not a silent forge (such a __str__ is a disclosed
        # non-goal; it can also desync a same-process in-memory verify() from disk, but a reloaded chain still
        # fails closed).) It runs AFTER redaction (append() redacts the payload before hashing) so default=str does
        # not SKIP redaction — but redaction only scrubs str VALUES (a pre-existing limitation the fix does not
        # touch). Because default=str turns a non-encodable value from a crash into a durable string, a value that
        # is non-str AND non-encodable AND secret-shaped (secret-named key or secret __str__) would now PERSIST
        # where it previously crashed — a narrow durability change orthogonal to the #7 numeric-`amount` vector,
        # noted here for honesty; it is not a redaction bypass (redaction runs first and is str-scoped either way).
        body = json.dumps(
            {
                "episode_id": record.episode_id,
                "actor": record.actor,
                "action": record.action,
                "payload": record.payload,
                "timestamp": record.timestamp,
                "prev_hash": record.prev_hash,
            },
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        # surrogatepass: an attacker-supplied surrogate codepoint (e.g. \ud800) must not crash
        # the hash; for all non-surrogate input the bytes (and thus the hash) are unchanged.
        return hashlib.sha256(body.encode("utf-8", "surrogatepass")).hexdigest()

    def append(
        self,
        episode_id: str,
        actor: str,
        action: str,
        payload: dict[str, Any] | None = None,
        timestamp: float | None = None,
    ) -> AuditRecord:
        ts = timestamp if timestamp is not None else time.time()
        safe_payload = payload or {}
        if self._redact:
            safe_payload = redact_payload(safe_payload)
        # The read of _tail_hash, the persist, and the advance must be ATOMIC, or concurrent appends fork
        # the chain on a shared prev_hash (#4).
        with self._lock:
            record = AuditRecord(
                episode_id=episode_id,
                actor=actor,
                action=action,
                payload=safe_payload,
                timestamp=ts,
                prev_hash=self._tail_hash,
            )
            record.record_hash = self._hash_record(record)
            # Persist BEFORE advancing in-memory state: if the durable write fails, the in-memory chain
            # must not move ahead of disk (else later records build on a record the disk never received,
            # leaving the on-disk chain permanently unverifiable).
            if self.path:
                self._persist(record)
            self._tail_hash = record.record_hash
            self._records.append(record)
            return record

    def _persist(self, record: AuditRecord) -> None:
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # default=str MUST mirror _hash_record's so that, for a STABLE __str__, the PER-VALUE stringified form of an
        # exotic payload matches what _hash_record hashed (a mutating/non-deterministic __str__ instead fails closed
        # on reload — see _hash_record). (The two json.dumps produce different FULL lines — _persist omits sort_keys
        # and adds record_hash — so this is NOT full-line byte-equality, and NOT equality between the _hash_record
        # and _persist dumps; it is that each stringified VALUE agrees, else the reloaded value would re-hash
        # differently and fail verify().) Without it here, an exotic payload would hash OK (append) then crash the
        # durable write (bugs.log #7). For a native payload default= never fires, so the persisted bytes are
        # identical to what this method wrote BEFORE this change (same-as-pre-fix, not any cross-dump equality).
        line = json.dumps(
            {
                "episode_id": record.episode_id,
                "actor": record.actor,
                "action": record.action,
                "payload": record.payload,
                "timestamp": record.timestamp,
                "prev_hash": record.prev_hash,
                "record_hash": record.record_hash,
            },
            ensure_ascii=False,
            default=str,
        )
        with self.path.open("a", encoding="utf-8", errors="surrogatepass") as f:
            f.write(line + "\n")

    def verify(self) -> bool:
        """True iff the in-memory chain is internally CONSISTENT — a KEYLESS self-check.

        This is tamper-EVIDENT, not tamper-PROOF. It CATCHES a non-re-chained edit, insert,
        mid-chain delete, or reorder (a payload edit trips the local ``record_hash`` recompute;
        an insert/delete/reorder trips the ``prev_hash`` forward link). It does
        NOT catch a re-chained rewrite (edit one record and recompute its hash plus every
        hash downstream — a partial re-chain suffices, a full wholesale forge is just the
        limiting case), a tail-truncation, or a full deletion (an empty chain verifies
        vacuously) — see this module's HONEST GUARANTEE docstring.
        Security-critical verification MUST use the attested, key-bound path
        (``signing.external_verify`` / ``anchor``), not bare ``verify()``."""
        prev = _ZERO
        for record in self._records:
            if record.prev_hash != prev:
                return False
            expected = self._hash_record(
                AuditRecord(
                    episode_id=record.episode_id,
                    actor=record.actor,
                    action=record.action,
                    payload=record.payload,
                    timestamp=record.timestamp,
                    prev_hash=record.prev_hash,
                )
            )
            if expected != record.record_hash:
                return False
            prev = record.record_hash
        return True

    def load(self) -> bool:
        """Reload records from disk; returns True iff the chain verifies after load.

        A corrupt / truncated / malicious JSONL line yields False (not an exception), so a caller —
        and external_verify — treat 'unreadable' the same as 'does not verify' (F4). On a False
        return, :attr:`load_error` records WHICH failure it was ("unreadable" vs "chain_inconsistent")
        so a diagnostic caller can tell a file that could not be parsed (malformed / mid-line-truncated)
        apart from a chain that parsed but does not self-verify; the bool return itself is unchanged."""
        self._load_error = None
        if not self.path or not self.path.exists():
            return True
        self._records.clear()
        self._tail_hash = _ZERO
        try:
            with self.path.open(encoding="utf-8", errors="surrogatepass") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    record = AuditRecord(**data)
                    self._records.append(record)
                    self._tail_hash = record.record_hash
        except (json.JSONDecodeError, TypeError, ValueError, OSError):
            # the JSONL could not be parsed at all (malformed line / bad record shape / IO) — distinct
            # from a file that parsed but whose hash chain does not self-verify (handled just below).
            self._load_error = "unreadable"
            return False
        ok = self.verify()
        if not ok:
            # parsed cleanly, but the keyless self-check failed: a non-re-chained edit/insert/delete/
            # reorder (tamper-EVIDENT) OR accidental in-place corruption. Not an intent claim.
            self._load_error = "chain_inconsistent"
        return ok

    load_and_verify = load

    def __len__(self) -> int:
        return len(self._records)
