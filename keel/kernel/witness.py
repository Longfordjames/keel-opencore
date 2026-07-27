"""Witness / gossip co-signatures for transparency-log tree heads.

WHY THIS EXISTS: THE SPLIT-VIEW PROBLEM
----------------------------------------
``keel.kernel.signing`` produces a self-attested ``Checkpoint(size, root, log_sig)``.
A single log can show *different* tree heads to different verifiers — the operator signs
each head on demand, so Alice sees head H₁ and Bob sees head H₂, and neither can tell
they disagree without talking to each other. This is *split-view* (also called equivocation
or a fork attack on a transparency log).

Certificate Transparency (RFC 9162 §7 / the original RFC 6962 gossip work) addresses
this via the *gossip* protocol: a verifier that fetches a Signed Certificate Timestamp
asks *other verifiers* which SCTs they have seen. If two honest parties saw conflicting
heads they can prove the log misbehaved.

A more direct defence — and the one Rekor / Sigstore's tlog-tiles / the Sunlight spec
adopt — is a *witness*: an independent third party that **co-signs** a tree head it has
received from the log. Because the witness is out-of-process and (critically) outside the
log operator's trust domain, the operator must present the **same** head to both the
witness and the verifier. If the operator tried to show Alice head H₁ and have witness W
co-sign H₂, Alice's client would see that W's co-signature is over H₂ ≠ H₁ and reject it.

A single independent witness co-signature materially defeats split-view; requiring ≥2
distinct witnesses makes it far harder — the operator would have to collude with all of
them.

REFERENCES
----------
* RFC 6962  §5.3 — CT gossip (first formalisation of the split-view problem)
* RFC 9162  §7   — updated CT gossip & split-view definition
* Rekor transparency log witnessing:
  https://docs.sigstore.dev/logging/overview/ (Sigstore / Rekor)
  https://github.com/transparency-dev/witness  (reference Go implementation)
* Sunlight / tlog-tiles witness spec:
  https://github.com/C2SP/C2SP/blob/main/tlog-witness.md
* R. Laurie et al., "RFC 9162: Certificate Transparency Version 2.0", 2021.

EXTERNAL-TIME NOTE (RFC 3161 TSA INTEGRATION)
----------------------------------------------
A self-attested checkpoint carries ``ts = time.time()`` from the *writer's* own clock, so
the writer can backdate it. To pin the tree head to an independently asserted wall-clock
time, route the Merkle root through the ``keel.kernel.timestamp.TSAClient`` seam:

    from keel.kernel.timestamp import TSAClient
    tsa = TSAClient(url="https://freetsa.org/tsr")            # keel-pro subclass
    token = tsa.request_timestamp(root_hex)                    # sends digest only
    # token.time is signed by the TSA; token.token is the DER blob for offline verify

Store ``token`` alongside the ``WitnessedCheckpoint``. A verifier re-verifies the DER
token against the TSA's certificate chain (via ``cryptography`` / ``rfc3161ng`` in
keel-pro) and checks ``token.digest == root_hex``. Because the TSA key is independent
of both the log operator and the witnesses, this closes the backdating gap that
``WitnessedCheckpoint`` alone does not address.

The split-view defence (this module) and the backdating defence (RFC 3161 TSA) are
orthogonal and compose simply: ``WitnessedCheckpoint`` carries the witness co-signatures;
a parallel ``TimestampToken`` from ``TSAClient`` pins the same root_hex to real time.

PURE STDLIB — HMAC-SHA256 only.  No third-party imports.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import warnings
from dataclasses import dataclass, field

from keel.kernel.merkle import MerkleLog, verify_consistency

__all__ = [
    "Witness",
    "WitnessLogState",
    "WitnessSignature",
    "WitnessedCheckpoint",
    "checkpoint_hash",
    "cosign",
    "cosign_checked",
    "sign_log",
    "verify_cosignature",
    "verify_witnessed",
]

# Domain tag: prevents a witness co-signature from being confused with any other HMAC
# produced under the same key (e.g. a capability token, an anchor HMAC).
_WITNESS_DOMAIN = "keel.witness.cosign.v1"


def _coerce_key(key: bytes | str) -> bytes:
    return key.encode("utf-8") if isinstance(key, str) else key


# ---------------------------------------------------------------------------
# Message canonical form
# ---------------------------------------------------------------------------

def _cosign_message(
    size: int,
    root_hex: str,
    *,
    origin: str = "",
    prev: str = "",
) -> bytes:
    """Canonical bytes a witness signs: deterministic JSON over (domain, origin, prev, size, root).

    Using sorted-key JSON (same pattern as ``keel.kernel.signing``) ensures that
    signer and verifier serialise identically regardless of dict ordering.
    ``origin`` binds the co-signature to one transparency log so it cannot be replayed
    across logs with the same (size, root) pair.
    ``prev`` is the hex SHA-256 of the prior checkpoint's canonical body (``""`` at genesis).
    """
    body = json.dumps(
        {
            "domain": _WITNESS_DOMAIN,
            "origin": origin,
            "prev": prev,
            "root": root_hex,
            "size": size,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return body.encode("utf-8")


def checkpoint_hash(
    origin: str,
    size: int,
    root_hex: str,
    *,
    prev: str = "",
) -> str:
    """SHA-256 (hex) of the canonical witness co-sign body — feed as ``prev`` of the next checkpoint."""
    return hashlib.sha256(_cosign_message(size, root_hex, origin=origin, prev=prev)).hexdigest()


# ---------------------------------------------------------------------------
# WitnessSignature
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WitnessSignature:
    """A co-signature by one witness over a (size, root) tree head.

    ``size``      — the tree-head leaf count the witness saw.
    ``root_hex``  — the tree-head Merkle root (hex) the witness saw.
    ``key_id``    — an opaque identifier for the witness key (e.g. a hex fingerprint
                    of the key material).  Used to distinguish witnesses in a set;
                    two ``WitnessSignature`` objects with the same ``key_id`` are
                    treated as coming from the *same* witness regardless of whether
                    they carry the same or different HMAC values.
    ``mac``       — HMAC-SHA256(key, canonical_message(size, root_hex)), as hex.
    """

    size: int
    root_hex: str
    key_id: str
    mac: str

    def to_dict(self) -> dict:
        return {
            "size": self.size,
            "root_hex": self.root_hex,
            "key_id": self.key_id,
            "mac": self.mac,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WitnessSignature":
        return cls(
            size=int(d["size"]),
            root_hex=str(d["root_hex"]),
            key_id=str(d["key_id"]),
            mac=str(d["mac"]),
        )


# ---------------------------------------------------------------------------
# cosign / verify_cosignature
# ---------------------------------------------------------------------------

def _key_fingerprint(key: bytes) -> str:
    """A short, deterministic identifier for a key: the first 16 hex chars of SHA-256."""
    return hashlib.sha256(key).hexdigest()[:16]


# Private HMAC co-sign implementation (no rollback/fork/consistency checks).
def _cosign_raw(
    size: int,
    root_hex: str,
    key: bytes | str,
    *,
    origin: str = "",
    prev: str = "",
) -> WitnessSignature:
    raw_key = _coerce_key(key)
    if not raw_key:
        raise ValueError("witness key must be non-empty")
    msg = _cosign_message(size, root_hex, origin=origin, prev=prev)
    mac = hmac.new(raw_key, msg, hashlib.sha256).hexdigest()
    key_id = _key_fingerprint(raw_key)
    return WitnessSignature(size=size, root_hex=root_hex, key_id=key_id, mac=mac)


def cosign(
    size: int,
    root_hex: str,
    key: bytes | str,
    *,
    origin: str = "",
    prev: str = "",
) -> WitnessSignature:
    """Produce a witness co-signature over ``(origin, size, root_hex)``.

    WARNING: this is the raw, stateless HMAC primitive. It performs NO rollback,
    equal-size-fork, or consistency-proof checks and therefore provides NO
    split-view defense on its own -- a caller invoking `cosign()` directly can be
    tricked into co-signing two conflicting tree heads of the same size. For the
    split-view defense this module exists to provide, use `cosign_checked()` or
    the `Witness` wrapper instead; reach for the raw `cosign()` only when you are
    implementing your own external state-tracking layer.

    The witness computes HMAC-SHA256 over the canonical (domain, origin, size, root)
    message and returns a ``WitnessSignature``.  The ``key_id`` is derived
    deterministically from the key bytes so that distinct keys produce distinct
    ``key_id`` values.

    Arguments
    ---------
    size      : tree-head size (number of leaves the witness saw in the log).
    root_hex  : tree-head Merkle root as a hex string.
    key       : the witness's HMAC key (bytes or str); must be non-empty.
    origin    : canonical log identity/URL; default ``""`` for backward compatibility.

    Returns
    -------
    WitnessSignature — the co-signature; pass to ``verify_cosignature`` to check.
    """
    warnings.warn(
        "cosign() is the raw, unchecked witness primitive -- it performs no rollback/fork/consistency "
        "checks. Prefer cosign_checked() or Witness for split-view defense. See cosign()'s docstring.",
        UserWarning,
        stacklevel=2,
    )
    return _cosign_raw(size, root_hex, key, origin=origin, prev=prev)


def verify_cosignature(
    sig: WitnessSignature,
    key: bytes | str,
    *,
    origin: str = "",
    prev: str = "",
) -> bool:
    """True iff ``sig`` is a valid co-signature under ``key`` for ``origin``.

    Performs a constant-time comparison to avoid leaking how many hex digits matched.
    Returns False (not a raised exception) when the signature is invalid, so callers
    can use it in a boolean predicate safely.
    """
    raw_key = _coerce_key(key)
    if not raw_key:
        return False
    expected_key_id = _key_fingerprint(raw_key)
    if sig.key_id != expected_key_id:
        return False
    msg = _cosign_message(sig.size, sig.root_hex, origin=origin, prev=prev)
    expected_mac = hmac.new(raw_key, msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected_mac, sig.mac)


# ---------------------------------------------------------------------------
# Stateful witness — monotone size + equal-size root identity (C2SP tlog-witness)
# ---------------------------------------------------------------------------

@dataclass
class WitnessLogState:
    """Per-log witness memory: last co-signed tree head for one ``origin``.

    ``origin_bound`` becomes True either after the first successful ``cosign_checked``
    call, or immediately at construction time if ``origin`` or ``last_checkpoint_hash``
    is already nonempty (see ``__post_init__`` below). Once True, a later call with a
    different ``origin`` raises ``ValueError("witness state origin mismatch")`` even
    when the first origin was the empty string (truthiness of ``origin`` alone is not
    enough).

    ``__post_init__`` force-sets ``origin_bound`` to True -- even if the constructor
    was passed ``origin_bound=False`` explicitly, since a ``bool`` field cannot
    distinguish "not set" from "explicitly False" -- whenever either a nonempty
    ``last_checkpoint_hash`` or a nonempty ``origin`` is present at construction time.
    The ``last_checkpoint_hash`` case restores old-format persisted state (predating
    the ``origin_bound`` field) after a successful cosign, so it still gets correct
    origin-mismatch enforcement without the caller knowing about the new field. The
    ``origin`` case covers the ``WitnessLogState(origin="...")`` pre-binding idiom used
    throughout this module's callers, so it locks the origin in immediately, matching
    the pre-``origin_bound`` behaviour where a truthy ``state.origin`` was itself enough
    to guard the first call. Forcing both cases at *construction* time (rather than
    trusting an explicit ``origin_bound=False``) means a persisted or freshly-constructed
    state can't zero the flag to reopen the one-call rebind window; this guarantee is
    specific to construction and does not extend to mutating an already-live
    ``WitnessLogState`` instance's attributes directly after the fact.
    """

    origin: str = ""
    origin_bound: bool = False
    last_size: int = 0
    last_root: str = ""
    last_checkpoint_hash: str = ""

    def __post_init__(self) -> None:
        if not self.origin_bound and (self.last_checkpoint_hash or self.origin):
            self.origin_bound = True


class Witness:
    """Thread-safe stateful witness wrapper around stateless ``cosign``.

    Blank default construction requires explicit ``genesis=True`` so a process
    restart cannot silently reset witness memory and skip fork/consistency checks
    (restart-amnesia / split-view).
    """

    def __init__(self, state: WitnessLogState | None = None, *, genesis: bool = False) -> None:
        if state is None:
            if not genesis:
                raise ValueError(
                    "Witness() with no state requires either a WitnessLogState restored from "
                    "persistent storage (state=...) or genesis=True to explicitly start a brand-new "
                    "log. A blank in-memory WitnessLogState is indistinguishable from a post-restart "
                    "state reset: the very next co-sign would silently skip the fork/consistency "
                    "checks this module exists to enforce (see the module docstring's split-view "
                    "defence). Persist WitnessLogState across process restarts, or pass genesis=True "
                    "only when you are deliberately creating a new log."
                )
            state = WitnessLogState()
        self._state = state
        self._lock = threading.Lock()

    @property
    def state(self) -> WitnessLogState:
        return self._state

    def cosign_checked(
        self,
        origin: str,
        size: int,
        root_hex: str,
        key: bytes | str,
        *,
        prev: str = "",
        consistency: MerkleLog | None = None,
    ) -> WitnessSignature:
        """Co-sign after rollback/fork/consistency checks; updates ``state`` on success."""
        with self._lock:
            return cosign_checked(
                self._state,
                origin,
                size,
                root_hex,
                key,
                prev=prev,
                consistency=consistency,
            )


def cosign_checked(
    state: WitnessLogState,
    origin: str,
    size: int,
    root_hex: str,
    key: bytes | str,
    *,
    prev: str = "",
    consistency: MerkleLog | None = None,
) -> WitnessSignature:
    """Stateful co-sign: reject rollback, equal-size fork, bad extensions, and broken chains.

    Before computing the co-signature:
      * ``prev != state.last_checkpoint_hash`` → ``ValueError`` (broken hash chain),
      * ``state.origin_bound`` and ``state.origin != origin`` → ``ValueError``
        (origin mismatch; fires once this state has ever been co-signed, even if
        that first origin was ``""`` — not merely when ``state.origin`` is truthy),
      * ``size < state.last_size`` → ``ValueError`` (rollback),
      * ``size == state.last_size`` and ``root_hex != state.last_root`` → fork,
      * ``size > state.last_size`` and ``state.last_size > 0`` → require a
        ``consistency`` ``MerkleLog`` whose prefix matches ``state`` and whose
        tree head is ``(size, root_hex)``.

    On success, updates ``state.last_size`` / ``state.last_root`` / ``last_checkpoint_hash``
    (and ``origin`` / ``origin_bound``).
    """
    if prev != state.last_checkpoint_hash:
        raise ValueError("witness checkpoint chain broken")
    if state.origin_bound and state.origin != origin:
        raise ValueError("witness state origin mismatch")
    if size < state.last_size:
        raise ValueError("witness rollback rejected")
    if size == state.last_size and root_hex != state.last_root:
        raise ValueError("witness equal-size fork rejected")
    if size > state.last_size and state.last_size > 0:
        if consistency is None:
            raise ValueError("consistency proof required for extension")
        if len(consistency) != size:
            raise ValueError("consistency log size mismatch")
        if consistency.root().hex() != root_hex:
            raise ValueError("consistency log root mismatch")
        proof = consistency.consistency_proof(state.last_size)
        if not verify_consistency(
            state.last_size,
            size,
            bytes.fromhex(state.last_root),
            bytes.fromhex(root_hex),
            proof,
        ):
            raise ValueError("witness consistency proof failed")
    sig = _cosign_raw(size, root_hex, key, origin=origin, prev=prev)
    state.origin = origin
    state.origin_bound = True
    state.last_size = size
    state.last_root = root_hex
    state.last_checkpoint_hash = checkpoint_hash(origin, size, root_hex, prev=prev)
    return sig


# ---------------------------------------------------------------------------
# WitnessedCheckpoint
# ---------------------------------------------------------------------------

@dataclass
class WitnessedCheckpoint:
    """A Merkle tree head co-signed by the log and ≥1 independent witnesses.

    ``size``         — tree-head leaf count.
    ``root_hex``     — tree-head Merkle root (hex).
    ``log_sig``      — the log operator's own HMAC-SHA256 over ``(size, root_hex)``
                       (produced via ``keel.kernel.anchor`` or a standalone call).
                       This binds the checkpoint to the log's identity; without it,
                       a witness could co-sign a tree head the log never published.
    ``witness_sigs`` — list of ``WitnessSignature`` from independent witnesses.
                       Duplicate ``key_id`` values are accepted in storage but do NOT
                       count as distinct witnesses in ``verify_witnessed``.
    ``prev``         — prior checkpoint hash hex（genesis 为 ``""``）；须与 log/witness
                       签名时使用的 prev 棘轮一致，否则 ``verify_witnessed`` 误拒合法扩展。

    Serialisation / deserialisation via ``to_dict`` / ``from_dict`` uses only
    Python builtins so the object is JSON-safe for transport or persistence.
    """

    size: int
    root_hex: str
    log_sig: str
    witness_sigs: list[WitnessSignature] = field(default_factory=list)
    prev: str = ""

    def to_dict(self) -> dict:
        return {
            "size": self.size,
            "root_hex": self.root_hex,
            "log_sig": self.log_sig,
            "witness_sigs": [ws.to_dict() for ws in self.witness_sigs],
            "prev": self.prev,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WitnessedCheckpoint":
        return cls(
            size=int(d["size"]),
            root_hex=str(d["root_hex"]),
            log_sig=str(d["log_sig"]),
            witness_sigs=[WitnessSignature.from_dict(ws) for ws in d.get("witness_sigs", [])],
            prev=str(d.get("prev", "")),
        )


# ---------------------------------------------------------------------------
# Log-side signing helper (mirrors cosign for the operator)
# ---------------------------------------------------------------------------

_LOG_DOMAIN = "keel.witness.log.v1"


def _log_sign_message(
    size: int,
    root_hex: str,
    *,
    origin: str = "",
    prev: str = "",
) -> bytes:
    body = json.dumps(
        {
            "domain": _LOG_DOMAIN,
            "origin": origin,
            "prev": prev,
            "root": root_hex,
            "size": size,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return body.encode("utf-8")


def sign_log(
    size: int,
    root_hex: str,
    log_key: bytes | str,
    *,
    origin: str = "",
    prev: str = "",
) -> str:
    """Produce the log operator's HMAC-SHA256 over ``(origin, size, root_hex)``, as hex.

    This is the ``log_sig`` field of a ``WitnessedCheckpoint``.  The domain tag is
    distinct from the witness domain so the same key cannot be reused as both operator
    and witness (a subtle equivocation vector).
    """
    raw_key = _coerce_key(log_key)
    if not raw_key:
        raise ValueError("log key must be non-empty")
    msg = _log_sign_message(size, root_hex, origin=origin, prev=prev)
    return hmac.new(raw_key, msg, hashlib.sha256).hexdigest()


def _verify_log_sig(
    size: int,
    root_hex: str,
    log_sig: str,
    log_key: bytes | str,
    *,
    origin: str = "",
    prev: str = "",
) -> bool:
    raw_key = _coerce_key(log_key)
    if not raw_key:
        return False
    msg = _log_sign_message(size, root_hex, origin=origin, prev=prev)
    expected = hmac.new(raw_key, msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, log_sig)


# ---------------------------------------------------------------------------
# verify_witnessed — the headline verifier
# ---------------------------------------------------------------------------

def verify_witnessed(
    checkpoint: WitnessedCheckpoint,
    log_key: bytes | str,
    witness_keys: list[bytes | str],
    *,
    min_witnesses: int = 1,
    origin: str = "",
) -> bool:
    """True iff ``checkpoint`` is validly signed by the log AND ≥``min_witnesses`` distinct witnesses.

    Conditions that must ALL hold:

    1. The log operator's signature (``checkpoint.log_sig``) is valid under ``log_key``
       over ``(checkpoint.size, checkpoint.root_hex)``.  This proves the operator
       published exactly this tree head.

    2. At least ``min_witnesses`` *distinct* witnesses (distinct by ``key_id``) have
       produced a valid co-signature over the *same* ``(size, root_hex)`` pair.
       "Distinct" is determined by ``key_id`` — a single key submitted twice, or two
       ``WitnessSignature`` objects with the same ``key_id``, counts as ONE witness.
       This is the split-view defence: each honest witness that co-signed H binds the
       operator to that head; a different head H' would need a fresh co-signature from
       each witness.

    Arguments
    ---------
    checkpoint     : the ``WitnessedCheckpoint`` to verify.
    log_key        : the log operator's HMAC key.
    witness_keys   : keys belonging to the trusted witness set; any key not in this list
                     is ignored, so untrusted/unknown witness signatures are not counted.
    min_witnesses  : minimum number of *distinct* valid witness co-signatures required
                     (default 1).  Set to 0 to check only the log signature.

    Returns
    -------
    True if and only if all conditions hold; False otherwise.
    """
    # --- 1. log signature ---
    prev = checkpoint.prev
    if not _verify_log_sig(
        checkpoint.size, checkpoint.root_hex, checkpoint.log_sig, log_key, origin=origin, prev=prev
    ):
        return False

    # --- 2. witness co-signatures ---
    if min_witnesses == 0:
        return True

    # Build a mapping from key_id -> key for fast lookup.
    # We must derive key_id from each key the same way cosign() does.
    key_id_to_key: dict[str, bytes] = {}
    for wk in witness_keys:
        raw = _coerce_key(wk)
        if raw:
            kid = _key_fingerprint(raw)
            key_id_to_key[kid] = raw

    # A witness must be INDEPENDENT of the log operator (audit/kill red-team #8): an operator reusing its
    # OWN log key as a "witness" is self-witnessing and provides NO split-view defence. Drop the log key's
    # fingerprint from the trusted witness set so it can never count toward the quorum.
    raw_log = _coerce_key(log_key)
    if raw_log:
        key_id_to_key.pop(_key_fingerprint(raw_log), None)

    seen_key_ids: set[str] = set()
    for wsig in checkpoint.witness_sigs:
        # Only count this signature if its key_id appears in our trusted set.
        if wsig.key_id not in key_id_to_key:
            continue
        if wsig.key_id in seen_key_ids:
            # Same key seen again — does not add to the distinct-witness count.
            continue
        # Must cover the SAME (size, root_hex) as the checkpoint.
        if wsig.size != checkpoint.size or wsig.root_hex != checkpoint.root_hex:
            continue
        raw_key = key_id_to_key[wsig.key_id]
        if verify_cosignature(wsig, raw_key, origin=origin, prev=prev):
            seen_key_ids.add(wsig.key_id)

    return len(seen_key_ids) >= min_witnesses
