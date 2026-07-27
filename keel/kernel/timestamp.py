"""Trusted-timestamp SEAM for audit records and signed checkpoints (RFC 3161-style).

WHY THIS EXISTS
---------------
The audit chain (``keel.kernel.audit``) and signed checkpoints (``keel.kernel.signing``)
prove *ordering relative to one another* and *integrity* of the log — but every
timestamp in them comes from the writer's own wall clock (``time.time()``). A writer
that controls its own clock can therefore *backdate*: stamp a record with a time in the
past to make a late/forbidden action look as if it happened inside an allowed window, or
to reorder events after the fact. Nothing in a self-stamped log pins an event to real
wall-clock time that the writer could not have chosen.

A *trusted timestamp* closes that gap. A Time-Stamping Authority (TSA), per
**RFC 3161** (Internet X.509 PKI Time-Stamp Protocol, TSP), receives the *digest* of the
data to be stamped, binds it to the authority's own trusted time, and returns a *signed*
token. Because the digest — not the data — is sent, the data stays private; because the
token is signed by the TSA's key (outside the writer's trust domain), the writer cannot
forge or backdate it. See also **RFC 5816** (ESSCertIDv2 update) for modern TSAs.

WHAT THIS MODULE PROVIDES
-------------------------
  * ``TimestampToken`` — the data shape a stamp produces: the stamped ``digest``, the
    asserted ``time``, the ``authority`` that asserted it, and the opaque ``token`` blob
    (a real TSA returns a DER-encoded ``TimeStampToken``; the local stamper returns an
    informational marker — it signs nothing).
  * ``LocalTimestamper`` — a dev/offline stamper. It records BOTH a monotonic reading and
    a wall-clock reading so a *sequence it genuinely produces via successive ``stamp()``
    calls* is non-decreasing in monotonic time, even if the wall clock is adjusted. It
    signs nothing and asserts no external trust: it only supports *local ordering* of
    tokens it actually stamped, which is exactly what audit checkpoints need offline —
    it does not authenticate that a given ``TimestampToken`` really came from it, since
    the token is an ordinary unsigned dataclass. It is NOT a substitute for a real TSA.
  * ``TSAClient`` — the seam for a real RFC 3161 TSA over HTTP. ``request_timestamp`` is
    intentionally ``NotImplementedError`` in keel-core (pure stdlib): wiring an actual TSA
    needs ASN.1/DER + the ``Content-Type: application/timestamp-query`` protocol, which
    belongs in keel-pro / the operator. The docstring documents exactly how to wire it.
  * ``verify_timestamp_order`` — asserts a token sequence is internally non-decreasing; it
    does not itself check ``authority`` or verify signatures. For real TSA tokens whose
    signature the caller has already verified, ordered values support that the sequence
    was not backdated relative to the TSA. For UNSIGNED-LOCAL / ``LocalTimestamper``
    tokens it only checks self-consistency of the values supplied — not provenance, and
    not that the tokens were honestly stamped rather than forged.

PURE STDLIB. Any real-TSA HTTP/ASN.1 dependency is deferred to the keel-pro seam.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from keel.kernel.clock import Clock, SystemClock

__all__ = [
    "TimestampToken",
    "LocalTimestamper",
    "TSAClient",
    "verify_timestamp_order",
    "LOCAL_AUTHORITY",
]

# Authority label stamped by the offline/dev timestamper. The ``local:`` prefix makes it
# obvious at a glance that the stamp carries NO external trust — it is not from a TSA.
LOCAL_AUTHORITY = "local:keel.dev-offline"


@dataclass(frozen=True)
class TimestampToken:
    """A trusted-timestamp assertion binding a digest to a point in time.

    ``digest``    — the hex digest that was stamped (e.g. an audit record's ``record_hash``
                    or a checkpoint's ``tail_hash``). Only the digest is ever sent to a TSA,
                    so the underlying data never leaves the writer (RFC 3161 §2.4.1).
    ``time``      — the wall-clock time asserted for the stamp (seconds since epoch). For a
                    real TSA this is the authority's trusted ``genTime``; for the local
                    stamper it is the writer's own wall clock (informational only).
    ``authority`` — who asserted the time. ``LOCAL_AUTHORITY`` for the offline stamper, or a
                    TSA identity (e.g. its policy/URL) for a real token.
    ``token``     — the opaque proof blob. A real RFC 3161 TSA returns a DER-encoded
                    ``TimeStampToken`` (a CMS ``SignedData``) here; the local stamper puts an
                    informational marker (it signs nothing).
    ``monotonic`` — a local monotonic-clock reading captured at stamp time. Monotonic time
                    cannot be moved backwards by a wall-clock adjustment, so a *sequence*
                    of local stamps is verifiably non-decreasing even if ``time`` is fudged.
                    It has no cross-process meaning and is ignored for real TSA tokens
                    (left as ``None``).
    """

    digest: str
    time: float
    authority: str
    token: str
    monotonic: float | None = field(default=None)

    def to_dict(self) -> dict:
        return {
            "digest": self.digest,
            "time": self.time,
            "authority": self.authority,
            "token": self.token,
            "monotonic": self.monotonic,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TimestampToken":
        mono = data.get("monotonic")
        return cls(
            digest=str(data["digest"]),
            time=float(data["time"]),
            authority=str(data["authority"]),
            token=str(data["token"]),
            monotonic=None if mono is None else float(mono),
        )


class LocalTimestamper:
    """Dev/offline timestamper: stamps a digest with monotonic + wall-clock readings.

    This signs NOTHING and asserts NO external trust. Its single guarantee is *local
    ordering*: every stamp captures ``time.monotonic()``, which the OS guarantees is
    non-decreasing within a process regardless of wall-clock adjustments. So a sequence of
    tokens genuinely produced by successive calls to one ``LocalTimestamper`` instance is
    monotonic — enough to support that an audit log's checkpoints were not reordered or
    backdated *within this process*, which is what offline operation needs. This does NOT
    extend to tokens that did not come from such a sequence: ``TimestampToken`` is an
    ordinary unsigned dataclass, so nothing stops a caller from hand-constructing one with
    forged ``monotonic``/``time`` values and splicing it in. For cross-party, signed time,
    use a real ``TSAClient``.

    The injectable ``Clock`` (defaulting to ``SystemClock``) sets only the *wall-clock*
    ``time`` field, mirroring ``keel.kernel.tokens``; the monotonic reading always comes
    from ``time.monotonic()`` because that is the property that defeats backdating.
    """

    def __init__(self, clock: Clock | None = None) -> None:
        self._clock = clock or SystemClock()

    def stamp(self, digest: str) -> TimestampToken:
        """Stamp ``digest`` with the current wall-clock + monotonic readings."""
        if not digest:
            raise ValueError("cannot timestamp an empty digest")
        return TimestampToken(
            digest=digest,
            time=self._clock.now(),
            authority=LOCAL_AUTHORITY,
            # Not a signature — an explicit marker that this stamp is unsigned/dev-only.
            token="UNSIGNED-LOCAL",
            monotonic=time.monotonic(),
        )


class TSAClient:
    """Seam for a real RFC 3161 Time-Stamping Authority over HTTP (keel-pro / operator).

    keel-core stays pure stdlib, so this class is a *seam*: it defines the interface a
    real TSA client must satisfy and refuses to pretend it can do the job. ``keel-pro`` (or
    an operator deployment) subclasses it and implements ``request_timestamp``.

    WIRING A REAL TSA (RFC 3161 / RFC 5816)
    ---------------------------------------
    The Time-Stamp Protocol (TSP) is a simple HTTP request/response over ASN.1/DER:

      1. Hash the data with an approved algorithm (e.g. SHA-256). Send only the *digest* —
         never the data — so the content stays private.
      2. Build a ``TimeStampReq`` (RFC 3161 §2.4.1): a ``MessageImprint`` of
         {hashAlgorithm, hashedMessage}, an optional ``reqPolicy``, a fresh random
         ``nonce`` (to bind the response to this request and defeat replay), and
         ``certReq=TRUE`` so the TSA returns its signing certificate.
      3. POST the DER-encoded request to the TSA URL with
         ``Content-Type: application/timestamp-query``; the reply is
         ``application/timestamp-reply`` containing a ``TimeStampResp``.
      4. Verify the response before trusting it:
           * ``status`` is granted;
           * the embedded ``TimeStampToken`` (a CMS ``SignedData``, RFC 5652) signature
             verifies against the TSA certificate, and that cert chains to a trust anchor
             and carries the ``id-kp-timeStamping`` extended-key-usage (and only that);
           * the token's ``messageImprint`` equals the digest you sent;
           * the ``nonce`` echoes the one you sent;
           * ``genTime`` is sane (and within ``accuracy``).
      5. Return a ``TimestampToken`` with ``time=genTime``, ``authority=`` the TSA
         identity (policy OID / URL), and ``token=`` the DER token (e.g. base64) so it can
         be re-verified offline later.

    Implementation note: stdlib has no ASN.1/DER codec, which is why this is a seam, not a
    keel-core feature. A real client uses ``cryptography`` (CMS/PKCS7) plus ``rfc3161ng``
    or ``asn1crypto`` for the TSP structures, and ``urllib``/``httpx`` for transport. Do
    that work in keel-pro; keel-core only owns this interface and the local stamper.

    Public TSAs you can point at (free, RFC 3161): e.g. DigiCert
    (``http://timestamp.digicert.com``) or FreeTSA (``https://freetsa.org/tsr``).
    """

    def __init__(self, url: str = "", *, policy_oid: str | None = None,
                 hash_algorithm: str = "sha256") -> None:
        self.url = url
        self.policy_oid = policy_oid
        self.hash_algorithm = hash_algorithm

    def request_timestamp(self, digest: str) -> TimestampToken:
        """Request a signed RFC 3161 timestamp for ``digest`` from the configured TSA.

        Not implemented in keel-core: a real RFC 3161 exchange needs ASN.1/DER + the
        ``application/timestamp-query`` HTTP protocol, which is out of scope for the pure
        stdlib kernel. Subclass ``TSAClient`` in keel-pro / your operator deployment and
        implement this method as described in the class docstring; until then, use
        ``LocalTimestamper`` for offline ordering.
        """
        raise NotImplementedError(
            "TSAClient.request_timestamp is a keel-pro/operator seam: a real RFC 3161 "
            "TSA exchange (ASN.1/DER over Content-Type: application/timestamp-query) is "
            "not implemented in pure-stdlib keel-core. Subclass TSAClient and implement "
            "it (see the class docstring), or use LocalTimestamper for offline ordering."
        )


def verify_timestamp_order(tokens: list[TimestampToken]) -> bool:
    """True iff ``tokens`` are in non-decreasing time order.

    Checks *internal* monotonicity of the sequence you pass — not authenticity or
    provenance. ``TimestampToken`` is an ordinary frozen dataclass: any caller can
    hand-build tokens with forged ``monotonic`` / ``time`` that still look ordered.
    This function only verifies that adjacent pairs do not decrease.

    Mechanically the check is the same regardless of token type: it prefers the
    *monotonic* reading when present on both adjacent tokens (monotonic time cannot be
    rolled back by a wall-clock adjustment within a process), and otherwise compares the
    asserted wall-clock ``time`` — which covers real TSA tokens, since those carry no
    local monotonic value. This function does not itself check ``authority`` or verify
    any signature; whether that comparison means anything security-wise is entirely on
    the caller and depends on how the tokens got there:

    * Real TSA tokens whose signature the caller has already verified: the compared
      ``time`` is the TSA's signed ``genTime``, so an ordered sequence supports that it
      was not reordered or backdated relative to the TSA's clock.
    * ``LocalTimestamper`` / UNSIGNED-LOCAL tokens: that only shows the *supplied*
      readings are self-consistent. It does **not** prove the tokens were not forged or
      backdated unless they actually came from successive ``LocalTimestamper.stamp()``
      calls in one continuous process — ``TimestampToken`` is an ordinary unsigned
      dataclass, so a caller can hand-construct one with any ``monotonic``/``time`` it
      likes.

    Equal consecutive timestamps are allowed (two events can share a tick); only a strict
    *decrease* fails. An empty or single-element sequence is trivially ordered.

    Non-finite ``monotonic`` / ``time`` values (NaN or ±Inf) fail closed: Python's ``<``
    is always False when either operand is NaN, so a NaN "bridge" token would otherwise
    hide a real decrease between its neighbors. Matching ``BudgetLedger.charge``, we
    reject with ``math.isfinite`` rather than relying on comparison tricks.
    """
    for prev, cur in zip(tokens, tokens[1:]):
        if prev.monotonic is not None and cur.monotonic is not None:
            if not math.isfinite(prev.monotonic) or not math.isfinite(cur.monotonic):
                return False
            if cur.monotonic < prev.monotonic:
                return False
        elif not math.isfinite(prev.time) or not math.isfinite(cur.time):
            return False
        elif cur.time < prev.time:
            return False
    return True
