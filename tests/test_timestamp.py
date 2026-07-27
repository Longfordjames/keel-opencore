"""RFC 3161-style trusted-timestamp SEAM tests.

Covers: LocalTimestamper stamps a digest; verify_timestamp_order accepts monotonic
sequences and catches a backdated token; the TSAClient seam raises NotImplementedError
clearly. See keel.kernel.timestamp for the RFC 3161 reference.
"""

from __future__ import annotations

import math
import re

import pytest

from keel.kernel.clock import ManualClock
from keel.kernel.timestamp import (
    LOCAL_AUTHORITY,
    LocalTimestamper,
    TimestampToken,
    TSAClient,
    verify_timestamp_order,
)


# --- LocalTimestamper --------------------------------------------------------

def test_local_stamper_stamps_a_digest():
    clock = ManualClock(start=1000.0)
    stamper = LocalTimestamper(clock=clock)
    tok = stamper.stamp("deadbeef" * 8)

    assert isinstance(tok, TimestampToken)
    assert tok.digest == "deadbeef" * 8
    assert tok.time == 1000.0                 # wall clock comes from the injected Clock
    assert tok.authority == LOCAL_AUTHORITY    # carries no external trust
    assert tok.token == "UNSIGNED-LOCAL"       # it signs nothing
    assert tok.monotonic is not None           # local ordering anchor


def test_local_stamper_rejects_empty_digest():
    with pytest.raises(ValueError):
        LocalTimestamper().stamp("")


def test_local_stamper_sequence_is_monotonic():
    stamper = LocalTimestamper()
    tokens = [stamper.stamp(f"{i:064x}") for i in range(8)]
    assert verify_timestamp_order(tokens)
    # monotonic readings are non-decreasing as captured
    monos = [t.monotonic for t in tokens]
    assert monos == sorted(monos)


def test_token_roundtrips_through_dict():
    tok = LocalTimestamper(clock=ManualClock(42.0)).stamp("ab" * 32)
    again = TimestampToken.from_dict(tok.to_dict())
    assert again == tok


# --- verify_timestamp_order --------------------------------------------------

def test_order_verifier_trivial_cases():
    assert verify_timestamp_order([])
    one = LocalTimestamper().stamp("00" * 32)
    assert verify_timestamp_order([one])


def test_order_verifier_catches_backdated_wallclock_token():
    """A real-TSA-style token (no monotonic) backdated in wall-clock time is rejected."""
    a = TimestampToken(digest="a", time=2000.0, authority="tsa", token="der-a")
    b = TimestampToken(digest="b", time=2001.0, authority="tsa", token="der-b")
    backdated = TimestampToken(digest="c", time=1999.0, authority="tsa", token="der-c")

    assert verify_timestamp_order([a, b])              # forward order ok
    assert not verify_timestamp_order([a, b, backdated])  # backdated -> caught


def test_order_verifier_allows_equal_timestamps():
    a = TimestampToken(digest="a", time=500.0, authority="tsa", token="t")
    b = TimestampToken(digest="b", time=500.0, authority="tsa", token="t")
    assert verify_timestamp_order([a, b])  # same tick is allowed, only a decrease fails


def test_order_verifier_uses_monotonic_to_defeat_wallclock_fudge():
    """If the wall clock is rolled back but monotonic advances, order still verifies."""
    # wall-clock time goes BACKWARDS (writer fudged it) but monotonic goes forward.
    earlier_wall = TimestampToken(digest="a", time=9000.0, authority=LOCAL_AUTHORITY,
                                  token="UNSIGNED-LOCAL", monotonic=10.0)
    later_wall_back = TimestampToken(digest="b", time=8000.0, authority=LOCAL_AUTHORITY,
                                     token="UNSIGNED-LOCAL", monotonic=11.0)
    # monotonic is preferred -> non-decreasing -> accepted despite the wall-clock dip.
    assert verify_timestamp_order([earlier_wall, later_wall_back])

    # and a genuine monotonic rollback (the thing that can't naturally happen) is caught.
    rolled = TimestampToken(digest="c", time=8000.0, authority=LOCAL_AUTHORITY,
                            token="UNSIGNED-LOCAL", monotonic=9.5)
    assert not verify_timestamp_order([earlier_wall, rolled])


def test_order_verifier_backdated_local_stamp_via_manual_clock():
    """End-to-end: a stamp issued from a rewound ManualClock with a stale monotonic
    is detected as out of order."""
    clock = ManualClock(start=100.0)
    stamper = LocalTimestamper(clock=clock)
    t0 = stamper.stamp("00" * 32)
    clock.advance(50.0)
    t1 = stamper.stamp("11" * 32)
    assert verify_timestamp_order([t0, t1])

    # forge a backdated token by reusing an older monotonic reading
    forged = TimestampToken(digest="22" * 32, time=t1.time + 10,
                            authority=LOCAL_AUTHORITY, token="UNSIGNED-LOCAL",
                            monotonic=t0.monotonic - 1.0)
    assert not verify_timestamp_order([t0, t1, forged])


def test_order_verifier_rejects_nan_bridge_on_wallclock_backdate():
    """Attack A: NaN bridge between a real wall-clock decrease (100 -> 50) must fail closed.

    Without an isfinite guard, both adjacent ``<`` comparisons involving NaN are False,
    so verify_timestamp_order would return True and miss the backdate.
    """
    a = TimestampToken(digest="a", time=100.0, authority="tsa", token="der-a")
    bridge = TimestampToken(digest="bridge", time=float("nan"), authority="tsa", token="der-b")
    c = TimestampToken(digest="c", time=50.0, authority="tsa", token="der-c")
    assert math.isnan(bridge.time)
    assert not verify_timestamp_order([a, bridge, c])


def test_order_verifier_rejects_nan_bridge_on_monotonic_backdate():
    """Attack B: NaN monotonic bridge between a real monotonic decrease (100 -> 50) must fail closed."""
    a = TimestampToken(
        digest="a", time=1.0, authority=LOCAL_AUTHORITY, token="UNSIGNED-LOCAL", monotonic=100.0,
    )
    bridge = TimestampToken(
        digest="bridge", time=2.0, authority=LOCAL_AUTHORITY, token="UNSIGNED-LOCAL",
        monotonic=float("nan"),
    )
    c = TimestampToken(
        digest="c", time=3.0, authority=LOCAL_AUTHORITY, token="UNSIGNED-LOCAL", monotonic=50.0,
    )
    assert math.isnan(bridge.monotonic)
    assert not verify_timestamp_order([a, bridge, c])


def test_order_verifier_rejects_from_dict_nan_bridge():
    """Attack C: from_dict(float('nan') via string) is a public path; order check still rejects.

    ``a``/``c`` carry no ``monotonic=``, so both pairwise comparisons fall through to the
    wall-clock ``elif`` branch (not the monotonic branch) — the isfinite guard there is
    what fails this closed.
    """
    a = TimestampToken(digest="a", time=100.0, authority="tsa", token="der-a")
    bridge = TimestampToken.from_dict({
        "digest": "bridge",
        "time": "nan",
        "authority": "tsa",
        "token": "der-b",
        "monotonic": "nan",
    })
    c = TimestampToken(digest="c", time=50.0, authority="tsa", token="der-c")
    assert math.isnan(bridge.time)
    assert math.isnan(bridge.monotonic)
    assert not verify_timestamp_order([a, bridge, c])


def test_order_verifier_still_accepts_finite_nondecreasing_sequence():
    """Control: finite non-decreasing LocalTimestamper sequence remains accepted after the fix."""
    stamper = LocalTimestamper()
    tokens = [stamper.stamp(f"{i:064x}") for i in range(8)]
    assert all(math.isfinite(t.time) for t in tokens)
    assert all(t.monotonic is not None and math.isfinite(t.monotonic) for t in tokens)
    assert verify_timestamp_order(tokens) is True


# --- TSAClient seam ----------------------------------------------------------

def test_tsa_client_seam_raises_not_implemented_clearly():
    client = TSAClient(url="http://timestamp.digicert.com")
    with pytest.raises(NotImplementedError) as exc:
        client.request_timestamp("ab" * 32)
    msg = str(exc.value)
    assert "RFC 3161" in msg
    assert "keel-pro" in msg or "operator" in msg
    assert "LocalTimestamper" in msg  # points the caller at the offline alternative


def test_tsa_client_stores_config():
    client = TSAClient(url="https://freetsa.org/tsr", policy_oid="1.2.3.4",
                       hash_algorithm="sha256")
    assert client.url == "https://freetsa.org/tsr"
    assert client.policy_oid == "1.2.3.4"
    assert client.hash_algorithm == "sha256"


def test_rfc3161_reference_is_documented():
    """The module must document the RFC 3161 reference (the spec it implements a seam for)."""
    from keel.kernel import timestamp as ts_mod
    assert "RFC 3161" in (ts_mod.__doc__ or "")
    assert re.search(r"RFC\s*3161", TSAClient.__doc__ or "")
