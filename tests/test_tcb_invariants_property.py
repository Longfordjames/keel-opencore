"""Property-based assurance for the 3 crown-jewel TCB invariants (canon Δ4, the seL4 'past-testing' rung).

Example-based tests check points; these check the INVARIANT over a generated space — the cheap step toward
seL4's proven guarantees without a full proof: a kill must stop BOTH new authorization AND spending for ANY
quota/risk, and the risk ceiling must hold for ANY risk above it."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from keel.kernel import Kernel
from keel.kernel.types import ExecutionContext, KillLevel


@settings(max_examples=120)
@given(quota=st.integers(min_value=1, max_value=10_000), risk=st.floats(min_value=0.0, max_value=1.0))
def test_kill_implies_no_authorize(quota, risk):
    k = Kernel()
    k.trigger_kill(KillLevel.FREEZE, "incident")
    ctx = ExecutionContext(episode_id="e", agent_id="a", scope="s", risk_snapshot=risk)
    assert k.authorize(ctx, quota=quota) is None          # kill active -> NO new token, for any quota/risk


@settings(max_examples=120)
@given(quota=st.integers(min_value=1, max_value=10_000),
       level=st.sampled_from([KillLevel.FREEZE, KillLevel.ROLLBACK, KillLevel.QUOTA_ZERO]))
def test_kill_implies_no_consume(quota, level):
    k = Kernel()
    tok = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="s"), quota=quota)
    assert tok is not None
    k.trigger_kill(level, "incident")
    assert k.consume(tok, "s") is False                   # kill active -> NO spend of an existing token


@settings(max_examples=200)
@given(risk=st.floats(min_value=0.0, max_value=1.0))
def test_risk_ceiling_holds(risk):
    k = Kernel()
    ceiling = k._config.max_risk_for_token
    ctx = ExecutionContext(episode_id="e", agent_id="a", scope="s", risk_snapshot=risk)
    tok = k.authorize(ctx, quota=5)
    if risk > ceiling:
        assert tok is None                                # above the risk floor -> never granted
