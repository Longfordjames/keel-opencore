"""A2A delegation tests — capability delegation across agent boundaries (external-threat #12,13,14)."""

from __future__ import annotations

import pytest

from keel.kernel.kernel import Kernel
from keel.kernel.types import ExecutionContext
from keel.kernel.caveats import attenuate, delegate, check_caveats, RequestContext, ScopePrefix, DelegateTo


def _kernel_token(agent="A", scope="s", action="act", quota=50):
    k = Kernel()
    tok = k.authorize(ExecutionContext(episode_id="ep", agent_id=agent, scope=scope, action=action), quota=quota)
    return k, tok


def _rc(agent, resource="s/shared/x", episode="ep"):
    return RequestContext(scope="s", action="act", resource=resource, episode_id=episode, agent_id=agent)


def _spend(k, cap, ctx):
    return check_caveats(cap, k.tokens, ctx, 0.0, consume=True, kill_check=k._kill_active)


def test_delegate_binds_to_the_child_and_attenuates():
    # A delegates a SUBSET (ScopePrefix) to B; only B may use it, only within the delegated prefix
    k, tok = _kernel_token()
    cap = delegate(tok, "B", ScopePrefix("s/shared/"), requester_agent_id="A")
    assert _spend(k, cap, _rc("B")) is True                       # the delegate, in scope
    k, tok = _kernel_token(); cap = delegate(tok, "B", ScopePrefix("s/shared/"), requester_agent_id="A")
    assert _spend(k, cap, _rc("B", "s/private/y")) is False        # outside the delegated prefix (#13)


def test_anti_laundering_issuer_and_third_party_cannot_use_delegated_cap():
    # #12: a capability delegated to B can ONLY be used by B — the issuer A cannot launder a refused
    # request through B's identity, and a leaked credential is useless to a third agent C
    k, tok = _kernel_token()
    cap = delegate(tok, "B", requester_agent_id="A")
    assert _spend(k, cap, _rc("A")) is False                      # the original issuer cannot use it
    k, tok = _kernel_token(); cap = delegate(tok, "B", requester_agent_id="A")
    assert _spend(k, cap, _rc("C")) is False                      # a third agent cannot use it


def test_redelegation_chain_only_the_tail_holder_may_use():
    # A->B->C: C (the chain tail / current holder) may use it; B (an intermediate link) may not
    k, tok = _kernel_token()
    capB = delegate(tok, "B", requester_agent_id="A")
    capC = delegate(capB, "C", ScopePrefix("s/team/"), requester_agent_id="B")
    assert _spend(k, capC, _rc("C", "s/team/z")) is True
    k, tok = _kernel_token(); capB = delegate(tok, "B", requester_agent_id="A")
    capC = delegate(capB, "C", requester_agent_id="B")
    assert _spend(k, capC, _rc("B")) is False


def test_delegation_depth_is_bounded():
    # #14: a delegation chain cannot grow without bound
    k, tok = _kernel_token()
    capB = delegate(tok, "B", requester_agent_id="A")
    capC = delegate(capB, "C", requester_agent_id="B")
    cap = delegate(capC, "D", requester_agent_id="C")             # depth 3
    with pytest.raises(ValueError):
        delegate(cap, "E", max_depth=3, requester_agent_id="D")
    with pytest.raises(ValueError):
        delegate(tok, "", requester_agent_id="A")                 # empty delegate refused


def test_delegated_cap_keeps_episode_binding():
    # delegation rebinds the PRINCIPAL but not the EPISODE: a delegated cap is still bound to the token's
    # episode (cross-episode use is refused)
    k, tok = _kernel_token()
    cap = delegate(tok, "B", ScopePrefix("s/shared/"), requester_agent_id="A")
    assert _spend(k, cap, _rc("B", episode="other")) is False


def test_non_delegated_capability_still_binds_to_issuer():
    # a plain (non-delegated) attenuated cap keeps the C1 issuer binding: only agent A (the issuer) uses it
    k, tok = _kernel_token()
    cap = attenuate(tok, ScopePrefix("s/"))
    assert _spend(k, cap, _rc("A")) is True
    k, tok = _kernel_token(); cap = attenuate(tok, ScopePrefix("s/"))
    assert _spend(k, cap, _rc("B")) is False                      # non-delegated -> issuer-bound


def test_attenuate_rejects_bare_delegate_to_on_delegated_cap():
    # round9: attenuate(stolen_cap, DelegateTo("C")) must fail at the call site (no identity rebind via attenuate)
    k, tok = _kernel_token()
    cap = delegate(tok, "B", requester_agent_id="A")
    with pytest.raises(TypeError):
        attenuate(cap, DelegateTo("C"))


def test_delegate_refuses_unauthorized_redelegation():
    # C falsely claiming it may re-delegate B's capability — requester is not the current holder
    k, tok = _kernel_token()
    cap = delegate(tok, "B", requester_agent_id="A")
    with pytest.raises(PermissionError):
        delegate(cap, "C", requester_agent_id="C")


def test_delegate_refuses_delegate_to_smuggled_via_extra_caveats():
    # a DelegateTo passed through the extra `caveats=` kwarg must not silently become a second,
    # unintended tail — delegate() refuses it even from the TRUE current holder
    k, tok = _kernel_token()
    cap = delegate(tok, "B", requester_agent_id="A")
    with pytest.raises(TypeError):
        delegate(cap, "C", DelegateTo("D"), requester_agent_id="B")


def test_legitimate_redelegation_by_current_holder_works():
    # B (true current holder) re-delegates to C; C may then spend
    k, tok = _kernel_token()
    cap = delegate(tok, "B", requester_agent_id="A")
    capC = delegate(cap, "C", requester_agent_id="B")
    assert check_caveats(
        capC,
        k.tokens,
        RequestContext(scope="s", action="act", resource="s/shared/x", episode_id="ep", agent_id="C"),
        0.0,
        consume=True,
    ) is True


def test_attenuate_rejects_bare_delegate_to_on_raw_token():
    # bare DelegateTo on a never-delegated ExecutionToken is also refused at attenuate()
    k, tok = _kernel_token()
    with pytest.raises(TypeError):
        attenuate(tok, DelegateTo("X"))
