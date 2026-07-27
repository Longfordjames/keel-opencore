"""ScopeKind: the signed scope MEANING (RESOURCE vs CAPABILITY) — closes the decay-audit semantic drift."""

from __future__ import annotations

from keel.kernel import Kernel
from keel.kernel.types import ExecutionContext, ScopeKind


def _k():
    return Kernel()


def test_capability_token_rejected_at_resource_site():
    k = _k()
    # gate_policy=False mints a CAPABILITY-kind token (scope is a tool NAME, not a resource)
    cap = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="fs.write", action="fs.write"),
                      quota=5, gate_policy=False)
    assert cap.scope_kind is ScopeKind.CAPABILITY
    # spending it at a RESOURCE site (the default expected_kind) is REFUSED — no cross-kind confusion
    assert k.consume(cap, "fs.write", action="fs.write") is False
    # at a CAPABILITY site it spends normally
    cap2 = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="fs.write", action="fs.write"),
                       quota=5, gate_policy=False)
    assert k.consume(cap2, "fs.write", action="fs.write", expected_kind=ScopeKind.CAPABILITY) is True


def test_resource_token_rejected_at_capability_site():
    k = _k()
    tok = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="files/**"), quota=5)  # default RESOURCE
    assert tok.scope_kind is ScopeKind.RESOURCE
    assert k.consume(tok, "files/**", expected_kind=ScopeKind.CAPABILITY) is False   # cross-kind refused
    assert k.consume(tok, "files/**") is True                                        # matching kind spends


def test_kind_tamper_invalidates_signature():
    k = _k()
    cap = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="fs.write", action="fs.write"),
                      quota=5, gate_policy=False)
    cap.scope_kind = ScopeKind.RESOURCE          # attacker flips the kind to masquerade as a resource token
    # the kind is committed in the HMAC, so the flip breaks the signature -> refused at BOTH sites
    assert k.consume(cap, "fs.write", action="fs.write") is False
    assert k.tokens.validate(cap.token_id, "fs.write", action="fs.write") is False
    assert k.tokens.validate(cap.token_id, "fs.write", action="fs.write",
                             expected_kind=ScopeKind.CAPABILITY) is False  # sig already broken


def test_resource_signature_is_wire_stable_capability_is_distinct():
    # backward-compat: a RESOURCE token signs byte-identically to a pre-ScopeKind token (kind NOT in body),
    # while a CAPABILITY token gets a DISTINCT signature (so it can never be replayed at a RESOURCE site).
    s = _k().tokens
    legacy = s._sign("tid", "e", "scope", "", "", quota=1, ttl_sec=10, issued_at=5.0, agent_id="a")
    res = s._sign("tid", "e", "scope", "", "", quota=1, ttl_sec=10, issued_at=5.0, agent_id="a",
                  scope_kind=ScopeKind.RESOURCE)
    cap = s._sign("tid", "e", "scope", "", "", quota=1, ttl_sec=10, issued_at=5.0, agent_id="a",
                  scope_kind=ScopeKind.CAPABILITY)
    assert legacy == res          # RESOURCE adds nothing to the signed body
    assert cap != legacy          # CAPABILITY is a distinct body -> distinct signature


def test_attenuate_and_delegate_reject_capability_tokens():
    # ScopeKind audit (LOW): the macaroon/delegation path is RESOURCE-only — a CAPABILITY token (single-use
    # tool credential) must be rejected fail-LOUD at attenuation, not silently always-denied downstream.
    import pytest
    from keel.kernel.caveats import attenuate, delegate, ScopePrefix
    k = _k()
    cap = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="fs.write", action="fs.write"),
                      quota=5, gate_policy=False)
    assert cap.scope_kind is ScopeKind.CAPABILITY
    with pytest.raises(ValueError):
        attenuate(cap, ScopePrefix("fs."))
    with pytest.raises(ValueError):
        delegate(cap, "agent-b", requester_agent_id="a")
    # a RESOURCE token still attenuates/delegates fine (no regression)
    res = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="files/**"), quota=5)
    assert attenuate(res, ScopePrefix("files/")) is not None
    assert delegate(res, "agent-b", requester_agent_id="a") is not None
