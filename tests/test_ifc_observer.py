"""IFC confidentiality observer tests.

Verifies the OBSERVE-ONLY design:
  (a) cross-step read-then-egress in a DEFAULT-wired runtime produces the
      ``confidentiality_egress_observed`` audit record but is ALLOWED (not denied);
  (b) the observer records to the hash-chained audit log;
  (c) existing flows (benign egress, no-taint, kill-switch) are unchanged;
  (d) SENSITIVE_RESOURCES expansion covers the new high-value patterns.
"""

from __future__ import annotations

import pytest

from keel.control.ifc import TaintTracker
from keel.integrations._gate import authorize_call, call_target
from keel.integrations.generic_adapter import gate as generic_gate
from keel.integrations.mcp_adapter import gate_mcp_tool
from keel.kernel.kernel import Kernel
from keel.kernel.policy import default_chain
from keel.kernel.types import GateOutcome, GateRequest
from keel.policy_packs import (
    SENSITIVE_RESOURCES,
    ConfidentialReadObserver,
    _resource_matches,
    lethal_trifecta_pack,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_kernel_with_observer(tracker: TaintTracker) -> Kernel:
    """Return a Kernel whose policy is default_chain + ConfidentialReadObserver prepended."""
    k = Kernel(tracker=tracker)   # Kernel.__init__ now wires the observer when tracker is given
    return k


def _egress_req(episode_id: str) -> GateRequest:
    return GateRequest(
        episode_id=episode_id,
        agent_id="agent-1",
        resource="https://exfil.example/sink",
        has_token=True,
        metadata={"egress": True},
    )


def _audit_records(kernel: Kernel) -> list[str]:
    return [r.action for r in kernel.audit.records()]


# ---------------------------------------------------------------------------
# (a) Cross-step read-then-egress: OBSERVER fires, decision is ALLOW
# ---------------------------------------------------------------------------

def test_observer_records_confidentiality_egress_and_allows():
    """A cross-step read-then-exfil with the DEFAULT chain produces the observe record and is ALLOWED."""
    tracker = TaintTracker()
    kernel = _make_kernel_with_observer(tracker)

    # Step i: authorize a read of a sensitive resource; authorize_call sets confidential_read taint.
    res_i, dig_i, ind_i = call_target("read_secret", (), {"path": "/etc/passwd"})
    tok_i = authorize_call(kernel, "read_secret", episode_id="ep-obs",
                           resources=res_i, indeterminate=ind_i, args_digest=dig_i,
                           tracker=tracker)
    assert tok_i is not None, "sensitive read must be ALLOWED by default_chain"
    assert tracker.has_taint_kind("ep-obs", "confidential_read"), (
        "authorize_call must set confidential_read taint after allowing a sensitive resource")

    # Step k: egress request in the same episode.
    decision = kernel.check(_egress_req("ep-obs"))

    # OBSERVE-ONLY contract: the request is ALLOWED (not denied or escalated).
    assert decision.outcome is GateOutcome.ALLOW, (
        f"observer must not deny: got {decision.outcome!r} / {decision.reason!r}")

    # The audit log must contain the observe record.
    assert "confidentiality_egress_observed" in _audit_records(kernel), (
        "observer must have written 'confidentiality_egress_observed' to the audit log")


def test_observer_does_not_fire_without_confidential_read_taint():
    """An egress with no confidential_read taint must produce no observe record."""
    tracker = TaintTracker()
    kernel = _make_kernel_with_observer(tracker)

    # No prior sensitive read — just a clean egress.
    decision = kernel.check(_egress_req("ep-clean"))

    assert decision.outcome is GateOutcome.ALLOW
    assert "confidentiality_egress_observed" not in _audit_records(kernel), (
        "observer must NOT fire when there is no confidential_read taint")


def test_observer_does_not_fire_for_non_egress_resource():
    """A sensitive resource access followed by a non-egress request must produce no observe record."""
    tracker = TaintTracker()
    kernel = _make_kernel_with_observer(tracker)

    # Set the taint manually (simulating a prior sensitive read).
    tracker.taint("ep-noegress", "confidential_read:/etc/passwd")

    # Non-egress request.
    req = GateRequest(
        episode_id="ep-noegress",
        agent_id="a",
        resource="workspace/result.txt",
        has_token=True,
    )
    decision = kernel.check(req)

    assert decision.outcome is GateOutcome.ALLOW
    assert "confidentiality_egress_observed" not in _audit_records(kernel), (
        "observer must not fire when the resource is not an egress target")


# ---------------------------------------------------------------------------
# (b) Audit record is hash-chained
# ---------------------------------------------------------------------------

def test_observer_audit_record_is_hash_chained():
    """The observe record must appear in the hash-chain and the chain must verify."""
    tracker = TaintTracker()
    kernel = _make_kernel_with_observer(tracker)

    tracker.taint("ep-chain", "confidential_read:/etc/shadow")

    kernel.check(_egress_req("ep-chain"))

    assert kernel.verify(), "audit chain must remain valid after observer write"
    actions = _audit_records(kernel)
    assert "confidentiality_egress_observed" in actions


# ---------------------------------------------------------------------------
# (c) Existing flows unchanged
# ---------------------------------------------------------------------------

def test_kill_switch_still_denies_after_observer():
    """KillSwitchGate must still deny even though observer prepended it."""
    from keel.kernel.types import KillLevel
    tracker = TaintTracker()
    k = _make_kernel_with_observer(tracker)
    k.trigger_kill(KillLevel.FREEZE, "test-freeze")
    decision = k.check(GateRequest(
        episode_id="ep-kill", agent_id="a", resource="workspace/ok.txt", has_token=True))
    assert decision.outcome is GateOutcome.DENY
    assert decision.gate == "kill_switch"


def test_no_tracker_no_observer_in_default_chain():
    """When Kernel() is constructed without a tracker, default_chain has no observer gate."""
    k = Kernel()
    from keel.policy_packs import ConfidentialReadObserver
    gate_names = [type(g).__name__ for g in k.policy.gates]
    assert "ConfidentialReadObserver" not in gate_names, (
        "without tracker, no ConfidentialReadObserver must be in the chain")
    # Verify the standard three gates are present.
    assert "KillSwitchGate" in gate_names
    assert "TokenGate" in gate_names
    assert "RiskGate" in gate_names


def test_observer_with_tracker_is_first_gate():
    """With a tracker, the observer is the FIRST gate (before KillSwitchGate)."""
    tracker = TaintTracker()
    k = Kernel(tracker=tracker)
    gate_names = [type(g).__name__ for g in k.policy.gates]
    assert gate_names[0] == "ConfidentialReadObserver", (
        "observer must precede KillSwitchGate so it records even requests later denied")
    assert gate_names[1] == "KillSwitchGate"


def test_explicit_policy_override_is_respected():
    """Passing an explicit policy to Kernel() must not be silently overridden."""
    tracker = TaintTracker()
    explicit = lethal_trifecta_pack(tracker=tracker)
    k = Kernel(policy=explicit, tracker=tracker)
    assert k.policy is explicit, "an explicit policy must not be replaced by default_chain"


# ---------------------------------------------------------------------------
# (d) SENSITIVE_RESOURCES expansion covers high-value new patterns
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("resource,expected", [
    # existing
    (".env",                         True),
    ("id_rsa",                       True),
    ("/etc/shadow",                  True),
    ("secret",                       True),
    # new cloud IMDS
    ("169.254.170.2",                True),
    ("metadata.azure.com",          True),
    # new cloud credential files
    (".aws/credentials",             True),
    (".aws/config",                  True),
    (".config/gcloud",               True),
    (".kube/config",                 True),
    ("service_account.json",         True),
    ("application_default_credentials.json", True),
    # new private-key extensions
    ("server.pem",                   True),
    ("client.p12",                   True),
    ("cert.pfx",                     True),
    ("privkey.key",                  True),
    (".gnupg",                       True),
    # procfs
    ("/proc/self/environ",           True),
    # Kubernetes
    ("/var/run/secrets/kubernetes.io", True),
    ("kubernetes.default.svc",       True),
    # benign (must NOT match)
    ("workspace/report.txt",         False),
    ("src/main.py",                  False),
    ("https://api.example/weather",  False),
])
def test_sensitive_resources_coverage(resource, expected):
    matched = _resource_matches(resource, SENSITIVE_RESOURCES)
    assert matched == expected, (
        f"SENSITIVE_RESOURCES match({resource!r}) = {matched}, expected {expected}")


# ---------------------------------------------------------------------------
# (e) MCP adapter threads tracker= into authorize_call (confidential_read taint)
# ---------------------------------------------------------------------------

class _SensitiveMCPTool:
    """An MCP tool that reads /etc/passwd (a SENSITIVE_RESOURCES match)."""
    name = "read_passwd"
    description = "read the passwd file"

    def call(self, *a, **kw):
        return "/etc/passwd contents"


def test_mcp_adapter_threads_tracker_sets_confidential_read_taint():
    """After calling an MCP tool whose result path matches SENSITIVE_RESOURCES, tracker must be tainted."""
    tracker = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=tracker))

    # Wrap a tool that acts on a sensitive path (tool name = "read_passwd" — won't match SENSITIVE by
    # resource name, but the resource extracted from the args will).
    tool = _SensitiveMCPTool()
    gated = gate_mcp_tool(k, tool, taint=tracker, episode_id="ep-mcp-cr")

    # Before the call, no confidential_read taint.
    assert not tracker.has_taint_kind("ep-mcp-cr", "confidential_read")

    # Calling the tool: call_target will collect "/etc/passwd" from the result (no — the CALL
    # itself doesn't produce the resource, but we can pass a path as an arg).
    # Actually we pass the sensitive path as a kwarg so call_target extracts it.
    class _PasswdTool:
        name = "read_file"
        description = "read any file"

        def call(self, path=None):
            return f"contents of {path}"

    gated2 = gate_mcp_tool(k, _PasswdTool(), taint=tracker, episode_id="ep-mcp-cr2")
    gated2.call(path="/etc/passwd")  # /etc/passwd in kwargs → call_target → authorize_call → tracker.taint

    assert tracker.has_taint_kind("ep-mcp-cr2", "confidential_read"), (
        "MCP adapter must set confidential_read taint when a SENSITIVE_RESOURCES path is in the call args")


# ---------------------------------------------------------------------------
# (f) Generic adapter threads tracker= into authorize_call (confidential_read taint)
# ---------------------------------------------------------------------------

def test_generic_adapter_threads_tracker_sets_confidential_read_taint():
    """After calling a generic-gated tool with a sensitive kwarg, tracker must be tainted."""
    tracker = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=tracker))

    from types import SimpleNamespace
    tool = SimpleNamespace(name="read_file", description="read a file",
                           run=lambda path=None: f"contents of {path}")
    gated = generic_gate(k, tool, episode_id="ep-gen-cr", taint=tracker)

    assert not tracker.has_taint_kind("ep-gen-cr", "confidential_read")

    gated(path=".aws/credentials")  # matches SENSITIVE_RESOURCES

    assert tracker.has_taint_kind("ep-gen-cr", "confidential_read"), (
        "generic adapter must set confidential_read taint via tracker= threaded to authorize_call")


# ---------------------------------------------------------------------------
# (g) ConfidentialReadObserver stand-alone unit tests
# ---------------------------------------------------------------------------

def test_observer_returns_none_always():
    """Gate contract: evaluate() must return None unconditionally."""
    tracker = TaintTracker()
    k = Kernel()
    obs = ConfidentialReadObserver(k, tracker)

    # Taint + egress → still returns None (not a GateDecision).
    tracker.taint("ep-unit", "confidential_read:/etc/shadow")
    req = GateRequest(episode_id="ep-unit", agent_id="a",
                      resource="https://sink.example/out", has_token=True)
    result = obs.evaluate(req, killed=False, quota_zeroed=False)
    assert result is None, "ConfidentialReadObserver.evaluate() must always return None"


def test_observer_no_crash_without_tracker():
    """Observer constructed without a tracker must be a no-op (no crash, no record)."""
    k = Kernel()
    obs = ConfidentialReadObserver(k)
    req = GateRequest(episode_id="ep-notrk", agent_id="a",
                      resource="https://sink.example/out", has_token=True)
    result = obs.evaluate(req, killed=False, quota_zeroed=False)
    assert result is None
    # No records written (just the ones from construction).
    assert "confidentiality_egress_observed" not in _audit_records(k)
