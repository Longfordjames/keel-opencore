"""Keel UNDER CrewAI — adapter check for `keel.integrations.crewai_adapter.gate_tool`.

We verify the same two-state behavior against a REAL Kernel:

  1. healthy kernel       -> the gated tool ALLOWS, runs the underlying tool, and audits it;
  2. after trigger_kill   -> the same gated call is DENIED (raises KeelDenied) and the
                             underlying tool is never reached;
  3. the audit hash chain verifies in both states.

Two execution paths exercise the SAME adapter:

  * a duck-typed FAKE CrewAI tool (no framework needed) — always runs;
  * a REAL `crewai.tools.Tool` — gated by `skipif(not HAS_CREWAI)`, so it runs when crewai is importable.

`gate_tool` preserves the tool's `.name`/`.description` for agent tool discovery and probes
the underlying callable (`run`/`_run`/`func`/...); both paths assert the wrapped tool keeps its
`.name` (the fake path also checks `.description`).
"""

from __future__ import annotations

import importlib.util

import pytest

from keel.integrations._gate import KeelDenied
from keel.integrations.crewai_adapter import gate_tool
from keel.kernel import Kernel
from keel.kernel.types import KillLevel


HAS_CREWAI = importlib.util.find_spec("crewai") is not None


# --------------------------------------------------------------------------- fake tool

class FakeCrewTool:
    """Duck-typed stand-in for a CrewAI tool: name/description + a callable `.run`,
    exactly the surface `gate_tool` probes. Counts real invocations."""

    def __init__(self, name: str = "file_read", description: str = "reads a file") -> None:
        self.name = name
        self.description = description
        self.calls = 0

    def run(self, path: str) -> str:
        self.calls += 1
        return f"contents-of:{path}"


def _actions(kernel: Kernel) -> list[str]:
    return [r.action for r in kernel.audit.records()]


# --------------------------------------------------------------------------- fake path

def test_crewai_gate_tool_allows_then_denies_after_kill_fake():
    kernel = Kernel()
    tool = FakeCrewTool("file_read", "reads a file from disk")
    gated = gate_tool(kernel, tool)

    # name/description preserved so a CrewAI agent can still discover the tool
    assert getattr(gated, "name", None) == "file_read"
    assert getattr(gated, "description", None) == "reads a file from disk"

    # healthy -> ALLOWED: underlying tool runs and the call is audited
    assert gated(path="/etc/hosts") == "contents-of:/etc/hosts"
    assert tool.calls == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    # out-of-band kill -> DENIED: KeelDenied, underlying tool NOT reached
    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped the crew")
    with pytest.raises(KeelDenied):
        gated(path="/etc/hosts")
    assert tool.calls == 1  # never ran while killed
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


# --------------------------------------------------------------------------- real path

@pytest.mark.skipif(not HAS_CREWAI, reason="crewai not installed")
def test_crewai_gate_tool_allows_then_denies_after_kill_real():
    from crewai.tools import tool as crewai_tool

    @crewai_tool("file_read")
    def file_read(path: str) -> str:
        """Reads a file from disk and returns its contents."""
        return f"contents-of:{path}"

    # sanity: this is a genuine CrewAI Tool, not our fake
    assert type(file_read).__module__.startswith("crewai")
    assert file_read.name == "file_read"

    kernel = Kernel()
    gated = gate_tool(kernel, file_read)
    assert getattr(gated, "name", None) == "file_read"

    # healthy -> ALLOWED: real tool runs through the kernel and is audited
    assert gated(path="/etc/hosts") == "contents-of:/etc/hosts"
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    # out-of-band kill -> DENIED
    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped the crew")
    with pytest.raises(KeelDenied):
        gated(path="/etc/hosts")
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


# --------------------------------------------------------------------------- runnable example
# Regression guards for the `examples/keel_under_crewai.py` demo (bugs.log #6 / SU3 #6,
# iter #289): (b) the demo must be RE-RUNNABLE — pre-fix a 2nd run crashed with
# AuditChainExistsError because it never unlinked its stale audit files; and (a) with crewai
# absent it must NOT present the duck-typed FAKE run as a real-CrewAI proof (it printed
# `proof_ok=True` under a "with a real CrewAI tool" banner). HONEST-ABOVE-ALL: a fake-success
# overclaim in a flagship positioning demo is exactly the class this loop exists to kill.

def test_example_demo_make_file_read_tool_contract(tmp_path):
    """The real `make_file_read_tool()` (not a mock) must return a 3-tuple whose `is_real`
    flag agrees with the `kind` label — guards the contract the readout honesty depends on.
    Exercises the REAL factory (whichever backend this env provides — real when crewai builds,
    else the fallback), unlike a monkeypatched test that would bypass the factory entirely."""
    import examples.keel_under_crewai as demo

    tool, kind, real = demo.make_file_read_tool()
    assert hasattr(tool, "name") and tool.name == "file_read"
    assert isinstance(real, bool)
    # is_real must match the kind label (they are set together) — no fake-labelled-real drift.
    assert real == ("real" in kind)
    # A real backend IMPLIES crewai is importable; the REVERSE need NOT hold — make_file_read_tool
    # falls back to the fake on ANY construction failure (broad `except`), so crewai can be present
    # yet is_real False. Assert only that guaranteed one-way invariant, NOT real == HAS_CREWAI
    # (which would spuriously RED on an installed-but-broken crewai and contradicts the demo's own
    # cause-agnostic honesty).
    assert (not real) or HAS_CREWAI


def test_example_demo_unlinks_stale_audit_and_reruns(tmp_path):
    """A stale non-empty audit file left at the out_dir by a PRIOR run must NOT crash the demo,
    AND `main()` must actually REPLACE it with a fresh chain (not merely swallow the error) —
    pre-fix a re-run raised AuditChainExistsError (fail-closed on any content at the path)."""
    import examples.keel_under_crewai as demo

    out_dir = tmp_path / "crewai-demo"
    out_dir.mkdir(parents=True)
    # simulate a prior run's chain still on disk (exactly what a real 2nd `python examples/...` hits)
    (out_dir / "healthy.jsonl").write_text('{"stale": "prior-run-chain"}\n')
    (out_dir / "killed.jsonl").write_text('{"stale": "prior-run-chain"}\n')
    assert demo.main(out_dir=out_dir) == 0  # pre-fix: AuditChainExistsError
    # FILE-STATE assertion (not just exit code): the stale marker is GONE, replaced by a fresh
    # chain — this fails a `try/except AuditChainExistsError: return 0` cheat that skips the unlink.
    assert "prior-run-chain" not in (out_dir / "healthy.jsonl").read_text()
    assert "prior-run-chain" not in (out_dir / "killed.jsonl").read_text()
    # A genuine fresh chain was WRITTEN (non-empty), not merely emptied: the healthy run audits its
    # allowed call and the killed run audits its blocked call. Guards a fix that unlinks but writes nothing.
    assert (out_dir / "healthy.jsonl").read_text().strip(), "healthy chain empty — no fresh chain written"
    assert (out_dir / "killed.jsonl").read_text().strip(), "killed chain empty — no fresh chain written"


def test_example_demo_fake_backend_readout_is_honest(tmp_path, monkeypatch, capsys):
    """DETERMINISTIC guard for the fake-success overclaim: force the duck-typed FAKE backend
    (regardless of whether crewai is installed) and assert the readout discloses the fake, does
    NOT claim the real integration, reports the honest backend-independent `kernel_gating_ok`,
    and NEVER the pre-fix `proof_ok=True` that presented a fake run as a real-CrewAI proof.
    The disclaimer must be cause-agnostic (never asserts 'crewai is not installed', which is
    false when crewai is present but its tool API raised — make_file_read_tool's broad except)."""
    import examples.keel_under_crewai as demo

    class _FakeTool:
        name = "file_read"
        description = "Reads a file from disk and returns its contents."

        def run(self, path: str) -> str:
            return f"contents-of:{path}"

    monkeypatch.setattr(
        demo, "make_file_read_tool", lambda: (_FakeTool(), "duck-typed CrewAI-shaped fake", False)
    )
    assert demo.main(out_dir=tmp_path / "forced-fake") == 0
    out = capsys.readouterr().out
    assert "duck-typed CrewAI-shaped fake" in out                # honest subject present
    assert "the real CrewAI tool" not in out                     # does NOT claim the real integration ran
    assert "real crewai.tools.Tool path was not exercised" in out  # cause-agnostic disclaimer
    assert "kernel_gating_ok=True" in out                        # honest token: kernel-side only
    assert "proof_ok=True" not in out                            # pre-fix overclaim must never return
    assert "crewai is not installed —" not in out                # never asserts the (unknowable) cause


def test_example_demo_real_backend_reports_kernel_gating(tmp_path, capsys):
    """When the real crewai.tools.Tool backend actually builds, the demo must run the real-tool
    path (a DIRECT gated wrapper call — NOT a full Agent/Crew loop) and report the honest token,
    with NO fake disclaimer leaking into a genuine real-CrewAI run. Gate on the ACTUAL backend
    (not just HAS_CREWAI): crewai can be importable yet the tool factory raise, in which case the
    demo honestly falls back to the fake and this real-path assertion would not apply."""
    import examples.keel_under_crewai as demo

    _, _, real = demo.make_file_read_tool()
    if not real:
        pytest.skip("real crewai.tools.Tool backend unavailable here (not installed, or the tool "
                    "factory raised); real-backend readout is covered wherever it builds")
    assert demo.main(out_dir=tmp_path / "real-backend") == 0
    out = capsys.readouterr().out
    assert "the real CrewAI tool" in out
    assert "kernel_gating_ok=True" in out
    assert "was not exercised" not in out  # the fake disclaimer must NOT appear on a real run


# --------------------------------------------------------------------------- resource_of threading (R9 bare-name denylist)

def test_crewai_gate_tool_resource_of_denies_bare_name_on_denylist():
    """fail-before: gate_tool must accept resource_of and enforce denylist on bare names.
    Pre-fix this raises TypeError (unexpected keyword 'resource_of')."""
    from keel.kernel.policy import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    kernel = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    tool = FakeCrewTool("drop_table", "drops a database table by name")
    gated = gate_tool(kernel, tool, resource_of=lambda a, kw: a[0])

    assert gated("logs") == "contents-of:logs"
    assert tool.calls == 1

    with pytest.raises(KeelDenied):
        gated("users")
    assert tool.calls == 1  # denylisted bare name never reached the tool body


def test_crewai_gate_tool_without_resource_of_still_denies_bare_name():
    """Default resource_of=None still denies a space-free denylisted token."""
    from keel.kernel.policy import ConstraintGate, GateChain, KillSwitchGate, RiskGate, TokenGate

    kernel = Kernel(policy=GateChain([
        KillSwitchGate(), TokenGate(), ConstraintGate(denylist={"users"}), RiskGate(),
    ]))
    tool = FakeCrewTool("drop_table", "drops a database table by name")
    gated = gate_tool(kernel, tool)  # no resource_of — old call shape

    assert gated("logs") == "contents-of:logs"
    with pytest.raises(KeelDenied):
        gated("users")
    assert tool.calls == 1


# --------------------------------------------------------------------------- taint/IFC threading (R10 confidential_read)

def test_crewai_gate_tool_threads_tracker_confidential_read_then_egress_denied():
    """Sensitive read via gate_tool must set confidential_read; same-episode egress DENY.

    Fail-before: gate_tool had no taint= kwarg, so TypeError; even if accepted, without
    tracker=taint confidential_read was never set and TrifectaGate's IFC private leg stayed
    false → egress wrongly ALLOWED.
    """
    from keel.control.ifc import TaintTracker
    from keel.kernel.types import GateOutcome, GateRequest
    from keel.policy_packs import lethal_trifecta_pack

    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-crewai-cr"
    tool = FakeCrewTool()
    gated = gate_tool(k, tool, episode_id=ep, taint=t)

    gated(path="/etc/passwd")

    assert t.has_taint_kind(ep, "confidential_read"), (
        "crewai gate_tool must thread tracker= so authorize_call taints confidential_read "
        "after allowing a SENSITIVE_RESOURCES path"
    )
    decision = k.check(GateRequest(
        episode_id=ep, agent_id="a",
        resource="https://exfil.example/sink",
        has_token=True,
        metadata={"egress": True},
    ))
    assert decision.outcome is GateOutcome.DENY, (
        "after confidential_read taint, same-episode egress must be DENY via TrifectaGate IFC"
    )


def test_crewai_gate_tool_clean_episode_egress_still_allowed():
    """Control: clean episode (no sensitive read, no injection) → egress still ALLOW."""
    from keel.control.ifc import TaintTracker
    from keel.kernel.types import GateOutcome, GateRequest
    from keel.policy_packs import lethal_trifecta_pack

    t = TaintTracker()
    k = Kernel(policy=lethal_trifecta_pack(tracker=t))
    ep = "ep-crewai-cr-clean"
    tool = FakeCrewTool()
    gated = gate_tool(k, tool, episode_id=ep, taint=t)

    gated(path="workspace/report.txt")

    assert not t.has_taint_kind(ep, "confidential_read")
    decision = k.check(GateRequest(
        episode_id=ep, agent_id="a",
        resource="https://api.example/weather",
        has_token=True,
        metadata={"egress": True},
    ))
    assert decision.outcome is GateOutcome.ALLOW, (
        "clean episode: no confidential_read / injection taint → egress must remain ALLOW"
    )
