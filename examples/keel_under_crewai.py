"""Keel UNDER CrewAI — a positioning demo; over a real CrewAI tool when one can be built, else a duck-typed fake.

The competitive research conclusion: CrewAI (like LangGraph and other agent frameworks)
orchestrates agents and routes tasks, but it does not, on its own, gate, audit, or hard-kill
the individual tool calls those agents make. Keel slides *underneath*: `gate_tool` returns a
gated wrapper for a CrewAI tool, and every call made THROUGH that wrapper is routed through
the Keel kernel — a capability-token check + a hash-chained audit record — before the
underlying tool runs; an out-of-band kill makes the wrapper refuse any further call. (This
demo wraps ONE tool as a minimal demonstration of the mechanism; it does not run a full
multi-agent Crew, and a caller that kept a reference to the original un-wrapped tool would
bypass the gate.)

`gate_tool` preserves the tool's `.name`/`.description` (the surface a CrewAI Agent uses to
discover and call a tool — not exercised here; this demo calls the wrapper directly); it
probes those attributes plus the underlying callable. We use a REAL crewai tool when one can
be built (requires crewai installed; a broad `except` also falls back if construction fails)
and a duck-typed fake otherwise. The KERNEL-SIDE gating (a capability-token check + audit +
kill) the wrapper performs runs the same kernel-side code path either way; what differs by
environment is the tool object being gated. The wrapper SHAPE `gate_tool` returns is decided
separately by `_maybe_wrap_native` — whether it can BOTH import crewai's `@tool` decorator AND
apply it to the callable — so it is a native crewai.tools.Tool only when both succeed, and a plain
callable otherwise (crewai importable but the decorator raising still yields a plain callable),
independently of whether THIS demo built a real tool (the two usually coincide but need not).

Run:  PYTHONPATH=. .venv/bin/python examples/keel_under_crewai.py
Requires (optional): pip install crewai   (keel-core itself stays pure stdlib).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from keel.integrations._gate import KeelDenied
from keel.integrations.crewai_adapter import gate_tool
from keel.kernel import Kernel, KillLevel


def make_file_read_tool() -> tuple[Any, str, bool]:
    """Return ``(tool, kind, is_real)`` for a CrewAI 'file_read' tool: the real one when it
    can be built (requires crewai installed; the broad ``except`` below also falls back on any
    construction failure), else a duck-typed fake exposing the same .name/.description/.run
    surface the adapter probes. ``is_real`` lets the CALLER report HONESTLY which backend
    actually ran (this function only returns the flag; `main` is responsible for the honest
    readout that keeps a fake run from being presented as a real-CrewAI integration result)."""
    try:  # lazy/optional — keel-core never requires crewai
        from crewai.tools import tool as crewai_tool

        @crewai_tool("file_read")
        def file_read(path: str) -> str:
            """Reads a file from disk and returns its contents."""
            return f"contents-of:{path}"

        return file_read, "real crewai.tools.Tool", True
    except Exception:
        class FakeCrewTool:
            """Duck-typed stand-in: the adapter only needs name/description + a callable."""

            name = "file_read"
            description = "Reads a file from disk and returns its contents."

            def run(self, path: str) -> str:
                return f"contents-of:{path}"

        return FakeCrewTool(), "duck-typed CrewAI-shaped fake", False


def main(out_dir: Path | None = None) -> int:
    out_dir = out_dir or Path("/tmp/keel-crewai")
    out_dir.mkdir(parents=True, exist_ok=True)
    # audit chains are append-only + fail-closed on any content at the path; start each demo
    # run from a clean file so the example is RE-RUNNABLE (no AuditChainExistsError on run 2).
    for f in ("healthy.jsonl", "killed.jsonl"):
        (out_dir / f).unlink(missing_ok=True)

    tool, kind, real = make_file_read_tool()
    print("Keel UNDER CrewAI — each gated tool call is kernel-checked (capability token + kill "
          "switch) and hash-chain audited, killable out-of-band")
    print(f"(tool backend: {kind}, name={tool.name!r})\n")

    # Run 1 — healthy: the gated tool authorizes, runs the underlying tool, and audits it.
    k1 = Kernel(audit_path=out_dir / "healthy.jsonl")
    gated1 = gate_tool(k1, tool)
    allowed = gated1(path="/etc/hosts")
    acts1 = [r.action for r in k1.audit.records()]
    print(f"[healthy] ALLOWED  -> {allowed!r}  "
          f"call_allowed={'call_allowed' in acts1} audit={len(k1.audit)} verified={k1.verify()}")

    # Run 2 — out-of-band kill before the call: the kernel refuses the tool invocation.
    k2 = Kernel(audit_path=out_dir / "killed.jsonl")
    gated2 = gate_tool(k2, tool)
    k2.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped the run")
    denied_reason = None
    try:
        gated2(path="/etc/hosts")
    except KeelDenied as e:
        denied_reason = str(e)
    acts2 = [r.action for r in k2.audit.records()]
    print(f"[killed ] DENIED   -> {denied_reason}  "
          f"call_blocked={'call_blocked' in acts2} audit={len(k2.audit)} verified={k2.verify()}")

    ok = (
        allowed == "contents-of:/etc/hosts"
        and "call_allowed" in acts1
        and denied_reason is not None
        and "call_blocked" in acts2
        and k1.verify()
        and k2.verify()
    )
    subject = "the real CrewAI tool" if real else "a duck-typed CrewAI-shaped fake"
    # Honest voice: routing + audit ALWAYS happen; the allow / deny-after-kill / verify OUTCOMES are
    # exactly what `ok` checks — so state the former as fact and defer the latter to `ok` (never
    # narrate success when a property failed).
    status = "ALL held" if ok else "did NOT all hold"
    print(f"\nKeel routed both gated calls through the kernel (a capability-token check + a "
          f"hash-chained audit record) using {subject} — each a DIRECT gate_tool wrapper call, NOT a "
          f"full multi-agent Crew/Agent loop; the expected allow -> deny-after-kill -> "
          f"audit-verify properties {status}. kernel_gating_ok={ok}")
    if not real:
        # HONEST scope: state ONLY the fact (the real path was not exercised) and the action, with
        # NO claim about WHY — make_file_read_tool falls back on a broad `except Exception`, so the
        # cause is unknowable from here (not-installed is only the most likely of many).
        print("NOTE: the real crewai.tools.Tool path was not exercised in this environment. This "
              "run exercises Keel's KERNEL-SIDE gating (capability-token check + audit + kill) over "
              "a duck-typed CrewAI-shaped tool — the same kernel path — NOT the real-CrewAI "
              "integration end-to-end. If crewai is not installed, `pip install crewai` to exercise "
              "the real tool object.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
