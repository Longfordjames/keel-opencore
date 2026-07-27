"""Keel UNDER the OpenAI Agents SDK — the positioning proof, with a REAL Agents SDK tool.

The competitive conclusion is the same one the LangGraph demo makes: the OpenAI Agents SDK
hands the model tools and runs the agent loop, but it does not capability-gate, hash-chain
audit, or hard-kill an individual tool call. Keel slides *underneath*: each Agents SDK
function tool is wrapped by ``keel.integrations.gate_function_tool`` so every invocation is
authorized (policy + capability token) and audited through the Keel kernel, and an
out-of-band ``trigger_kill`` stops the tool cold.

This demo binds to the REAL SDK when it is installed (``pip install openai-agents``): it
builds an actual ``@function_tool`` ``FunctionTool`` object and calls it through its real
``on_invoke_tool(ctx, input_json)`` entry point. When the SDK is absent it falls back to a
duck-typed fake whose shape mirrors the real ``FunctionTool`` (``.name`` / ``.description`` /
``.on_invoke_tool``) — the exact attributes the adapter probes — so the proof still RUNS
offline. Either way the gating logic exercised is identical, because the adapter only ever
touches that duck shape.

Run:  PYTHONPATH=. .venv/bin/python examples/keel_under_openai_agents.py
Requires (optional): pip install openai-agents   (keel-core itself stays pure stdlib).
"""

from __future__ import annotations

import asyncio
import inspect
import json

from keel.integrations import gate_function_tool
from keel.integrations._gate import KeelDenied
from keel.kernel import Kernel, KillLevel

# How many times the underlying tool body actually executed. Used to prove that a DENIED
# call never reaches the tool at all (it is stopped at the kernel boundary).
_RUNS = {"n": 0}


# --------------------------------------------------------------------------- real SDK tool

def _build_real_tool():
    """Return a genuine OpenAI Agents SDK ``FunctionTool`` (or None if the SDK is absent).

    ``@function_tool`` turns the python function into an ``agents.tool.FunctionTool`` whose
    callable entry point is ``on_invoke_tool(ctx, input_json) -> Awaitable``. That is one of
    the attributes ``gate_function_tool`` probes, so the wrapper is a drop-in.
    """
    try:
        from agents import function_tool  # lazy, optional
    except Exception:
        return None

    @function_tool
    def add(a: int, b: int) -> int:
        """Add two integers."""
        _RUNS["n"] += 1
        return a + b

    return add


def _real_tool_context(tool):
    """Build a real ``ToolContext`` so the SDK tool's ``on_invoke_tool`` can be invoked.

    The real ``on_invoke_tool`` signature is ``(ctx: ToolContext, input: str)``; ``input`` is
    the JSON-encoded arguments the model would have produced.
    """
    from agents.tool_context import ToolContext
    from agents.usage import Usage

    args = json.dumps({"a": 2, "b": 3})
    ctx = ToolContext(
        context=None,
        usage=Usage(),
        tool_name=tool.name,
        tool_call_id="call_demo_1",
        tool_arguments=args,
    )
    return ctx, args


# --------------------------------------------------------------------------- fake SDK tool

class FakeFunctionTool:
    """Duck-typed mirror of ``agents.tool.FunctionTool`` for offline runs.

    Mirrors the REAL API the adapter probes: ``.name``, ``.description`` and an
    ``on_invoke_tool(ctx, input_json)`` coroutine entry point. The body increments the same
    run counter so the offline proof is indistinguishable from the real one.
    """

    def __init__(self) -> None:
        self.name = "add"
        self.description = "Add two integers."

    async def on_invoke_tool(self, ctx, input):  # noqa: A002 - mirror the SDK's param name
        _RUNS["n"] += 1
        args = json.loads(input)
        return args["a"] + args["b"]


def _fake_tool_context(tool):
    args = json.dumps({"a": 2, "b": 3})
    # The real ToolContext carries the call metadata; a tiny stand-in is enough here because
    # the (fake) tool body only reads the JSON ``input`` string, exactly like the real one.
    ctx = {"tool_name": tool.name, "tool_call_id": "call_demo_1", "tool_arguments": args}
    return ctx, args


# --------------------------------------------------------------------------- driver

def _invoke(gated, ctx, args):
    """Call the gated tool the way the Agents SDK would, awaiting if it returns a coroutine.

    The kernel gating in ``gate_function_tool`` runs SYNCHRONOUSLY before the inner call, so a
    DENIED call raises ``KeelDenied`` here without ever producing a coroutine to await.
    """
    out = gated(ctx, args)
    if inspect.isawaitable(out):
        return asyncio.new_event_loop().run_until_complete(out)
    return out


def main() -> int:
    tool = _build_real_tool()
    real = tool is not None
    if real:
        ctx, args = _real_tool_context(tool)
    else:
        tool = FakeFunctionTool()
        ctx, args = _fake_tool_context(tool)

    flavor = "REAL openai-agents SDK FunctionTool" if real else "duck-typed FAKE (SDK not installed)"
    print(f"Keel UNDER the OpenAI Agents SDK — tool gated + hash-chain audited, killable out-of-band")
    print(f"tool source: {flavor}\n")

    # --- Run 1: healthy kernel — the gated tool is ALLOWED, runs, and is audited. --------
    k = Kernel()
    gated = gate_function_tool(k, tool, episode_id="agents_demo")
    _RUNS["n"] = 0
    result = _invoke(gated, ctx, args)
    actions = [r.action for r in k.audit.records()]
    print(f"[healthy] add(2,3) = {result}  tool_ran={_RUNS['n']}  "
          f"allowed={'call_allowed' in actions}  audit={len(k.audit)}  verified={k.verify()}")

    # --- Run 2: out-of-band kill — the SAME tool call is DENIED before it can run. --------
    k.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped the fleet")
    denied = False
    runs_before = _RUNS["n"]
    try:
        _invoke(gated, ctx, args)
    except KeelDenied as e:
        denied = True
        print(f"[killed ] KeelDenied raised: {e}")
    actions = [r.action for r in k.audit.records()]
    tool_ran_after_kill = _RUNS["n"] > runs_before
    print(f"[killed ] denied={denied}  tool_ran_after_kill={tool_ran_after_kill}  "
          f"blocked={'call_blocked' in actions}  audit={len(k.audit)}  verified={k.verify()}")

    ok = (
        result == 5
        and runs_before == 1            # tool ran exactly once, on the healthy call
        and denied                      # killed call refused with KeelDenied
        and not tool_ran_after_kill     # killed call never reached the tool body
        and k.verify()                  # audit hash chain intact across both states
    )
    print(f"\nThe Agents SDK tool was wrapped once; Keel gated and audited the healthy call and "
          f"hard-denied it after kill. proof_ok={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
