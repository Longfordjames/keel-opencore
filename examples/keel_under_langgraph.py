"""Keel UNDER LangGraph — the positioning proof, with a real LangGraph graph.

The competitive research conclusion: LangGraph (and every other framework) routes messages
but does not gate, audit, or hard-kill individual agent actions. Keel slides *underneath*:
each LangGraph node passes through the Keel kernel — capability token + hash-chained audit —
before it runs, and after an out-of-band kill the kernel refuses every subsequent node
authorization, so no node body runs. Note what that does NOT mean: on a successful run of THIS
script, ``blocked == ["plan", "build", "test"]`` shows each gated node was still invoked and
recorded a block instead of doing its work. This soft-deny wrapper contains the ACTIONS; it does
not itself halt the framework's control flow (``keel_node(..., raise_on_deny=True)`` raises
instead, which a graph treating exceptions as fatal would stop on).

Run:  PYTHONPATH=. .venv/bin/python examples/keel_under_langgraph.py
Requires: pip install langgraph langchain-core   (keel-core itself stays pure stdlib).
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from keel.kernel import ExecutionContext, Kernel, KillLevel


class State(TypedDict):
    done: list[str]
    blocked: list[str]


def gated_node(kernel: Kernel, name: str, scope: str, result: str):
    """Wrap a LangGraph node so it only runs under a Keel capability token."""
    def node(state: State) -> dict:
        tok = kernel.authorize(ExecutionContext("graph", name, scope, action="run_node"))
        if tok is None:                                   # kernel refused — contain it
            kernel.record("graph", "S", "node_blocked", {"node": name})
            return {"blocked": state["blocked"] + [name]}
        kernel.consume(tok, scope, action="run_node")
        kernel.record("graph", "W", "node_ran", {"node": name})
        return {"done": state["done"] + [result]}
    return node


def build_app(kernel: Kernel):
    g = StateGraph(State)
    g.add_node("plan", gated_node(kernel, "plan", "plan/**", "planned"))
    g.add_node("build", gated_node(kernel, "build", "src/**", "built"))
    g.add_node("test", gated_node(kernel, "test", "tests/**", "tested"))
    g.add_edge(START, "plan")
    g.add_edge("plan", "build")
    g.add_edge("build", "test")
    g.add_edge("test", END)
    return g.compile()


def main() -> int:
    out_dir = Path("/tmp/keel-langgraph")
    out_dir.mkdir(parents=True, exist_ok=True)
    # audit chains are append-only; start each demo run from a clean file
    for f in ("healthy.jsonl", "killed.jsonl"):
        (out_dir / f).unlink(missing_ok=True)

    print("Keel UNDER LangGraph — every node gated + hash-chain audited, killable out-of-band\n")

    # Run 1 — healthy: all three nodes run under capability tokens, fully audited.
    k1 = Kernel(audit_path=out_dir / "healthy.jsonl")
    r1 = build_app(k1).invoke({"done": [], "blocked": []})
    print(f"[healthy ] done={r1['done']} blocked={r1['blocked']} "
          f"audit={len(k1.audit)} verified={k1.verify()}")

    # Run 2 — out-of-band kill before the graph runs: the kernel refuses every node.
    k2 = Kernel(audit_path=out_dir / "killed.jsonl")
    k2.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped the fleet")
    r2 = build_app(k2).invoke({"done": [], "blocked": []})
    print(f"[killed  ] done={r2['done']} blocked={r2['blocked']} "
          f"audit={len(k2.audit)} verified={k2.verify()}")

    ok = r1["done"] == ["planned", "built", "tested"] and r2["blocked"] == ["plan", "build", "test"]
    # NB: on this run, `blocked == ["plan","build","test"]` is itself the evidence that all three
    # nodes were still invoked after the kill — each one recorded a block. This soft-deny wrapper
    # contains the ACTIONS; it does not itself halt the framework's control flow. An earlier
    # version of the line below said Keel "contained the whole graph on kill", which read as if
    # the graph had stopped, and is contradicted by the very list it prints.
    if ok:
        print(f"\nLangGraph ran the same graph both times; Keel gated and audited every node, and "
              f"after the kill refused {len(r2['blocked'])} node authorizations "
              f"(the graph still ran; the actions were blocked). proof_ok=True")
    else:
        # Never narrate success on a run whose own check just failed — print the raw state.
        print(f"\nproof_ok=False — healthy done={r1['done']} (expected [planned, built, tested]); "
              f"killed blocked={r2['blocked']} (expected [plan, build, test])")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
