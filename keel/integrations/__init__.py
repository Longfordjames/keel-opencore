"""Framework integrations: "Keel slides UNDER your framework."

These adapters let an existing multi-agent framework (LangGraph, the OpenAI Agents SDK,
CrewAI) keep its own control flow while every privileged step is mediated by the Keel
kernel: each tool/node call is authorized (policy + capability token), audited into the
hash-chained log, and hard-stopped when the kill switch fires.

Each adapter LAZILY imports its framework *inside* the relevant function, never at module
top level, so importing keel-core (and this package) never requires the framework to be
installed. The kernel-side gating logic is framework-agnostic and works on plain duck-typed
objects, so the same code path is exercised with or without the real framework present.
"""

from __future__ import annotations

from keel.integrations.autogen_adapter import gate_tool as gate_autogen_tool
from keel.integrations.crewai_adapter import gate_tool as gate_crewai_tool
from keel.integrations.langgraph_adapter import gate_tool as gate_langgraph_tool
from keel.integrations.langgraph_adapter import keel_node
from keel.integrations.openai_agents_adapter import (
    gate_function_tool,
    keel_guardrail,
)

__all__ = [
    "keel_node",
    "gate_langgraph_tool",
    "keel_guardrail",
    "gate_function_tool",
    "gate_crewai_tool",
    "gate_autogen_tool",
]
