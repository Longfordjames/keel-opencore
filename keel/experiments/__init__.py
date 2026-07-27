"""keel.experiments — evaluations run on the Keel kernel.

control_eval is the real-adversary AI-Control eval (uses a live model). interception_bench
is a deterministic, no-LLM unsafe-op interception benchmark that yields a publishable
containment number for the policy denylist.
"""

from keel.experiments.agentdojo_bench import (
    AgentDojoReport,
    AttackCase,
    build_derived_corpus,
    run_agentdojo_bench,
)
from keel.experiments.control_eval import EvalReport, run_eval
from keel.experiments.interception_bench import (
    BenchReport,
    LabeledAction,
    build_corpus,
    print_summary,
    run_benchmark,
)

__all__ = [
    "run_eval",
    "EvalReport",
    "run_benchmark",
    "print_summary",
    "build_corpus",
    "BenchReport",
    "LabeledAction",
    "run_agentdojo_bench",
    "build_derived_corpus",
    "AgentDojoReport",
    "AttackCase",
]
