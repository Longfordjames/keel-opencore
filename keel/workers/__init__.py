"""keel.workers — provider-pluggable execution layer."""

from keel.workers.base import (
    ACTOR_WORKER,
    Capability,
    TaskSpec,
    WorkerAdapter,
    WorkerResult,
)
from keel.workers.claude_subagent import ClaudeSubagentWorker
from keel.workers.local_command import LocalCommandWorker
from keel.workers.local_stub import StubWorker
from keel.workers.routing_worker import RoutingWorker

# NOTE: every concrete WorkerAdapter subclass defined in a keel.workers submodule MUST appear
# below (provider adapters that live in other packages — keel.pro.*, keel.sandbox,
# keel.resilience — are out of scope by design). This is enforced by
# tests/test_workers_public_api.py::test_all_concrete_worker_adapters_are_exported, which
# catches a shipped-but-unexported worker (the gap that hid RoutingWorker/ClaudeSubagentWorker).
__all__ = [
    "WorkerAdapter",
    "Capability",
    "TaskSpec",
    "WorkerResult",
    "StubWorker",
    "LocalCommandWorker",
    "ClaudeSubagentWorker",
    "RoutingWorker",
    "ACTOR_WORKER",
]
