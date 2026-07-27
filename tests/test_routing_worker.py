"""Tests for RoutingWorker.

Covers:
- Routing to the correct worker based on scope prefix.
- Fallback when no prefix matches.
- Audit chain contains a routing_decision record.
- result.worker is set to 'router:<inner_name>'.
- Empty routes list always uses fallback.
- Integration with real Kernel + Capability (built exactly as Scheduler._run_one does).
"""

from __future__ import annotations

import pytest

from keel.kernel.kernel import Kernel
from keel.kernel.types import ExecutionContext
from keel.workers.base import Capability, TaskSpec, WorkerAdapter, WorkerResult
from keel.workers.routing_worker import RoutingWorker


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

class StubA(WorkerAdapter):
    name = "stubA"

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        return WorkerResult(task_id=task.task_id, ok=True, worker=self.name)


class StubB(WorkerAdapter):
    name = "stubB"

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        return WorkerResult(task_id=task.task_id, ok=True, worker=self.name)


class FallbackStub(WorkerAdapter):
    name = "fallback"

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        return WorkerResult(task_id=task.task_id, ok=True, worker=self.name)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_kernel() -> Kernel:
    return Kernel()


def _make_cap(kernel: Kernel, scope: str, episode_id: str = "ep-rw") -> Capability:
    """Build a real Capability exactly as Scheduler._run_one does."""
    ctx = ExecutionContext(
        episode_id=episode_id,
        agent_id="t1",
        scope=scope,
        risk_snapshot=kernel.risk_state,
    )
    token = kernel.authorize(ctx, quota=20)
    assert token is not None, "Kernel refused to authorize — check config"
    return Capability(kernel, token, scope)


def _audit_actions(kernel: Kernel) -> list[str]:
    return [r.action for r in kernel.audit.records()]


def _make_router() -> RoutingWorker:
    return RoutingWorker(
        routes=[("src/", StubA()), ("docs/", StubB())],
        fallback=FallbackStub(),
    )


# ---------------------------------------------------------------------------
# Tests: basic routing
# ---------------------------------------------------------------------------

def test_routes_to_stub_a_on_src_prefix():
    kernel = _make_kernel()
    cap = _make_cap(kernel, "src/main.py")
    router = _make_router()
    task = TaskSpec("t1", "ep-rw", "compile", scope="src/main.py")

    result = router.run(task, cap)

    assert result.ok is True
    assert result.worker == "router:stubA"


def test_routes_to_stub_b_on_docs_prefix():
    kernel = _make_kernel()
    cap = _make_cap(kernel, "docs/index")
    router = _make_router()
    task = TaskSpec("t1", "ep-rw", "render", scope="docs/index")

    result = router.run(task, cap)

    assert result.ok is True
    assert result.worker == "router:stubB"


def test_routes_to_fallback_on_unmatched_scope():
    kernel = _make_kernel()
    cap = _make_cap(kernel, "build/**")
    router = _make_router()
    task = TaskSpec("t1", "ep-rw", "build", scope="build/**")

    result = router.run(task, cap)

    assert result.ok is True
    assert result.worker == "router:fallback"


# ---------------------------------------------------------------------------
# Tests: audit record
# ---------------------------------------------------------------------------

def test_routing_decision_recorded_in_audit():
    kernel = _make_kernel()
    cap = _make_cap(kernel, "src/main.py")
    router = _make_router()
    task = TaskSpec("t1", "ep-rw", "compile", scope="src/main.py")

    router.run(task, cap)

    assert "routing_decision" in _audit_actions(kernel)


def test_routing_decision_payload_for_matched_prefix():
    kernel = _make_kernel()
    cap = _make_cap(kernel, "src/lib.py")
    router = _make_router()
    task = TaskSpec("t1", "ep-rw", "lint", scope="src/lib.py")

    router.run(task, cap)

    records = kernel.audit.records()
    rd = next(r for r in records if r.action == "routing_decision")
    assert rd.payload["scope"] == "src/lib.py"
    assert rd.payload["routed_to"] == "stubA"
    assert rd.payload["matched_prefix"] == "src/"


def test_routing_decision_payload_for_fallback():
    kernel = _make_kernel()
    cap = _make_cap(kernel, "build/**")
    router = _make_router()
    task = TaskSpec("t1", "ep-rw", "build", scope="build/**")

    router.run(task, cap)

    records = kernel.audit.records()
    rd = next(r for r in records if r.action == "routing_decision")
    assert rd.payload["routed_to"] == "fallback"
    assert rd.payload["matched_prefix"] == ""


# ---------------------------------------------------------------------------
# Tests: empty routes list always uses fallback
# ---------------------------------------------------------------------------

def test_empty_routes_always_uses_fallback():
    kernel = _make_kernel()
    cap = _make_cap(kernel, "src/main.py")
    router = RoutingWorker(routes=[], fallback=FallbackStub())
    task = TaskSpec("t1", "ep-rw", "anything", scope="src/main.py")

    result = router.run(task, cap)

    assert result.ok is True
    assert result.worker == "router:fallback"
    assert "routing_decision" in _audit_actions(kernel)


# ---------------------------------------------------------------------------
# Tests: name property
# ---------------------------------------------------------------------------

def test_name_property_reflects_fallback():
    router = RoutingWorker(routes=[], fallback=FallbackStub())
    assert router.name == "router:fallback"


def test_name_property_with_different_fallback():
    router = RoutingWorker(routes=[("src/", StubA())], fallback=StubB())
    assert router.name == "router:stubB"


# ---------------------------------------------------------------------------
# Integration: real Kernel + Capability, check audit chain integrity
# ---------------------------------------------------------------------------

def test_integration_real_kernel_audit_chain():
    """Build Capability exactly as Scheduler._run_one does, then run the router."""
    kernel = _make_kernel()
    scope = "src/main.py"
    episode_id = "ep-integration"

    ctx = ExecutionContext(
        episode_id=episode_id,
        agent_id="task-1",
        scope=scope,
        risk_snapshot=kernel.risk_state,
    )
    token = kernel.authorize(ctx, quota=10)
    assert token is not None
    cap = Capability(kernel, token, scope)

    router = _make_router()
    task = TaskSpec("task-1", episode_id, "compile src", scope=scope)

    result = router.run(task, cap)

    assert result.ok is True
    assert result.worker == "router:stubA"

    actions = _audit_actions(kernel)
    assert "routing_decision" in actions

    # The audit chain must be internally consistent after the routing run.
    assert kernel.verify()


def test_integration_fallback_real_kernel():
    """Unmatched scope -> fallback -> routing_decision with empty matched_prefix."""
    kernel = _make_kernel()
    scope = "other/stuff"
    episode_id = "ep-fallback"

    ctx = ExecutionContext(
        episode_id=episode_id,
        agent_id="task-2",
        scope=scope,
        risk_snapshot=kernel.risk_state,
    )
    token = kernel.authorize(ctx, quota=10)
    assert token is not None
    cap = Capability(kernel, token, scope)

    router = _make_router()
    task = TaskSpec("task-2", episode_id, "other work", scope=scope)

    result = router.run(task, cap)

    assert result.ok is True
    assert result.worker == "router:fallback"

    records = kernel.audit.records()
    rd = next(r for r in records if r.action == "routing_decision")
    assert rd.payload["matched_prefix"] == ""
    assert rd.payload["routed_to"] == "fallback"

    assert kernel.verify()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
