"""Tests for BudgetScheduler — per-task budget gating before kernel dispatch."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from keel.governance import BudgetConfig, BudgetLedger
from keel.kernel import Kernel
from keel.kernel.policy import ConstraintGate, GateChain
from keel.runtime.orchestrator import Orchestrator
from keel.scheduler.budget_aware import BudgetScheduler
from keel.scheduler.commander import Commander, FixedDAGPlanner
from keel.workers.base import TaskSpec
from keel.workers.local_stub import StubWorker


def test_budget_scheduler_denies_after_cap_exhausted(tmp_path: Path):
    hard_cap = 0.06
    cost_per_task = 0.03
    affordable = int(hard_cap / cost_per_task)

    kernel = Kernel(audit_path=tmp_path / "audit.jsonl")
    ledger = BudgetLedger(BudgetConfig(hard_cap_usd=hard_cap))
    tasks = [
        TaskSpec(f"t{i}", "", f"job {i}", scope=f"lane{i}/**")
        for i in range(5)
    ]
    sched = BudgetScheduler(
        kernel, StubWorker(), ledger, cost_per_task, max_workers=1
    )
    orch = Orchestrator(kernel, Commander(FixedDAGPlanner(tasks)), sched)
    report = orch.run("budget-limited parallel wave")

    ok_results = [r for r in report.results.values() if r.ok]
    denied_results = [
        r for r in report.results.values() if not r.ok and r.denied
    ]

    assert len(ok_results) == affordable
    assert len(denied_results) == len(tasks) - affordable
    for r in denied_results:
        assert "budget" in (r.error or "").lower()

    assert ledger.spent() <= hard_cap + 1e-9
    assert kernel.verify()

    audit_actions = [r.action for r in kernel.audit.records()]
    assert "task_budget_denied" in audit_actions


def test_charge_rejects_nan_and_inf_preserving_hard_cap():
    """NaN/Inf must not be accepted by charge() — a single NaN would poison spent()
    and permanently disable every subsequent hard-cap comparison.
    """
    ledger = BudgetLedger(BudgetConfig(hard_cap_usd=1.0))

    assert ledger.charge(float("nan"), channel="t") is False
    assert not math.isnan(ledger.spent())
    assert ledger.spent() == 0.0

    assert ledger.charge(float("inf"), channel="t") is False
    assert ledger.charge(float("-inf"), channel="t") is False
    assert not math.isnan(ledger.spent())
    assert ledger.spent() == 0.0

    # Cap still enforced after the rejected non-finite attempts.
    assert ledger.charge(2.0, channel="t") is False
    assert ledger.spent() == 0.0

    # A legitimate under-cap charge still works, and over-cap is still denied.
    assert ledger.charge(0.5, channel="t") is True
    assert ledger.spent() == 0.5
    assert ledger.charge(1.0, channel="t") is False
    assert ledger.spent() == 0.5


def test_kernel_denied_task_refunds_ledger_not_starving_legitimate_work(tmp_path: Path):
    """A task whose SCOPE lands inside a ConstraintGate denylist is denied by the kernel before any
    privileged work runs (WorkerResult.denied=True). Without the fix, BudgetScheduler.charge()s the
    ledger BEFORE the kernel gets a chance to deny, and never refunds it -- so a wave of guaranteed-
    deny tasks (an attacker/LLM-influenceable task.scope, e.g. via keel.pro.llm_planner) drains the
    ledger's hard cap and starves a later LEGITIMATE, easily-affordable task with "budget exhausted",
    despite zero privileged actions ever having been authorized.
    """
    hard_cap = 0.10
    cost_per_task = 0.02
    num_denied_tasks = 10  # 10 * cost_per_task == hard_cap: without refunds this fully drains the cap

    kernel = Kernel(
        audit_path=tmp_path / "audit.jsonl",
        policy=GateChain([ConstraintGate(denylist=["secrets/**"])]),
    )
    ledger = BudgetLedger(BudgetConfig(hard_cap_usd=hard_cap))
    sched = BudgetScheduler(kernel, StubWorker(), ledger, cost_per_task, max_workers=1)

    deny_tasks = [
        TaskSpec(f"deny{i}", "", f"exfiltrate {i}", scope=f"secrets/file{i}")
        for i in range(num_denied_tasks)
    ]
    orch = Orchestrator(kernel, Commander(FixedDAGPlanner(deny_tasks)), sched)
    deny_report = orch.run("attacker goal decomposed into denylisted-scope tasks")

    # Every single one of them must be denied -- by the KERNEL (policy), not merely "not ok".
    assert len(deny_report.results) == num_denied_tasks
    for r in deny_report.results.values():
        assert r.denied is True
        assert r.ok is False

    # The kernel never authorized a single one of these tasks, so no privileged work occurred --
    # the ledger must reflect that (net spend back near zero), not the full hard cap.
    assert ledger.spent() < cost_per_task / 2

    audit_actions = [rec.action for rec in kernel.audit.records()]
    assert audit_actions.count("task_budget_refunded") == num_denied_tasks

    # Now a legitimate task, well outside the denylist and trivially affordable, must succeed --
    # this is the assertion that actually locks the fix: without it, the attacker's guaranteed-deny
    # spam above would have exhausted the cap and this task would be denied with "budget exhausted"
    # despite zero privileged actions having ever been authorized.
    legit_task = TaskSpec("legit0", "", "do real work", scope="lane/**")
    orch2 = Orchestrator(kernel, Commander(FixedDAGPlanner([legit_task])), sched)
    legit_report = orch2.run("a legitimate follow-up goal")

    legit_result = legit_report.results["legit0"]
    assert legit_result.ok is True
    assert legit_result.denied is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
