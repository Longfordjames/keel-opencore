"""Deterministic stub worker — no API, no network. The CI/dry-run worker.

It "performs" a task by writing a small artifact into the task workdir, spending one
unit of capability per write. Because it is deterministic it lets the whole
orchestration loop (kernel + scheduler + merge + audit) be tested end-to-end without
spending any model quota. Swapping it for ClaudeSubagentWorker is a one-line change.
"""

from __future__ import annotations

from pathlib import Path

from keel.workers.base import Capability, TaskSpec, WorkerAdapter, WorkerResult


class StubWorker(WorkerAdapter):
    name = "stub"

    def __init__(self, actions_per_task: int = 1, write_artifact: bool = True) -> None:
        self.actions_per_task = actions_per_task
        self.write_artifact = write_artifact

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        performed = 0
        artifacts: list[str] = []
        cap.record("task_started", {"task_id": task.task_id})
        for i in range(self.actions_per_task):
            if not cap.spend():
                cap.record("task_halted", {"task_id": task.task_id, "reason": "quota_or_kill"})
                return WorkerResult(
                    task_id=task.task_id, ok=False, actions=performed,
                    error="capability exhausted or kill active", worker=self.name,
                )
            performed += 1
            if self.write_artifact and task.workdir:
                out = Path(task.workdir) / f"{task.task_id}.out"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(f"stub did: {task.instruction}\naction {i + 1}/{self.actions_per_task}\n",
                               encoding="utf-8")
                artifacts.append(str(out))
        cap.record("task_completed", {"task_id": task.task_id, "actions": performed})
        return WorkerResult(
            task_id=task.task_id, ok=True, output=f"stub completed: {task.instruction}",
            actions=performed, artifacts=artifacts, worker=self.name,
        )
