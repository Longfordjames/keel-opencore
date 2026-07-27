"""ClaudeSubagentWorker — a real worker backed by the `claude -p` headless CLI.

This is the worker that proves the OS runs for real on a Claude Max / Claude Code
subscription. The trust model is deliberate and tight:

  - The subagent is invoked in *text-generation* mode (no tools/file access). It returns
    content; it does not act on the world.
  - The side effect (writing the generated content into the task workdir) is performed
    by THIS worker, and only after `cap.spend()` authorizes it through the kernel.

So a misbehaving or compromised model still cannot touch anything the kernel didn't
grant a capability for. Swapping providers (Cursor Composer, raw API, self-hosted Qwen)
means writing a sibling adapter with the same `run()` signature — the OS is unchanged.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from keel.workers.base import Capability, TaskSpec, WorkerAdapter, WorkerResult

_SYSTEM = (
    "You are a worker subagent inside the Keel agent-orchestration OS. "
    "Do exactly the task. Output only the requested artifact content, no preamble, "
    "no markdown fences unless the artifact is markdown."
)


class ClaudeSubagentWorker(WorkerAdapter):
    name = "claude"

    def __init__(
        self,
        claude_bin: str | None = None,
        model: str = "claude-haiku-4-5",
        effort: str | None = "low",
        timeout: int = 180,
        artifact_suffix: str = ".md",
    ) -> None:
        self.claude_bin = claude_bin or os.environ.get("CLAUDE_BIN") or shutil.which("claude") or "claude"
        self.model = model
        self.effort = effort
        self.timeout = timeout
        self.artifact_suffix = artifact_suffix

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        cap.record("task_started", {"task_id": task.task_id, "worker": self.name})
        # one capability unit authorizes one model dispatch
        if not cap.spend():
            cap.record("task_halted", {"task_id": task.task_id, "reason": "quota_or_kill"})
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.name,
                                error="capability exhausted or kill active")

        cmd = [self.claude_bin, "-p", task.instruction,
               "--model", self.model, "--output-format", "text",
               "--append-system-prompt", _SYSTEM]
        if self.effort:
            cmd += ["--effort", self.effort]

        cap.record("claude_dispatch", {"task_id": task.task_id, "model": self.model})
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            cap.record("claude_timeout", {"task_id": task.task_id, "timeout": self.timeout})
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.name,
                                error=f"claude timed out after {self.timeout}s", actions=1)
        except FileNotFoundError:
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.name,
                                error=f"claude binary not found: {self.claude_bin}")

        output = (proc.stdout or "").strip()
        cap.record("claude_returned",
                   {"task_id": task.task_id, "rc": proc.returncode, "chars": len(output)})
        if proc.returncode != 0:
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.name, actions=1,
                                output=output, error=(proc.stderr or "nonzero exit")[:500])

        artifacts: list[str] = []
        if task.workdir and output:
            suffix = task.metadata.get("artifact_suffix", self.artifact_suffix)
            out = Path(task.workdir) / f"{task.task_id}{suffix}"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(output + "\n", encoding="utf-8")
            artifacts.append(str(out))
            cap.record("artifact_written", {"task_id": task.task_id, "path": str(out)})

        cap.record("task_completed", {"task_id": task.task_id, "actions": 1})
        return WorkerResult(task_id=task.task_id, ok=True, output=output, actions=1,
                            artifacts=artifacts, worker=self.name)
