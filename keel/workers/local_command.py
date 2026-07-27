"""LocalCommandWorker — a deterministic, non-LLM worker that runs a shell command.

This is the worker for the *deterministic* half of an agent OS: formatters, linters,
builds, and test runners. No model, no network, no quota burned on tokens — just a
local subprocess whose exit code decides success. It is the natural counterpart to the
LLM workers: a planner can route "format this", "run the tests", or "ruff check" to a
LocalCommandWorker and the kernel still mediates every privileged action.

The trust model matches the rest of keel: the single side effect (running the command,
and optionally writing its stdout into the task workdir) is gated behind `cap.spend()`,
so a runaway plan that schedules a thousand commands still cannot run more than the
kernel granted capability for.

The command is a template: a list like ``["ruff", "check", "{workdir}"]`` (or any list
with ``{placeholder}`` tokens) whose placeholders are filled from ``task.metadata`` —
plus the convenience keys ``{workdir}``, ``{instruction}``, and ``{task_id}``. Stdlib
``subprocess`` only; this module imports with zero third-party dependencies.

OS ENFORCEMENT (``enforce_landlock=True``): for UNTRUSTED commands, the bare-subprocess confinement (only
the advisory cwd) is upgraded to the LAYER-3 Landlock LSM via ``cap.run_landlocked`` — the command can
read/write ONLY ``task.workdir`` (+ system RO dirs for the binary) and network is cut unless
``allow_network``. This is what turns the ``IsolatedWorker``'s advisory ``ScopedSandbox`` into a real OS
boundary for the subprocess case. It is FAIL-CLOSED: if Landlock is unavailable on the host, or no workdir
is given to confine to, the command is REFUSED rather than run unconfined. (In-process Python workers
cannot be OS-confined this way — the kernel/audit live in this process — so they stay advisory by design.)
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from keel.workers.base import Capability, TaskSpec, WorkerAdapter, WorkerResult


class LocalCommandWorker(WorkerAdapter):
    name = "local_command"

    def __init__(
        self,
        command: list[str],
        timeout: int = 180,
        artifact_suffix: str = ".out",
        *,
        enforce_landlock: bool = False,
        allow_network: bool = False,
    ) -> None:
        if not command:
            raise ValueError("LocalCommandWorker requires a non-empty command template")
        # the command template, e.g. ["ruff", "check", "{workdir}"]
        self.command = list(command)
        self.timeout = timeout
        self.artifact_suffix = artifact_suffix
        # enforce_landlock: run the command under the LAYER-3 Landlock LSM (real OS confinement) instead of
        # a bare subprocess — it can read/write ONLY task.workdir (+ system RO dirs for the binary), and
        # network is cut unless allow_network. This is what turns the IsolatedWorker's ADVISORY ScopedSandbox
        # into an OS-ENFORCED boundary for the subprocess (command) case. FAIL-CLOSED: if Landlock is
        # unavailable on the host, the command is REFUSED rather than run unconfined.
        self.enforce_landlock = enforce_landlock
        self.allow_network = allow_network

    def _resolve(self, task: TaskSpec) -> list[str]:
        """Fill {placeholders} in the command template from task.metadata + conveniences."""
        values = dict(task.metadata)
        values.setdefault("workdir", task.workdir or "")
        values.setdefault("instruction", task.instruction)
        values.setdefault("task_id", task.task_id)
        resolved: list[str] = []
        for part in self.command:
            try:
                resolved.append(part.format(**values))
            except (KeyError, IndexError):
                # an unknown placeholder is left literal rather than crashing the worker
                resolved.append(part)
        return resolved

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        cap.record("task_started", {"task_id": task.task_id, "worker": self.name})
        cmd = self._resolve(task)

        if self.enforce_landlock:
            outcome = self._run_landlocked(task, cap, cmd)
        else:
            outcome = self._run_subprocess(task, cap, cmd)
        if isinstance(outcome, WorkerResult):
            return outcome                       # an early failure (halt / timeout / missing / unavailable)
        returncode, output, stderr = outcome

        ok = returncode == 0
        cap.record("local_command_returned",
                   {"task_id": task.task_id, "rc": returncode, "chars": len(output)})

        artifacts: list[str] = []
        if task.workdir:
            suffix = task.metadata.get("artifact_suffix", self.artifact_suffix)
            out = Path(task.workdir) / f"{task.task_id}{suffix}"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(output, encoding="utf-8")
            artifacts.append(str(out))
            cap.record("artifact_written", {"task_id": task.task_id, "path": str(out)})

        if not ok:
            cap.record("task_failed", {"task_id": task.task_id, "rc": returncode})
            return WorkerResult(
                task_id=task.task_id, ok=False, worker=self.name, actions=1,
                output=output.strip(), artifacts=artifacts,
                error=(stderr or f"command exited with code {returncode}").strip()[:500],
            )

        cap.record("task_completed", {"task_id": task.task_id, "actions": 1})
        return WorkerResult(task_id=task.task_id, ok=True, output=output.strip(), actions=1,
                            artifacts=artifacts, worker=self.name)

    # --- execution backends: bare subprocess (advisory) vs Landlock (OS-enforced) ----------------
    def _run_subprocess(self, task: TaskSpec, cap: Capability, cmd: list[str]):
        """Bare subprocess — confinement is only the (advisory) cwd. Returns (rc, stdout, stderr) or a
        terminal WorkerResult on halt/timeout/missing."""
        # one capability unit authorizes one command run — gate BEFORE the side effect
        if not cap.spend():
            cap.record("task_halted", {"task_id": task.task_id, "reason": "quota_or_kill"})
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.name,
                                error="capability exhausted or kill active")
        cap.record("local_command_dispatch", {"task_id": task.task_id, "cmd": cmd})
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=self.timeout,
                cwd=task.workdir or None,
            )
        except subprocess.TimeoutExpired:
            cap.record("local_command_timeout", {"task_id": task.task_id, "timeout": self.timeout})
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.name, actions=1,
                                error=f"command timed out after {self.timeout}s")
        except FileNotFoundError:
            cap.record("local_command_missing", {"task_id": task.task_id, "cmd": cmd})
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.name, actions=1,
                                error=f"command not found: {cmd[0]}")
        return proc.returncode, (proc.stdout or ""), (proc.stderr or "")

    def _run_landlocked(self, task: TaskSpec, cap: Capability, cmd: list[str]):
        """OS-ENFORCED: run under Landlock confined to task.workdir (read+write), network cut unless
        allow_network. cap.run_landlocked gates kill+quota and audits. FAIL-CLOSED: if Landlock is
        unavailable the command is REFUSED, never run unconfined. Returns (rc, stdout, stderr) or a terminal
        WorkerResult."""
        if not task.workdir:
            cap.record("task_halted", {"task_id": task.task_id, "reason": "landlock_requires_workdir"})
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.name,
                                error="enforce_landlock requires a task.workdir to confine to")
        cap.record("local_command_dispatch",
                   {"task_id": task.task_id, "cmd": cmd, "landlock": True, "network": self.allow_network})
        res = cap.run_landlocked(cmd, read_paths=[task.workdir], write_paths=[task.workdir],
                                 network=self.allow_network, timeout=float(self.timeout))
        if res is None:                          # denied INSIDE run_landlocked (kill active / quota/scope)
            cap.record("task_halted", {"task_id": task.task_id, "reason": "quota_or_kill"})
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.name,
                                error="capability exhausted or kill active")
        if not res.available:                    # Landlock not on this host -> refuse, do NOT run unconfined
            cap.record("local_command_landlock_unavailable", {"task_id": task.task_id})
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.name, actions=1,
                                error="OS sandbox (Landlock) unavailable; refusing to run unconfined")
        if getattr(res, "timed_out", False):
            cap.record("local_command_timeout", {"task_id": task.task_id, "timeout": self.timeout})
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.name, actions=1,
                                error=f"command timed out after {self.timeout}s")
        return res.returncode, (res.stdout or ""), (res.stderr or "")
