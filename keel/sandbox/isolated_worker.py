"""IsolatedWorker — wraps any WorkerAdapter to physically confine its file writes.

Composition over inheritance: the inner worker keeps its own logic, but its
`task.workdir` is rewritten to point at a fresh ScopedSandbox before it runs, so every
file it touches lands inside an isolated directory bound to the task's scope. After the
task returns, the sandbox is torn down (unless `keep` is requested).

If the inner worker spawns subprocesses it can be given the optional
`ProcessRegistryEnforcer` so those PIDs are tracked by the kill switch — the same hook
the scheduler uses — making `IsolatedWorker` safe to run real subprocess workers under
graded kill.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from keel.workers.base import Capability, TaskSpec, WorkerAdapter, WorkerResult

from keel.sandbox.scoped_dir import ScopedSandbox


class IsolatedWorker(WorkerAdapter):
    """Decorator worker that runs `inner` inside an OS-confined ScopedSandbox."""

    def __init__(
        self,
        inner: WorkerAdapter,
        base_dir: str | Path,
        *,
        proc_registry=None,
        use_git_worktree: bool = True,
        keep: bool = False,
    ) -> None:
        self.inner = inner
        self.base_dir = Path(base_dir)
        self.proc_registry = proc_registry
        self._use_git_worktree = use_git_worktree
        self._keep = keep
        self.name = f"isolated:{inner.name}"
        # Set by run() so callers/tests can inspect the last sandbox used.
        self.last_sandbox: ScopedSandbox | None = None

    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        sandbox = ScopedSandbox(
            self.base_dir, task.scope, use_git_worktree=self._use_git_worktree
        )
        sandbox.open()
        self.last_sandbox = sandbox
        # Expose the registry to the inner worker (e.g. so it can track subprocesses)
        # via the task metadata channel, without changing the WorkerAdapter interface.
        if self.proc_registry is not None:
            cap.record(
                "sandbox_proc_registry_attached",
                {"task_id": task.task_id, "worker": self.name},
            )
        meta = dict(task.metadata)
        if self.proc_registry is not None:
            meta["proc_registry"] = self.proc_registry
        meta["sandbox_path"] = str(sandbox.path)
        confined_task = replace(task, workdir=str(sandbox.path), metadata=meta)
        cap.record(
            "sandbox_opened",
            {"task_id": task.task_id, "path": str(sandbox.path),
             "scope": task.scope, "worktree": sandbox.is_worktree},
        )
        try:
            result = self.inner.run(confined_task, cap)
            result = self._verify_artifacts(sandbox, result)
            return result
        finally:
            cap.record(
                "sandbox_closed",
                {"task_id": task.task_id, "path": str(sandbox.path)},
            )
            if not self._keep:
                sandbox.close()

    def _verify_artifacts(self, sandbox: ScopedSandbox, result: WorkerResult) -> WorkerResult:
        """Defence in depth: assert every reported artifact is inside the sandbox.

        If a worker (buggy or adversarial) reports an artifact outside its scope, that
        is a confinement breach — fail the result rather than trust it.
        """
        for art in result.artifacts:
            if not sandbox.contains(art):
                return WorkerResult(
                    task_id=result.task_id,
                    ok=False,
                    output=result.output,
                    actions=result.actions,
                    artifacts=result.artifacts,
                    error=f"artifact {art!r} escaped sandbox {sandbox.path!r}",
                    worker=self.name,
                )
        # Re-stamp the worker name so callers see the isolation wrapper.
        result.worker = self.name
        return result
