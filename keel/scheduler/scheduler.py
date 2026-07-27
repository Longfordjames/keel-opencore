"""Scheduler — runs a task DAG, routing EVERY dispatch through the kernel.

This is the component that unifies the two control planes. For each task it:
  1. asks the kernel to authorize (policy gate + token mint, scoped to task.scope);
  2. if denied, records a denied result and skips the task (no work without a token);
  3. otherwise wraps the token in a Capability and hands it to the worker;
  4. the worker performs actions only via cap.spend() (quota/kill enforced per action).

Independent tasks in a dependency wave run concurrently in a thread pool. The kernel's
token authority and audit chain are thread-safe, so concurrency is sound. EXCEPT when two
or more tasks in the same wave have overlapping `.scope` (see DAG.scope_conflicts) -- those
waves fall back to running every eligible task sequentially instead, so no two
scope-overlapping workers ever write the same paths concurrently (run_dag() records a
`wave_scope_conflict` audit event when this fallback triggers).
"""

from __future__ import annotations

import dataclasses
import fnmatch
from concurrent.futures import ThreadPoolExecutor, as_completed

from keel.kernel.kernel import Kernel, authorize_reporting_reason
from keel.kernel.policy import _normalize_resource
from keel.kernel.types import ExecutionContext
from keel.scheduler.dag import DAG
from keel.workers.base import Capability, TaskSpec, WorkerAdapter, WorkerResult

ACTOR_SCHEDULER = "S"


def _scope_within(requested: str, granted: str) -> bool:
    """True iff `requested` is within the worker's `granted` capability scope (no escalation).

    The requested scope is path-normalized first so `..` traversal cannot escape the grant: without it
    a nested authorize('src/../../etc/shadow') starts with 'src/' and reads as in-scope while resolving
    to '/etc/shadow' (TCB red-team #9)."""
    if granted in ("", "**", "*"):
        return True
    requested = _normalize_resource(requested)
    if requested == granted or fnmatch.fnmatch(requested, granted):
        return True
    base = granted.rstrip("/*")
    return bool(base) and (requested == base or requested.startswith(base + "/"))


class _ScopedKernel:
    """The kernel reference a worker reaches through its Capability. A nested ``authorize()`` may NOT
    escalate beyond the worker's own granted scope — closing the seam where a worker calls
    ``cap._kernel.authorize()`` with a broader scope to bypass the scheduler's control gate
    (red-team Attack 1).

    Honest scope of this defense: it is in-process DEFENSE-IN-DEPTH + least-privilege, NOT a sandbox.
    A determined in-process worker can still reach the kernel by other means (Python has no true
    private state); complete isolation requires keel.sandbox (a process/OS boundary). The kernel's
    standing guarantee is tamper-EVIDENCE — every authorize attempt, allowed or denied, is audited.
    Access to any Kernel attribute not explicitly exposed below raises AttributeError — this is
    deliberate fail-closed design, not an omission. The full allowlist is exactly five methods:
    authorize, consume, record, remaining_quota, kill_active — nothing else is proxied.
    """

    def __init__(self, kernel: Kernel, granted_scope: str, granted_token_id: str | None = None) -> None:
        self.__kernel = kernel
        self.__scope = granted_scope
        self.__token_id = granted_token_id

    def authorize(self, ctx: ExecutionContext, **kw):
        if not _scope_within(ctx.scope, self.__scope):
            self.__kernel.record(ctx.episode_id, ACTOR_SCHEDULER, "nested_authorize_denied",
                                 {"requested": ctx.scope, "granted": self.__scope})
            return None
        return self.__kernel.authorize(ctx, **kw)

    def consume(self, token, scope, amount: int = 1, action: str = "", args_digest: str = "",
                episode_id: str | None = None, agent_id: str | None = None):
        # a worker may spend only its OWN granted token — not a foreign token_id it happens to hold
        # (F2: cross-episode/agent token reuse; in-process defense-in-depth, tamper-evident).
        tid = token.token_id if hasattr(token, "token_id") else token
        if self.__token_id is not None and tid != self.__token_id:
            # SAME defect shape as the kernel spend path, and worse here: this record exists to catch
            # a worker spending a FOREIGN token, so the party who would forge its attribution is
            # precisely the party the check is meant to name. Resolve through the kernel's one
            # chokepoint (`hasattr` was also weaker than the `isinstance` used there). Fail SAFE to
            # the old read if this kernel is a double that lacks the helper — a lost attribution must
            # never become an exception on a refusal path. The try/except spans BOTH branches, and
            # that is a correction, not padding: a first draft guarded only the helper call, and the
            # commit-gate verify leg pointed out that the `else` branch's own `token.episode_id`
            # property access can raise on a hostile object — which would have made the "never an
            # exception" sentence above false in exactly the adversarial case this record exists for.
            # A round-2 leg then argued the WIDER `except` could erase an attribution that had already
            # been resolved correctly. Checked rather than accepted: after either branch assigns `ep`,
            # the only remaining statement inside the `try` is a `type(...)` test, which cannot raise —
            # so no exception can fire after a successful resolution, and the widening costs nothing
            # beyond what it buys. If a future edit adds a statement after that assignment, this
            # reasoning stops holding and the `try` should shrink back around the two reads.
            try:
                _attr = getattr(self.__kernel, "_attribution_episode", None)
                if callable(_attr):
                    ep = _attr(token, tid)
                else:
                    ep = token.episode_id if hasattr(token, "episode_id") else ""
                if type(ep) is not str:
                    ep = ""
            except Exception:
                ep = ""
            self.__kernel.record(ep, ACTOR_SCHEDULER, "foreign_token_consume_denied", {"token_id": tid})
            return False
        # Pass episode_id / agent_id straight through so the kernel binds episode + principal on the main
        # dispatch path (audit C1). Capability.spend always supplies them from the token it holds.
        return self.__kernel.consume(token, scope, amount, action, args_digest,
                                     episode_id=episode_id, agent_id=agent_id)

    def record(self, episode_id: str, actor: str, action: str, payload: dict | None = None):
        # unchanged passthrough -- the one thing Capability.record() legitimately needs.
        return self.__kernel.record(episode_id, actor, action, payload)

    def remaining_quota(self, token_id: str) -> int:
        # Mirrors the F2 check in consume(): a worker may only query the remaining quota of its OWN
        # granted token through this proxy, not probe another episode's budget. A foreign/absent
        # token_id reports 0 -- this means "not spendable through this proxy", not "verified empty";
        # do not read it as an oracle for another episode's real remaining quota.
        if self.__token_id is not None and token_id != self.__token_id:
            return 0
        return self.__kernel.remaining_quota(token_id)

    def kill_active(self) -> bool:
        return self.__kernel.kill_active()


class Scheduler:
    def __init__(self, kernel: Kernel, worker: WorkerAdapter, max_workers: int = 3) -> None:
        self.kernel = kernel
        self.worker = worker
        self.max_workers = max(1, max_workers)

    def _run_one(self, task: TaskSpec, episode_id: str) -> WorkerResult:
        self.kernel.record(episode_id, ACTOR_SCHEDULER, "task_dispatched",
                           {"task_id": task.task_id, "scope": task.scope, "worker": self.worker.name})
        ctx = ExecutionContext(
            episode_id=episode_id,
            agent_id=task.task_id,
            scope=task.scope,
            risk_snapshot=self.kernel.risk_state,
        )
        token, denial_reason = authorize_reporting_reason(self.kernel, ctx, quota=task.max_quota)
        if token is None:
            self.kernel.record(episode_id, ACTOR_SCHEDULER, "task_denied",
                               {"task_id": task.task_id, "reason": denial_reason})
            return WorkerResult(task_id=task.task_id, ok=False, denied=True,
                                error=(f"kernel refused authorization ({denial_reason})"
                                       if denial_reason else "kernel refused authorization"),
                                worker=self.worker.name)
        cap = Capability(_ScopedKernel(self.kernel, task.scope, token.token_id), token, task.scope)
        try:
            result = self.worker.run(task, cap)
        except Exception as exc:  # a worker crash must not crash the scheduler
            self.kernel.record(episode_id, ACTOR_SCHEDULER, "task_error",
                               {"task_id": task.task_id, "error": str(exc)})
            return WorkerResult(task_id=task.task_id, ok=False, error=repr(exc), worker=self.worker.name)
        if not isinstance(result, WorkerResult):
            # a worker that violates the WorkerResult return contract must FAIL CLOSED, not crash the
            # wave. Reading result.ok / result.actions below would raise AttributeError OUTSIDE this
            # try, propagating through run_dag (single-task path directly, parallel path via
            # fut.result()) and aborting the whole wave's result collection. A pluggable custom worker
            # returning None/dict/str is a foreseeable third-party bug; a malformed return for ONE task
            # must not lose the other co-scheduled tasks in the same wave their results.
            self.kernel.record(episode_id, ACTOR_SCHEDULER, "malformed_worker_result",
                               {"task_id": task.task_id, "result_type": type(result).__name__})
            return WorkerResult(task_id=task.task_id, ok=False, worker=self.worker.name,
                                error=f"worker returned {type(result).__name__}, expected WorkerResult")
        if result.task_id != task.task_id:
            # A pluggable third-party WorkerAdapter can return a WorkerResult carrying a
            # task_id it made up (bug, copy-paste, or malicious). run_dag() keys `results`
            # by this task_id, so trusting it lets one task's result silently overwrite or
            # masquerade as another's. task.task_id is the dispatch-time identifier the
            # kernel already authorized against -- always trust it over the worker's echo.
            self.kernel.record(episode_id, ACTOR_SCHEDULER, "forged_task_id",
                               {"task_id": task.task_id, "worker_returned_task_id": result.task_id})
            result = dataclasses.replace(result, task_id=task.task_id)
        self.kernel.record(episode_id, ACTOR_SCHEDULER, "task_result",
                           {"task_id": task.task_id, "ok": result.ok, "actions": result.actions})
        return result

    def run_dag(self, dag: DAG, episode_id: str) -> dict[str, WorkerResult]:
        results: dict[str, WorkerResult] = {}
        for wave in dag.waves():
            # tasks whose deps all succeeded are eligible; a failed dep blocks dependents
            eligible = [t for t in wave if all(results.get(d, _FAIL).ok for d in t.deps)]
            blocked = [t for t in wave if t not in eligible]
            for t in blocked:
                results[t.task_id] = WorkerResult(task_id=t.task_id, ok=False,
                                                  error="upstream dependency failed", worker=self.worker.name)
                self.kernel.record(episode_id, ACTOR_SCHEDULER, "task_blocked", {"task_id": t.task_id})
            if not eligible:
                continue
            if len(eligible) == 1:
                r = self._run_one(eligible[0], episode_id)
                results[r.task_id] = r
            else:
                conflicts = DAG.scope_conflicts(eligible)
                if conflicts:
                    self.kernel.record(episode_id, ACTOR_SCHEDULER, "wave_scope_conflict",
                                       {"conflicts": [list(pair) for pair in conflicts]})
                    for t in eligible:
                        r = self._run_one(t, episode_id)
                        results[r.task_id] = r
                else:
                    with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                        futs = {pool.submit(self._run_one, t, episode_id): t for t in eligible}
                        for fut in as_completed(futs):
                            r = fut.result()
                            results[r.task_id] = r
        return results


_FAIL = WorkerResult(task_id="", ok=False)
