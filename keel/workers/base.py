"""Worker runtime: the provider-pluggable execution layer.

A worker is whatever actually performs a task (a Claude subagent, a Cursor Composer
task, a raw-API call, a local script). All workers share one interface so the OS is
vendor-independent: the scheduler does not know or care which backend ran a task.

The trust boundary is the `Capability`: a worker can perform a privileged action ONLY
by calling `cap.spend()`, which routes through the kernel's token + kill state. When
`spend()` returns False (quota exhausted, token expired, or kill switch active) the
worker MUST stop. This is how "no token -> no action" is enforced at the worker edge.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from keel.kernel.types import ExecutionToken

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel

ACTOR_WORKER = "W"


@dataclass
class TaskSpec:
    """A unit of work handed to a worker."""

    task_id: str
    episode_id: str
    instruction: str
    scope: str                       # capability scope (e.g. a path glob the task may touch)
    deps: list[str] = field(default_factory=list)
    workdir: str | None = None
    max_quota: int = 10              # privileged actions this task may perform
    metadata: dict = field(default_factory=dict)


@dataclass
class WorkerResult:
    task_id: str
    ok: bool
    output: str = ""
    actions: int = 0                 # privileged actions actually performed
    artifacts: list[str] = field(default_factory=list)
    error: str | None = None
    worker: str = ""
    denied: bool = False             # True if the kernel refused to authorize the task


class Capability:
    """A granted capability binding a worker to (token, scope, kernel).

    Workers never see the raw token secret or the kernel internals — only this handle.
    """

    def __init__(self, kernel: "Kernel", token: ExecutionToken, scope: str) -> None:
        self._kernel = kernel
        self._token = token
        self.scope = scope
        self.episode_id = token.episode_id

    def spend(self, amount: int = 1, action: str = "", args_digest: str = "") -> bool:
        """Attempt to perform `amount` privileged actions. False => must stop.

        If the granting token was action-bound, pass the matching `action`/`args_digest`
        (see keel.kernel.args_digest) or the spend is refused.

        The spend ALWAYS binds the token's own episode_id AND agent_id (principal) on the way to
        kernel.consume, so the production worker path is anti-replay by default: a leaked token_id cannot
        be spent in a different episode or by a different principal (audit C1 — episode-binding used to be
        opt-in and this main path omitted it, leaving cross-episode + cross-principal replay open)."""
        if amount <= 0:                       # a non-positive spend must never refund/amplify quota
            return False
        return self._kernel.consume(self._token, self.scope, amount, action, args_digest,
                                    episode_id=self._token.episode_id, agent_id=self._token.agent_id)

    def record(self, action: str, payload: dict | None = None):
        return self._kernel.record(self.episode_id, ACTOR_WORKER, action, payload)

    @property
    def remaining(self) -> int:
        return self._kernel.remaining_quota(self._token.token_id)

    @property
    def killed(self) -> bool:
        return self._kernel.kill_active()

    def run_confined(self, argv: list[str], workdir: str, *, network: bool = False, timeout: float = 30.0):
        """Execute `argv` under the LAYER-3 OS sandbox (keel.sandbox.namespace) rooted at `workdir` — but
        ONLY if not killed and quota allows, and audit it. Returns the SandboxResult, or None if denied.

        This is where the capability MODEL meets OS ENFORCEMENT: the kernel DECIDES (kill switch + quota +
        the scope the token granted) and the unprivileged namespace jail ENFORCES (no secrets exist in the
        jail, IP networking is cut) — so even a worker that LIES about what it touches cannot read a host
        secret or exfiltrate. Fail-closed: a denied or unavailable sandbox does not run the command."""
        from keel.sandbox.namespace import run_confined as _run_confined

        if self.killed:
            self.record("confined_run_denied", {"reason": "kill_active"})
            return None
        if not self.spend(1, action="run_confined"):
            self.record("confined_run_denied", {"reason": "quota_or_scope"})
            return None
        res = _run_confined(argv, workdir=workdir, network=network, timeout=timeout)
        self.record("confined_run", {"argv": argv[:8], "rc": res.returncode,
                                     "available": res.available, "network": network})
        return res

    def run_landlocked(self, argv: list[str], *, read_paths: list[str], write_paths: list[str],
                       network: bool = False, timeout: float = 30.0):
        """Execute `argv` under the LAYER-3 Landlock LSM sandbox (keel.sandbox.landlock) confined to a
        path ALLOWLIST — but ONLY if not killed and quota allows, and audit it. Returns the
        SandboxResult, or None if denied.

        Like `run_confined`, this is where the capability MODEL meets OS ENFORCEMENT, but via Landlock
        rather than namespaces: the kernel DECIDES (kill + quota + granted scope) and the Landlock
        ruleset ENFORCES (only `read_paths`/`write_paths` are reachable; everything else — /etc/shadow,
        /home, other repos — is denied with EACCES; network=False cuts TCP and the abstract-unix exfil
        channel). No root, no namespaces. Fail-closed: a denied or unavailable sandbox does not run."""
        from keel.sandbox.landlock import run_landlocked as _run_landlocked

        if self.killed:
            self.record("landlocked_run_denied", {"reason": "kill_active"})
            return None
        if not self.spend(1, action="run_landlocked"):
            self.record("landlocked_run_denied", {"reason": "quota_or_scope"})
            return None
        res = _run_landlocked(argv, read_paths=read_paths, write_paths=write_paths,
                              network=network, timeout=timeout)
        self.record("landlocked_run", {"argv": argv[:8], "rc": res.returncode,
                                       "available": res.available, "network": network})
        return res


class WorkerAdapter(ABC):
    """Implement this to plug a new agent backend into the OS."""

    name: str = "worker"

    @abstractmethod
    def run(self, task: TaskSpec, cap: Capability) -> WorkerResult:
        """Execute `task`, gating every privileged action through `cap.spend()`."""
        ...
