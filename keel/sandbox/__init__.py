"""keel.sandbox — OS-level scope enforcement.

Capability tokens bound *how much* a worker may do; the sandbox bounds *where* it may
do it. A ScopedSandbox confines a task to an isolated working directory (a git worktree
when the base is a repo, else a private temp dir) and rejects path traversal out of it.
IsolatedWorker wraps any WorkerAdapter so the inner worker's file writes are physically
confined to its scope.
"""

from keel.sandbox.isolated_worker import IsolatedWorker
from keel.sandbox.landlock import (
    LandlockUnavailable,
    confine_self,
    landlock_available,
    run_landlocked,
)
from keel.sandbox.scoped_dir import PathTraversalError, ScopedSandbox

__all__ = [
    "ScopedSandbox",
    "IsolatedWorker",
    "PathTraversalError",
    # Landlock LSM syscall sandbox (OS enforcement)
    "run_landlocked",
    "confine_self",
    "landlock_available",
    "LandlockUnavailable",
]
