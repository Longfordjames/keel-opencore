"""ScopedSandbox — best-effort confinement of a task's filesystem footprint.

The capability token enforces *how many* privileged actions a worker may take; the
sandbox provides a confined workdir for *where* a worker is expected to write.

HONEST LIMIT (review F3): this confinement is **advisory, Python-land only — NOT an OS
sandbox**. It gives the worker a private directory and rejects the path-traversal patterns
it can see, but a worker that writes to an absolute path, follows a symlink, or simply
ignores the workdir is NOT physically prevented from escaping — `IsolatedWorker` only
catches the paths a cooperative worker voluntarily reports. Real OS-level isolation
(seccomp / gVisor / microVM / a bind-mounted namespace) lives in keel-pro; treat this
class as scope *hygiene*, not a security boundary against a hostile in-process worker.

Strategy:
  - If the base directory is a git repository, create an isolated `git worktree` so
    the confined area is a real, throwaway checkout that shares history but not the
    working tree. This is the strongest confinement on a developer machine.
  - Otherwise fall back to a private `tempfile` directory under the base.

Either way the sandbox is a context manager that yields the confined `Path` and
cleans up on exit, and exposes `assert_inside()` to reject `../` traversal.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from types import TracebackType


_EMPTY_HOOKS_DIR: str | None = None


def _empty_hooks_dir() -> str:
    """Return a process-wide empty directory for `git -c core.hooksPath=...`.

    `git worktree add` runs the target repo's post-checkout hook as an ordinary
    subprocess of the host orchestrator, before any sandbox isolation exists.
    Pointing hooksPath at a directory that never contains a same-named hook file
    is git's own supported mechanism for suppressing that execution.
    """
    global _EMPTY_HOOKS_DIR
    if _EMPTY_HOOKS_DIR is None:
        _EMPTY_HOOKS_DIR = tempfile.mkdtemp(prefix="keel-empty-hooks-")
    return _EMPTY_HOOKS_DIR


def _is_git_repo(base: Path) -> bool:
    """True iff `base` is inside a git work tree (and git is available)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(base), "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and out.stdout.strip() == "true"


def _safe_scope_token(scope: str) -> str:
    """Reduce an arbitrary scope name to a filesystem-safe directory component."""
    keep = [c if (c.isalnum() or c in "-_.") else "-" for c in scope]
    token = "".join(keep).strip("-.") or "scope"
    return token[:64]


class PathTraversalError(ValueError):
    """Raised when a path would resolve outside the sandbox boundary."""


class ScopedSandbox:
    """An isolated working directory bound to a (base, scope) pair.

    Use as a context manager:

        with ScopedSandbox(base, scope="src/**") as sbx:
            (sbx.path / "out.txt").write_text("...")   # confined
            sbx.assert_inside(sbx.path / "out.txt")    # ok
            sbx.assert_inside(sbx.path / "../escape")  # raises

    On exit the confined directory (and any git worktree registration) is removed.
    """

    def __init__(self, base: str | Path, scope: str, *, use_git_worktree: bool = True) -> None:
        self.base = Path(base).resolve()
        self.scope = scope
        self._scope_token = _safe_scope_token(scope)
        self._use_git = use_git_worktree
        self._path: Path | None = None
        self._is_worktree = False
        self._git_root: Path | None = None

    # --- lifecycle -----------------------------------------------------------
    @property
    def path(self) -> Path:
        if self._path is None:
            raise RuntimeError("sandbox is not open; use it as a context manager or call open()")
        return self._path

    @property
    def is_worktree(self) -> bool:
        return self._is_worktree

    def open(self) -> Path:
        """Create the confined directory and return it. Idempotent within a context."""
        if self._path is not None:
            return self._path
        self.base.mkdir(parents=True, exist_ok=True)
        if self._use_git and _is_git_repo(self.base):
            created = self._open_git_worktree()
            if created is not None:
                self._path = created
                self._is_worktree = True
                return self._path
        # Fallback: a private temp dir under the base.
        d = tempfile.mkdtemp(prefix=f"keel-sbx-{self._scope_token}-", dir=str(self.base))
        self._path = Path(d).resolve()
        return self._path

    def _open_git_worktree(self) -> Path | None:
        try:
            root = subprocess.run(
                ["git", "-C", str(self.base), "rev-parse", "--show-toplevel"],
                capture_output=True, text=True, timeout=10,
            )
            if root.returncode != 0:
                return None
            self._git_root = Path(root.stdout.strip()).resolve()
            # Place the worktree in a temp dir OUTSIDE the repo to avoid nesting it
            # inside its own checkout.
            wt_parent = tempfile.mkdtemp(prefix=f"keel-wt-{self._scope_token}-")
            wt = Path(wt_parent) / "tree"
            res = subprocess.run(
                ["git", "-c", f"core.hooksPath={_empty_hooks_dir()}",
                 "-C", str(self._git_root), "worktree", "add",
                 "--detach", str(wt)],
                capture_output=True, text=True, timeout=30,
            )
            if res.returncode != 0:
                shutil.rmtree(wt_parent, ignore_errors=True)
                return None
            return wt.resolve()
        except (OSError, subprocess.SubprocessError):
            return None

    def close(self) -> None:
        """Tear down the confined directory and any git-worktree registration."""
        if self._path is None:
            return
        path = self._path
        if self._is_worktree and self._git_root is not None:
            # Deregister the worktree, then drop its temp parent.
            try:
                subprocess.run(
                    ["git", "-C", str(self._git_root), "worktree", "remove",
                     "--force", str(path)],
                    capture_output=True, text=True, timeout=30,
                )
            except (OSError, subprocess.SubprocessError):
                pass
            shutil.rmtree(path.parent, ignore_errors=True)
        else:
            shutil.rmtree(path, ignore_errors=True)
        self._path = None
        self._is_worktree = False

    def __enter__(self) -> "ScopedSandbox":
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        self.close()
        return False

    # --- confinement check ---------------------------------------------------
    def contains(self, candidate: str | Path) -> bool:
        """True iff `candidate` resolves to a path inside the sandbox boundary.

        Resolves symlinks and `..` segments first, so traversal cannot fool the check.
        """
        root = self.path.resolve()
        try:
            resolved = Path(candidate)
            if not resolved.is_absolute():
                resolved = root / resolved
            resolved = resolved.resolve()
        except (OSError, RuntimeError):
            return False
        return resolved == root or root in resolved.parents

    def assert_inside(self, candidate: str | Path) -> Path:
        """Return the resolved path if it is inside the sandbox; else raise.

        This is the gate every confined file operation should pass through. It rejects
        path traversal (`../`), absolute escapes, and symlink escapes.
        """
        if not self.contains(candidate):
            raise PathTraversalError(
                f"path {candidate!r} escapes sandbox {self.path!r} (scope={self.scope!r})"
            )
        resolved = Path(candidate)
        if not resolved.is_absolute():
            resolved = self.path.resolve() / resolved
        return resolved.resolve()
