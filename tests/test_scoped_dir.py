"""Behavioral tests for ScopedSandbox git-worktree hook isolation."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

import pytest

from keel.sandbox.scoped_dir import ScopedSandbox


def test_open_git_worktree_does_not_run_post_checkout_hook() -> None:
    """ScopedSandbox.open() must not execute the base repo's post-checkout hook."""
    if shutil.which("git") is None:
        pytest.skip("git is required for this test")

    workroot = tempfile.mkdtemp(prefix="keel-test-scoped-hooks-")
    try:
        repo_dir = Path(workroot) / "repo"
        repo_dir.mkdir()
        marker_path = Path(workroot) / "hook_fired_marker.txt"

        git_env = dict(os.environ)
        git_env.update(
            {
                "GIT_AUTHOR_NAME": "test",
                "GIT_AUTHOR_EMAIL": "test@example.invalid",
                "GIT_COMMITTER_NAME": "test",
                "GIT_COMMITTER_EMAIL": "test@example.invalid",
                "GIT_CONFIG_NOSYSTEM": "1",
                "HOME": workroot,
            }
        )

        def run_git(args: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", *args],
                cwd=str(repo_dir),
                env=git_env,
                capture_output=True,
                text=True,
                timeout=30,
            )

        assert run_git(["init", "-q", "."]).returncode == 0
        (repo_dir / "README.txt").write_text("ok\n", encoding="utf-8")
        assert run_git(["add", "README.txt"]).returncode == 0
        assert run_git(["commit", "-q", "-m", "init"]).returncode == 0

        hooks_dir = repo_dir / ".git" / "hooks"
        hooks_dir.mkdir(parents=True, exist_ok=True)
        hook_path = hooks_dir / "post-checkout"
        hook_path.write_text(f"#!/bin/sh\necho fired > {marker_path}\n", encoding="utf-8")
        hook_path.chmod(hook_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        assert not marker_path.exists()

        sandbox = ScopedSandbox(base=repo_dir, scope="test/scope")
        try:
            opened = sandbox.open()
            assert opened is not None
            assert opened.exists() and opened.is_dir()
            assert sandbox.is_worktree is True
            assert not marker_path.exists(), (
                "post-checkout hook must not run during ScopedSandbox.open()"
            )
        finally:
            sandbox.close()
    finally:
        shutil.rmtree(workroot, ignore_errors=True)
