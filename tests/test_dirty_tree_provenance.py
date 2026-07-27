"""Fail-safe regression tests for keel/tools/check_dirty_tree_provenance.sh.

check_dirty_tree_provenance.sh is a READ-ONLY classifier the autoloop consults before
touching a dirty working tree at the start of an iter. Its whole reason for existing is
a single SAFETY invariant, hardened at iter-#309 after a live-reproduced catastrophic
bug: the v1 (#308) script authorised DESTRUCTIVE recovery (`git checkout --`/`git
clean`) on mere ABSENCE of a detected live writer. A content collision in its own
`ps ... | grep -v grep` detector silently dropped a genuinely live concurrent
claude/cursor-agent session from the live-agent count, and the script would then have
happily nuked that session's uncommitted work. #309 rewrote the classifier so the
DESTRUCTIVE verdict (exit 20, "KILLED_ITER") requires POSITIVE opt-in
(ALLOW_DIRTY_TREE_RECOVERY=1) *and* independent stale-mtime evidence *and* zero
detected live agents — the default on any absence-of-proof is DEFER (exit 10 or 30),
never DESTROY.

This file exists to PIN that invariant against the specific destroy-on-absence-of-proof
regression CLASSES enumerated in the tests below (opt-in gate removed; the newest>0
staleness/mtime-evidence guard removed) — each behaviorally verified non-vacuous (it goes
RED, returning exit 20, when its guard is stripped). It does NOT claim to catch every
conceivable edit; it catches the #309 classes. It shells out to the real script
(subprocess, not import) against throwaway git repos created under tempfile.mkdtemp() —
the script itself is the artifact under test, never the real repo this test file lives in.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "keel" / "tools" / "check_dirty_tree_provenance.sh"

assert SCRIPT.is_file(), f"script under test not found at {SCRIPT}"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


def _new_repo() -> Path:
    """A throwaway git repo (tempfile.mkdtemp) with one commit so HEAD exists."""
    d = Path(tempfile.mkdtemp(prefix="keel_dtp_test_"))
    _git(d, "init", "-q")
    _git(d, "config", "user.email", "dtp-test@example.com")
    _git(d, "config", "user.name", "Dirty Tree Provenance Test")
    (d / "README.md").write_text("hello\n")
    _git(d, "add", "README.md")
    _git(d, "commit", "-q", "-m", "init")
    return d


@pytest.fixture
def repo():
    """Fresh temp git repo per test; always cleaned up, never the real repo tree."""
    d = _new_repo()
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def plain_dir():
    """A temp directory that is deliberately NOT a git repo."""
    d = Path(tempfile.mkdtemp(prefix="keel_dtp_test_notgit_"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _run(repo_path: Path, allow_recovery: bool = False) -> tuple[int, str]:
    """Invoke the real script against repo_path; returns (returncode, stdout)."""
    env = dict(os.environ)
    env.pop("ALLOW_DIRTY_TREE_RECOVERY", None)
    env.pop("AUTOLOOP_CALLER_PID", None)
    if allow_recovery:
        env["ALLOW_DIRTY_TREE_RECOVERY"] = "1"
    proc = subprocess.run(
        ["bash", str(SCRIPT), str(repo_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode, proc.stdout


def test_clean_tree_exit_0(repo):
    rc, out = _run(repo)
    assert rc == 0
    assert "CLEAN" in out


def test_missing_repo_exit_3(tmp_path):
    missing = tmp_path / "does_not_exist_xyz"
    rc, _out = _run(missing)
    assert rc == 3


def test_not_a_git_repo_exit_3(plain_dir):
    rc, _out = _run(plain_dir)
    assert rc == 3


def test_dirty_no_optin_is_never_destructive(repo):
    """SAFETY (fresh-tree case): a fresh dirty tree with no opt-in env -> never exit 20.

    NOTE this fresh-file case is blocked by the staleness gate INDEPENDENTLY of the opt-in
    gate (newest_age ~0 < KILLED_STALE_MIN), so it does NOT on its own pin the opt-in
    requirement -- test_stale_dirty_no_optin_is_never_destructive is the behavioral pin for
    that. Kept as the weaker fresh-write scenario. Holds unconditionally regardless of
    whether this environment has a concurrent claude/cursor-agent detected (that pushes it
    to 10 instead of 30, but never to 20).
    """
    (repo / "untracked.txt").write_text("junk\n")
    rc, out = _run(repo, allow_recovery=False)
    assert rc != 20, f"exit 20 (KILLED_ITER/DESTRUCTIVE) reached with NO opt-in env! stdout:\n{out}"
    assert rc in (10, 30), f"unexpected exit code {rc}, stdout:\n{out}"


def test_optin_but_fresh_write_is_never_destructive(repo):
    """SAFETY: opt-in is set, but the dirty file is FRESH (0min old, well under
    KILLED_STALE_MIN=30) -> the staleness gate must still refuse exit 20.
    """
    (repo / "untracked.txt").write_text("junk\n")
    rc, out = _run(repo, allow_recovery=True)
    assert rc != 20, f"exit 20 reached with a FRESH dirty file despite opt-in! stdout:\n{out}"
    assert rc in (10, 30), f"unexpected exit code {rc}, stdout:\n{out}"


def test_optin_stale_no_live_yields_killed_iter(repo):
    """The POSITIVE path: opt-in set, the only dirty file is back-dated ~45min (>=
    KILLED_STALE_MIN=30), and no live agent is detected -> exit 20 KILLED_ITER.

    Skips cleanly (rather than asserting) if a concurrent claude/cursor-agent process
    is detected in THIS environment, since the no-live branch is then genuinely
    unreachable and asserting rc==20 would be testing the wrong thing.
    """
    f = repo / "untracked.txt"
    f.write_text("junk\n")
    stale_epoch = time.time() - 45 * 60
    os.utime(f, (stale_epoch, stale_epoch))

    rc, out = _run(repo, allow_recovery=True)

    # Skip ONLY on a POSITIVE live-agent detection (the true alternate branch). Do NOT key the
    # skip off absence of "none found" -- a crash/early-exit would ALSO lack that line, and
    # skipping then would silently MASK a real breakage (Explore/Sonnet verify leg, #311). Any
    # unexpected state (neither line present) falls through to the assertion and fails loudly.
    if "DETECTED" in out:
        pytest.skip("a live claude/cursor-agent is detected here; the no-live KILLED branch is unreachable")

    assert rc == 20, f"expected KILLED_ITER (20) with opt-in+stale+no-live, got {rc}, stdout:\n{out}"
    assert "KILLED_ITER" in out


def test_stale_dirty_no_optin_is_never_destructive(repo):
    """LOAD-BEARING SAFETY (the direct opt-in-gate pin): a STALE dirty file (back-dated
    >= KILLED_STALE_MIN=30min) with NO opt-in env must STILL refuse exit 20.

    This is the behavioral twin of test_optin_stale_no_live_yields_killed_iter: identical
    stale precondition, opt-in OFF. It is the one scenario that exercises the opt-in gate
    ITSELF -- test_dirty_no_optin_is_never_destructive uses a FRESH file, which the
    independent staleness gate already blocks (returns 30 even against a script regressed
    to destroy-on-absence-of-proof), so a fresh-file test can never catch removal of the
    ALLOW_DIRTY_TREE_RECOVERY requirement from the KILLED branch. Only this stale+no-opt
    case flips to 20 under that exact #309 regression, so it is the behavioral guard for it.
    (Confirmed non-vacuous via a throwaway probe: stripping the opt-in condition makes this
    scenario return 20 when no live agent is present.) Skips when a live agent is detected: the
    live-elif shadows the KILLED branch (exit 10/30) BEFORE the opt-in gate is evaluated, so
    the pin would pass vacuously there -- only the no-live case actually discriminates a
    regressed script from a correct one.
    """
    f = repo / "untracked.txt"
    f.write_text("junk\n")
    stale_epoch = time.time() - 45 * 60
    os.utime(f, (stale_epoch, stale_epoch))
    rc, out = _run(repo, allow_recovery=False)
    # Skip ONLY on positive live-agent detection (see the note in the positive test): a live
    # agent shadows the KILLED branch (exit 10/30 via the live-elif) making the opt-in pin
    # vacuous. A crash lacks "DETECTED" -> falls through and fails loudly rather than masking.
    if "DETECTED" in out:
        pytest.skip("a live agent shadows the KILLED branch; the opt-in pin is vacuous here")
    assert rc != 20, f"exit 20 reached on a STALE dirty file with NO opt-in env! stdout:\n{out}"
    assert rc in (10, 30), f"unexpected exit code {rc}, stdout:\n{out}"


def test_optin_staged_only_tree_is_never_destructive(repo):
    """SAFETY (the #2 fix): a STAGED-only change (no stattable untracked/modified
    working-tree file) must report `newest == 0` and refuse exit 20 EVEN with opt-in
    set, since there is zero mtime evidence to prove staleness.

    `git ls-files -mo` lists files that differ from the INDEX (working-tree vs
    index) or are untracked; once a change is `git add`-ed, working tree == index,
    so it drops out of that scan entirely -> the script's newest-write probe sees
    nothing stattable.
    """
    (repo / "README.md").write_text("staged modification, no untracked WIP\n")
    _git(repo, "add", "README.md")

    rc, out = _run(repo, allow_recovery=True)

    if "newest write : NONE stattable" not in out:
        pytest.skip("could not force the newest==0 (staged-only) branch in this environment")
    # A detected live agent would short-circuit to exit 30 via the live-elif BEFORE the
    # KILLED branch is even evaluated, so rc!=20 would hold even if the `newest>0` guard were
    # stripped -> the assertion would be vacuous. Only when no live agent is present does this
    # test actually exercise (and pin) the newest==0 guard. (Gemini verify leg, #311.) Skip on
    # positive detection only (crash -> falls through, fails loud; Explore/Sonnet leg, #311).
    if "DETECTED" in out:
        pytest.skip("a live agent shadows the newest==0 branch (exit 30 via live-elif); guard untestable here")

    assert rc != 20, f"exit 20 reached on a staged-only tree (newest==0) despite opt-in! stdout:\n{out}"


def test_portable_default_repo_resolves_to_own_repo():
    """The portable-default branch (no $1 given) must resolve REPO to the script's OWN repo
    root via `git rev-parse --show-toplevel`. Every other test passes an explicit temp repo
    as $1, so this default path is otherwise never exercised (Gemini verify leg, #311).

    Read-only: the script only inspects (git status/log, ps, stat) — safe to point at the
    real repo. We assert ONLY that the default resolved to REPO_ROOT (the `repo :` line), not
    any verdict (the real tree's verdict is environment-dependent and not what this pins).

    EXACT equality on the parsed `repo` line value, not substring containment of the whole
    stdout (tightened iter-#340 after an executed mutation experiment): with the old
    `expected in proc.stdout`, a script that resolved REPO to `<true_root>/keel` -- a strict
    subdirectory, i.e. a realistic off-by-a-subpath bug -- still PASSED, because `<true_root>`
    is a substring of `<true_root>/keel`. A wholly-unrelated wrong root WAS caught, so the old
    assertion was partially, not wholly, vacuous.
    """
    env = dict(os.environ)
    env.pop("ALLOW_DIRTY_TREE_RECOVERY", None)
    proc = subprocess.run(
        ["bash", str(SCRIPT)],  # NO repo arg -> exercise the default
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    # Compare against git's OWN toplevel computed the SAME way the script does (git -C the
    # script's dir), NOT Python's Path.resolve(): the script prints `git rev-parse
    # --show-toplevel` output, while resolve() canonicalizes symlinks, so on a symlinked
    # checkout the two representations could differ and spuriously fail (Explore/Sonnet leg, #311).
    expected = subprocess.run(
        ["git", "-C", str(SCRIPT.parent), "rev-parse", "--show-toplevel"],
        capture_output=True, text=True,
    ).stdout.strip()
    assert expected, "could not compute the script's own git toplevel"
    resolved = None
    for line in proc.stdout.splitlines():
        key, sep, val = line.partition(":")
        if sep and key.strip() == "repo":
            resolved = val.strip()
            break
    assert resolved == expected, (
        f"portable default did not resolve REPO to the script's own repo root {expected!r} "
        f"(parsed `repo` line: {resolved!r}); stdout:\n{proc.stdout}"
    )


def test_exit_code_contract_documented():
    """Cheap doc-vs-code guard: the header's documented exit-code contract must stay
    in sync with the classify block, and the destructive KILLED_ITER branch must stay
    coupled to the ALLOW_DIRTY_TREE_RECOVERY opt-in gate by name (not just behavior).
    """
    text = SCRIPT.read_text()
    assert "0  CLEAN" in text
    assert "10 LIVE_CONCURRENT" in text
    assert "20 KILLED_ITER" in text
    assert "30 AMBIGUOUS" in text

    lines = text.splitlines()
    killed_idx = next(
        i for i, line in enumerate(lines) if "VERDICT" in line and "KILLED_ITER" in line
    )
    window = "\n".join(lines[max(0, killed_idx - 3) : killed_idx + 6])
    assert "ALLOW_DIRTY_TREE_RECOVERY" in window, (
        "the KILLED_ITER verdict branch no longer references ALLOW_DIRTY_TREE_RECOVERY "
        "by name near its emission -- the safety-gate coupling may have been refactored away"
    )
    assert "exit 20" in window
