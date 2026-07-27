"""Subprocess tests for keel/tools/verify_moat_frozen.py (pre-commit depends on it)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "keel" / "tools" / "verify_moat_frozen.py"

assert SCRIPT.is_file(), f"script under test not found at {SCRIPT}"


def _run(*extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *extra],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )


def test_missing_path_fails_loud_and_does_not_report_frozen():
    proc = _run("--paths", "keel/keel/does_not_exist/")
    assert proc.returncode == 2, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "MOAT_FROZEN=YES" not in proc.stdout
    assert "MOAT_FROZEN=" not in proc.stdout
    assert "keel/keel/does_not_exist/" in proc.stderr


def test_mixed_real_and_missing_paths_fails_loud():
    proc = _run(
        "--paths",
        "keel/keel/control/",
        "keel/keel/does_not_exist_either/",
    )
    assert proc.returncode == 2, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "MOAT_FROZEN=" not in proc.stdout
    assert "keel/keel/does_not_exist_either/" in proc.stderr


def test_real_moat_paths_report_a_verdict():
    proc = _run()
    assert proc.returncode in (0, 1), f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert ("MOAT_FROZEN=YES" in proc.stdout) or ("MOAT_FROZEN=NO" in proc.stdout)
    assert "registry_hash=" in proc.stdout


def test_registry_hash_is_not_claimed_to_cover_moat_bytes():
    """Doc-vs-output guard: stderr NOTE must keep distinguishing registry_hash from moat bytes."""
    proc = _run()
    assert "NOT moat source bytes" in proc.stderr
    assert "claim-boundary" in proc.stderr
