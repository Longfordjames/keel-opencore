"""Regression pins for honesty fixes in examples/real_multiagent_run.py.

Pins: (1) test-task import name matches impl artifact module;
(2) artifact_path formula + real-worker write-path lockstep;
(3) run_generated_tests derives impl/test paths from build_tasks (no hardcoded workdirs);
(4) pass/fail counts come from pytest junit XML (stdout forgery ignored);
(5) missing artifacts -> status "missing" / exit 1; pytest unavailable / launch failure -> "unavailable" / exit 2;
(6) all-skipped / mixed pass-fail / hung / missing-or-unparseable junit never report ok;
(7) child env scrubs PYTEST_* (no outer xdist/ADDOPTS leak);
(8) exit_code_for contract: ok=0, failed/missing=1, unavailable=2; unknown status raises KeyError;
(9) non-zero pytest exit is never ok even when junit XML looks clean;
(10) XML-reported failures/errors are never ok even when pytest exits 0;
(11) TemporaryDirectory cleanup OSError never rewrites a computed verdict, and a junit
     read OSError AFTER pytest ran is "failed" (exit 1), never "unavailable" (exit 2);
(12) malformed junit attrs / multi-suite XML / relative sandbox paths handled honestly.

METHOD, and its limit: each pin above was written to go red when the production
behaviour it names is removed, and that was checked by a THROWAWAY mutation battery run
by hand at the time of writing (2026-07-25, iter-#341: 24 of 24 valid mutations killed;
the single survivor was verified to be an EQUIVALENT mutant, behaviour-identical on all
three OSError scenarios). That battery is NOT part of this suite and is NOT re-run by
CI, so the count is a dated record of one measurement, not a live guarantee — a later
edit could silently make a pin vacuous without anything here noticing.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import re
import subprocess
from pathlib import Path

from keel.workers.base import TaskSpec

try:
    from examples import real_multiagent_run as ex
except ImportError:
    _PATH = Path(__file__).resolve().parents[1] / "examples" / "real_multiagent_run.py"
    _spec = importlib.util.spec_from_file_location("real_multiagent_run", _PATH)
    assert _spec is not None and _spec.loader is not None
    ex = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(ex)

_SLUGIFY_IMPL = """\
import re

def slugify(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")
"""

_BROKEN_IMPL = """\
def slugify(s: str) -> str:
    return "WRONG"
"""

_PASSING_TESTS = """\
from impl import slugify

def test_hello_world():
    assert slugify("Hello, World!") == "hello-world"

def test_underscores():
    assert slugify("  A__B  ") == "a-b"
"""

_FAILING_TESTS = """\
from impl import slugify

def test_deliberately_wrong():
    assert slugify("Hello, World!") == "not-the-right-value"
"""

_SKIPPED_TESTS = """\
import pytest

@pytest.mark.skip
def test_skipped():
    assert False
"""

_MIXED_TESTS = """\
from impl import slugify

def test_pass():
    assert slugify("Hello, World!") == "hello-world"

def test_fail_one():
    assert False

def test_fail_two():
    assert False
"""

_FORGE_TESTS = """\
from impl import slugify

def test_hello_world():
    print("999 passed")
    print("7 failed")
    assert slugify("Hello, World!") == "hello-world"
"""

_HUNG_TESTS = """\
import time

def test_hangs():
    time.sleep(30)
"""

# A test module that cannot even be COLLECTED (import of a module that does not
# exist) -> pytest errors with no "passed"/"failed" line and a non-zero exit.
# This is the exact case a naive helper misreports as "skipped" + success.
_BROKEN_IMPORT_TESTS = """\
from does_not_exist_anywhere import slugify

def test_never_runs():
    assert slugify("x") == "x"
"""


def test_import_name_matches_impl_artifact():
    tasks = ex.build_tasks(Path("/tmp/keel-x"))
    impl_task = next(t for t in tasks if t.task_id == "impl")
    test_task = next(t for t in tasks if t.task_id == "test")
    suffix = impl_task.metadata.get("artifact_suffix", ".py")
    artifact_module = f"{impl_task.task_id}{suffix}"
    if artifact_module.endswith(".py"):
        artifact_module = artifact_module[: -len(".py")]
    m = re.search(r"from\s+(\w+)\s+import\s+slugify", test_task.instruction)
    assert m is not None, "test instruction must mention `from <mod> import slugify`"
    assert m.group(1) == artifact_module


def test_run_generated_tests_reports_real_pass_count(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert passed == 2
    assert failed == 0
    assert status == "ok"


def test_run_generated_tests_reports_failure_honestly(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_FAILING_TESTS, encoding="utf-8")
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "failed"
    assert failed >= 1


def test_run_generated_tests_broken_test_is_failed_not_skipped(tmp_path: Path):
    # Historical regression pin (triangle-caught, Gemini+Grok convergent): a
    # generated test that pytest RAN but could not collect (import error) must be
    # reported as "failed". Historically this was masked as a success-exit; the
    # status vocabulary is now "failed" vs "missing"/"unavailable".
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_BROKEN_IMPORT_TESTS, encoding="utf-8")
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "failed"
    assert passed == 0


def test_missing_artifacts_status_is_missing(tmp_path: Path):
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "missing"
    assert (passed, failed) == (0, 0)


def test_artifact_path_formula(tmp_path: Path):
    # Pins the FORMULA only (workdir / f"{task_id}{suffix}"); the real cross-check
    # against ClaudeSubagentWorker is test_artifact_path_matches_the_real_worker_write_path.
    task = TaskSpec(
        task_id="x",
        episode_id="",
        instruction="i",
        scope="s/**",
        workdir=str(tmp_path / "wd"),
        metadata={"artifact_suffix": ".py"},
    )
    assert ex.artifact_path(task) == tmp_path / "wd" / "x.py"
    task_default = TaskSpec(
        task_id="x",
        episode_id="",
        instruction="i",
        scope="s/**",
        workdir=str(tmp_path / "wd"),
    )
    assert ex.artifact_path(task_default) == tmp_path / "wd" / "x.md"


def test_artifact_path_matches_the_real_worker_write_path(tmp_path: Path, monkeypatch):
    from keel.kernel import Kernel
    from keel.kernel.types import ExecutionContext
    from keel.workers.base import Capability, TaskSpec as _TaskSpec
    from keel.workers.claude_subagent import ClaudeSubagentWorker
    from keel.workers import claude_subagent as claude_mod

    # ex.artifact_path mirrors the worker's CONSTRUCTOR default; keep them in lockstep.
    assert ClaudeSubagentWorker(claude_bin="claude").artifact_suffix == ".md"

    kernel = Kernel()
    ctx = ExecutionContext(
        episode_id="ep-test",
        agent_id="impl",
        scope="src/**",
        risk_snapshot=kernel.risk_state,
    )
    token = kernel.authorize(ctx, quota=10)
    assert token is not None
    cap = Capability(kernel, token, "src/**")

    def _fake_run(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="print(1)", stderr="")

    monkeypatch.setattr(claude_mod.subprocess, "run", _fake_run)

    (tmp_path / "src").mkdir()
    worker = ClaudeSubagentWorker(claude_bin="claude")
    task = _TaskSpec(
        "impl",
        "ep-test",
        "i",
        scope="src/**",
        workdir=str(tmp_path / "src"),
        metadata={"artifact_suffix": ".py"},
    )
    result = worker.run(task, cap)
    assert result.ok
    assert result.artifacts == [str(ex.artifact_path(task))]
    assert Path(result.artifacts[0]).is_file()


def test_run_generated_tests_follows_build_tasks_workdir(tmp_path: Path, monkeypatch):
    _orig_build_tasks = ex.build_tasks

    def _moved_build_tasks(sandbox: Path):
        return [
            dataclasses.replace(t, workdir=str(sandbox / "source"))
            if t.task_id == "impl"
            else dataclasses.replace(t, workdir=str(sandbox / "suite"))
            if t.task_id == "test"
            else t
            for t in _orig_build_tasks(sandbox)
        ]

    monkeypatch.setattr(ex, "build_tasks", _moved_build_tasks)

    (tmp_path / "src").mkdir()
    (tmp_path / "source").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "suite").mkdir()
    (tmp_path / "source" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "src" / "impl.py").write_text(_BROKEN_IMPL, encoding="utf-8")
    (tmp_path / "suite" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_FAILING_TESTS, encoding="utf-8")
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "ok"
    assert passed == 2

    (tmp_path / "source" / "impl.py").unlink()
    passed2, failed2, status2 = ex.run_generated_tests(tmp_path)
    assert status2 == "missing"
    assert (passed2, failed2) == (0, 0)


def test_all_skipped_generated_module_is_not_ok(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_SKIPPED_TESTS, encoding="utf-8")
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "failed"
    assert passed == 0


def test_mixed_pass_and_fail_reports_exact_counts(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_MIXED_TESTS, encoding="utf-8")
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert passed == 1
    assert failed == 2
    assert status == "failed"


def test_generated_test_cannot_forge_the_pass_count_via_stdout(tmp_path: Path):
    # HONEST SCOPE: this pins only the stdout channel; it does NOT prove the counts are unforgeable in general (a generated conftest.py in the same directory could still influence pytest's own reporting — out of scope here because the worker writes exactly one artifact per task).
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_FORGE_TESTS, encoding="utf-8")
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert passed == 1
    assert failed == 0
    assert status == "ok"


def test_hung_generated_test_is_failed_not_ok(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_HUNG_TESTS, encoding="utf-8")
    passed, failed, status = ex.run_generated_tests(tmp_path, timeout=3.0)
    assert status == "failed"


def test_child_env_has_no_outer_pytest_vars(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "--maxfail=1 -n 8")
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "x")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "ok"
    assert passed == 2

    captured: dict = {}

    def _recorder(*args, **kwargs):
        captured["env"] = kwargs.get("env") or {}
        raise subprocess.TimeoutExpired(cmd=args[0] if args else "pytest", timeout=1)

    monkeypatch.setattr(ex.subprocess, "run", _recorder)
    _, _, status2 = ex.run_generated_tests(tmp_path)
    assert status2 == "failed"
    assert captured.get("env") is not None
    assert not any(k.startswith("PYTEST_") for k in captured["env"])


def test_exit_code_contract():
    # "missing" and "unavailable" must NEVER map to 0 - that was the shipped bug
    # (main() returned 0 without verifying anything).
    assert ex.exit_code_for("ok") == 0
    assert ex.exit_code_for("failed") == 1
    assert ex.exit_code_for("missing") == 1
    assert ex.exit_code_for("unavailable") == 2
    # Unknown status raises KeyError. That is SAFE: an uncaught exception still exits
    # non-zero, so it can never become a false success.
    raised = False
    try:
        ex.exit_code_for("not-a-real-status")
    except KeyError:
        raised = True
    assert raised


def test_missing_junit_xml_is_failed_not_ok(tmp_path: Path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")

    def _stub(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0] if args else [], returncode=0, stdout="", stderr=""
        )

    monkeypatch.setattr(ex.subprocess, "run", _stub)
    _, _, status = ex.run_generated_tests(tmp_path)
    assert status == "failed"


def test_unparseable_junit_xml_is_failed_not_ok(tmp_path: Path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")

    def _stub(*args, **kwargs):
        cmd = args[0] if args else []
        junit = next(
            a.split("=", 1)[1] for a in cmd if isinstance(a, str) and a.startswith("--junitxml=")
        )
        Path(junit).write_text("<<<not xml at all", encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ex.subprocess, "run", _stub)
    _, _, status = ex.run_generated_tests(tmp_path)
    assert status == "failed"


def test_nonzero_pytest_exit_is_not_ok_even_when_xml_looks_clean(tmp_path: Path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")

    def _stub(*args, **kwargs):
        cmd = args[0] if args else []
        junit = next(
            a.split("=", 1)[1] for a in cmd if isinstance(a, str) and a.startswith("--junitxml=")
        )
        Path(junit).write_text(
            '<?xml version="1.0" encoding="utf-8"?>\n'
            "<testsuites>\n"
            '<testsuite tests="2" errors="0" failures="0" skipped="0"/>\n'
            "</testsuites>\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args=cmd, returncode=2, stdout="", stderr="")

    monkeypatch.setattr(ex.subprocess, "run", _stub)
    passed, failed, status = ex.run_generated_tests(tmp_path)
    # A non-zero pytest exit means the session did not complete cleanly
    # (interrupted run / teardown or plugin failure), so clean-looking counters
    # must not be upgraded to success.
    assert status == "failed"


def test_xml_reported_failures_are_not_ok_even_when_pytest_exits_zero(tmp_path: Path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")

    def _stub(*args, **kwargs):
        cmd = args[0] if args else []
        junit = next(
            a.split("=", 1)[1] for a in cmd if isinstance(a, str) and a.startswith("--junitxml=")
        )
        Path(junit).write_text(
            '<?xml version="1.0" encoding="utf-8"?>\n'
            "<testsuites>\n"
            '<testsuite tests="3" errors="0" failures="1" skipped="0"/>\n'
            "</testsuites>\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ex.subprocess, "run", _stub)
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "failed"
    assert failed == 1


def test_cleanup_oserror_does_not_rewrite_verdict(tmp_path: Path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")

    _OrigTD = ex.tempfile.TemporaryDirectory

    class _BoomTempDir(_OrigTD):
        def __exit__(self, *args, **kwargs):
            try:
                return super().__exit__(*args, **kwargs)
            finally:
                raise OSError("simulated TemporaryDirectory cleanup failure")

    monkeypatch.setattr(ex.tempfile, "TemporaryDirectory", _BoomTempDir)
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "ok"
    assert passed == 2
    assert failed == 0


def test_postrun_read_oserror_is_failed_not_unavailable(tmp_path: Path, monkeypatch):
    # Found by a mutation probe, not by review: if _junit_counts stopped catching OSError,
    # a read error AFTER pytest already ran would escape to the outer handler and be
    # reported as "unavailable" (exit 2 = "we never tried"). pytest DID run, so the honest
    # answer is "failed" (exit 1). Sibling of test_cleanup_oserror_does_not_rewrite_verdict:
    # that one pins the cleanup path, this one pins the evidence-read path.
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")

    def _boom(*args, **kwargs):
        raise OSError("simulated junit read failure after pytest ran")

    monkeypatch.setattr(ex.ET, "parse", _boom)
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "failed"
    assert status != "unavailable"
    assert (passed, failed) == (0, 0)


def test_malformed_junit_attrs_are_failed_not_crash(tmp_path: Path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")

    def _stub(*args, **kwargs):
        cmd = args[0] if args else []
        junit = next(
            a.split("=", 1)[1] for a in cmd if isinstance(a, str) and a.startswith("--junitxml=")
        )
        Path(junit).write_text(
            '<?xml version="1.0" encoding="utf-8"?>\n'
            "<testsuites>\n"
            '<testsuite tests="nope" errors="0" failures="0" skipped="0"/>\n'
            "</testsuites>\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ex.subprocess, "run", _stub)
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "failed"
    assert (passed, failed) == (0, 0)


def test_all_testsuites_are_summed(tmp_path: Path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")

    def _stub(*args, **kwargs):
        cmd = args[0] if args else []
        junit = next(
            a.split("=", 1)[1] for a in cmd if isinstance(a, str) and a.startswith("--junitxml=")
        )
        Path(junit).write_text(
            '<?xml version="1.0" encoding="utf-8"?>\n'
            "<testsuites>\n"
            '<testsuite tests="0" errors="0" failures="0" skipped="0"/>\n'
            '<testsuite tests="5" errors="0" failures="3" skipped="0"/>\n'
            "</testsuites>\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="")

    monkeypatch.setattr(ex.subprocess, "run", _stub)
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert failed == 3
    assert passed == 2
    assert status == "failed"


def test_relative_sandbox_path_still_verifies(tmp_path: Path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")
    monkeypatch.chdir(tmp_path.parent)
    passed, failed, status = ex.run_generated_tests(Path(tmp_path.name))
    assert status == "ok"
    assert passed == 2
    assert failed == 0


def test_pytest_unavailable_status(tmp_path: Path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")

    _real_find_spec = importlib.util.find_spec

    def _find_spec(name, package=None):
        if name == "pytest":
            return None
        return _real_find_spec(name, package)

    monkeypatch.setattr(ex.importlib.util, "find_spec", _find_spec)
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "unavailable"
    assert (passed, failed) == (0, 0)


def test_launch_failure_is_unavailable(tmp_path: Path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "impl.py").write_text(_SLUGIFY_IMPL, encoding="utf-8")
    (tmp_path / "tests" / "test.py").write_text(_PASSING_TESTS, encoding="utf-8")

    def _boom(*args, **kwargs):
        raise FileNotFoundError("simulated launch failure")

    monkeypatch.setattr(ex.subprocess, "run", _boom)
    passed, failed, status = ex.run_generated_tests(tmp_path)
    assert status == "unavailable"
    assert (passed, failed) == (0, 0)
