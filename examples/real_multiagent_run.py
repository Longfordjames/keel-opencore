"""First REAL end-to-end run: real Claude subagents under the Keel kernel.

A 3-task DAG (design -> impl -> test). Each task is performed by a real `claude -p`
subagent in text-generation mode; the worker applies the generated artifact only under
a kernel-issued capability token; every step is hash-chain audited.

After orchestration, the script runs the generated pytest module and prints pass/fail
counts taken from pytest's junit XML (so an LLM-authored test cannot forge them via
stdout). Exit codes: 0 = generated tests ran and passed; 1 = a real failure
(orchestration failed, no artifact to verify, or the generated tests did not pass);
2 = verification could not be attempted (pytest unavailable).

IMPORTANT — the post-orchestration verification step runs OUTSIDE the kernel. 
`run_generated_tests` takes no Kernel/Capability, records nothing to the audit chain,
and runs arbitrary LLM-authored code in a plain subprocess with the invoking user's
full ambient privileges, bounded only by a wall-clock timeout and a PYTHONPATH. This
is a deliberate scope limit of the example, not a kernel guarantee. A reader must not
assume the new step inherits capability-token gating or hash-chain auditing.

Passing generated tests prove only that the generated SUITE ran and passed; they do
NOT prove the generated IMPLEMENTATION is correct (a module full of `assert True`
would also yield exit 0).

Run:
    CLAUDE_BIN=/path/to/claude PYTHONPATH=. .venv/bin/python examples/real_multiagent_run.py
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from keel.kernel import Kernel
from keel.runtime.orchestrator import Orchestrator
from keel.scheduler.commander import Commander, FixedDAGPlanner
from keel.scheduler.scheduler import Scheduler
from keel.workers.base import TaskSpec
from keel.workers.claude_subagent import ClaudeSubagentWorker


def artifact_path(task: TaskSpec) -> Path:
    """Where the worker writes this task's artifact.

    Mirrors ClaudeSubagentWorker.run()'s rule
    (`Path(task.workdir) / f"{task_id}{artifact_suffix}"`). The ".md" default
    mirrors the worker's CONSTRUCTOR default (`artifact_suffix`), not a literal
    inside run(); constructing ClaudeSubagentWorker with a different
    artifact_suffix would diverge. Kept in lockstep by
    test_artifact_path_matches_the_real_worker_write_path.
    """
    suffix = task.metadata.get("artifact_suffix", ".md")
    return Path(task.workdir) / f"{task.task_id}{suffix}"


def build_tasks(sandbox: Path) -> list[TaskSpec]:
    return [
        TaskSpec(
            task_id="design",
            episode_id="",
            instruction=(
                "Write a concise 3-bullet design spec for a Python function "
                "`slugify(s: str) -> str` that lowercases text, trims whitespace, and "
                "replaces every run of non-alphanumeric characters with a single hyphen "
                "(no leading/trailing hyphen). Output only the 3 bullets."
            ),
            scope="design/**",
            workdir=str(sandbox / "design"),
            max_quota=2,
            metadata={"artifact_suffix": ".md"},
        ),
        TaskSpec(
            task_id="impl",
            episode_id="",
            instruction=(
                "Write the Python source for:\n"
                "def slugify(s: str) -> str\n"
                "It lowercases, strips, and replaces runs of non-alphanumeric chars with a "
                "single '-', removing leading/trailing '-'. Use the re module. "
                "Output ONLY valid Python code, no fences, no prose."
            ),
            scope="src/**",
            deps=["design"],
            workdir=str(sandbox / "src"),
            max_quota=2,
            metadata={"artifact_suffix": ".py"},
        ),
        TaskSpec(
            task_id="test",
            episode_id="",
            instruction=(
                "Write a pytest test module for a function `slugify(s)` that turns "
                "'Hello, World!' into 'hello-world' and '  A__B  ' into 'a-b'. "
                "Assume the implementation is importable as `from impl import slugify`. "
                "Output ONLY Python code, no fences."
            ),
            scope="tests/**",
            deps=["impl"],
            workdir=str(sandbox / "tests"),
            max_quota=2,
            metadata={"artifact_suffix": ".py"},
        ),
    ]


def _junit_counts(xml_path: Path) -> tuple[int, int] | None:
    """(passed, failed) from a pytest junit XML, or None if the evidence is unreadable.

    None means FAIL-CLOSED: file absent, malformed XML, no <testsuite> element, or
    non-integer counters. The caller must never turn None into success.
    """
    try:
        if not xml_path.is_file():
            return None
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            return None
        if root.tag == "testsuites":
            suites = list(root.iter("testsuite"))
        elif root.tag == "testsuite":
            suites = [root]
        else:
            suites = []
        if not suites:
            return None
        try:
            tests = 0
            errors = 0
            failures = 0
            skipped = 0
            for suite in suites:
                tests += int(suite.attrib.get("tests", 0))
                errors += int(suite.attrib.get("errors", 0))
                failures += int(suite.attrib.get("failures", 0))
                skipped += int(suite.attrib.get("skipped", 0))
        except (ValueError, TypeError):
            return None
        passed = tests - failures - errors - skipped
        if passed < 0:
            passed = 0
        failed = failures + errors
        return (passed, failed)
    except OSError:
        # Post-run stat/read error: fail-closed, never "unavailable".
        return None


def run_generated_tests(sandbox: Path, timeout: float = 120.0) -> tuple[int, int, str]:
    """Run generated pytest; return (passed, failed, status).

    status is one of:
      "ok"          - pytest ran, exited 0, at least one test passed, and zero failures/errors;
      "failed"      - pytest ran but did not cleanly pass (test failures, collection/import/
                      syntax errors, hang/timeout, unreadable junit, or no tests collected);
      "missing"     - impl/test artifact absent, so verification could not run;
      "unavailable" - pytest is not importable / could not be launched here.

    Counts come from pytest's junit XML so the generated (LLM-authored) test cannot forge
    them via stdout. Caveat: this pins ONLY the stdout channel; a generated conftest.py
    in the same directory could still influence pytest's own reporting.
    """
    sandbox = Path(sandbox).resolve()
    tasks = {t.task_id: t for t in build_tasks(sandbox)}
    impl_file = artifact_path(tasks["impl"])
    test_file = artifact_path(tasks["test"])
    if not impl_file.is_file() or not test_file.is_file():
        return (0, 0, "missing")

    if importlib.util.find_spec("pytest") is None:
        return (0, 0, "unavailable")

    # Scrub PYTEST_* so an outer pytest run (xdist, ADDOPTS, CURRENT_TEST) cannot
    # leak into the inner verification process (D5).
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(impl_file.parent) + (os.pathsep + prev if prev else "")

    result: tuple[int, int, str] | None = None
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            xml_path = Path(tmpdir) / "junit.xml"
            # This is the only OSError site that maps to "unavailable" AFTER pytest may
            # have started. (The other two "unavailable" sources are upstream and never
            # follow a run: pytest not importable, and a TemporaryDirectory that could
            # not be entered.) Once pytest HAS run, a cleanup or evidence-read OSError
            # must never rewrite the computed verdict into "we never tried".
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pytest",
                        str(test_file),
                        "-q",
                        "-p",
                        "no:cacheprovider",
                        f"--junitxml={xml_path}",
                    ],
                    cwd=str(sandbox),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                result = (0, 0, "failed")
            except (FileNotFoundError, PermissionError, OSError):
                result = (0, 0, "unavailable")
            else:
                # None = fail-closed unreadable junit evidence.
                counts = _junit_counts(xml_path)
                if counts is None:
                    result = (0, 0, "failed")
                else:
                    passed, failed = counts
                    status = (
                        "ok"
                        if (proc.returncode == 0 and passed > 0 and failed == 0)
                        else "failed"
                    )
                    result = (passed, failed, status)
    except OSError:
        # TemporaryDirectory enter/cleanup OSError: never rewrite a computed verdict.
        if result is not None:
            return result
        return (0, 0, "unavailable")
    if result is None:
        return (0, 0, "failed")
    return result


# Exit-code contract (documented in the module docstring):
#   0 = generated tests ran and passed;  1 = a real failure (orchestration failed, no artifact to verify,
#   or the generated tests did not pass);  2 = verification could not be attempted (pytest unavailable).
def exit_code_for(status: str) -> int:
    return {"ok": 0, "failed": 1, "missing": 1, "unavailable": 2}[status]


def main() -> int:
    sandbox = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path("/tmp/keel-real-run")
    sandbox.mkdir(parents=True, exist_ok=True)
    audit_path = sandbox / "audit.jsonl"

    kernel = Kernel(audit_path=audit_path)
    worker = ClaudeSubagentWorker(model="claude-haiku-4-5", effort="low", timeout=180)
    scheduler = Scheduler(kernel, worker, max_workers=1)  # sequential: deps chain anyway
    orch = Orchestrator(kernel, Commander(FixedDAGPlanner(build_tasks(sandbox))), scheduler)

    print(f"[keel] real multi-agent run, sandbox={sandbox}")
    report = orch.run("Build slugify with design, impl, and tests")
    print(report.summary())
    for tid, r in report.results.items():
        flag = "ok" if r.ok else ("denied" if r.denied else "fail")
        print(f"  - {tid}: {flag} actions={r.actions} artifacts={r.artifacts} {r.error or ''}")
    print(f"[keel] audit chain -> {audit_path}")
    if not report.ok:
        return 1

    passed, failed, status = run_generated_tests(sandbox)
    if status == "missing":
        print(
            "[keel] NO generated artifact to verify (impl/test file absent) -> FAILURE, "
            "orchestration reported ok but produced nothing verifiable"
        )
        return exit_code_for(status)
    if status == "unavailable":
        print(
            "[keel] verification COULD NOT BE ATTEMPTED (pytest unavailable here); "
            "this run is UNVERIFIED, not a success"
        )
        return exit_code_for(status)
    print(f"[keel] generated tests: {passed} passed, {failed} failed -> {status.upper()}")
    return exit_code_for(status)


if __name__ == "__main__":
    raise SystemExit(main())
