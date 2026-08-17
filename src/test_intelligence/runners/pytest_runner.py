"""Real pytest execution + JUnit XML parsing for record_test_run.

Like analyze_coverage, this parses a machine-readable report rather than scraping
terminal text — here, pytest's built-in `--junitxml` output (no extra plugin
dependency needed in the target repo, unlike coverage which needs pytest-cov).

One non-obvious wrinkle, verified empirically rather than assumed: pytest's default
JUnit XML schema ("xunit2") omits the `file`/`line` attributes per testcase, so a
node ID (pytest's own `path/to/test_file.py::TestClass::test_name` identifier) can't
be read directly off the XML — only `classname` (a dotted module+class path) and
`name` are guaranteed. Passing `-o junit_family=legacy` restores `file`/`line`,
which combined with `classname`/`name` is enough to reconstruct the exact node ID
(see _reconstruct_node_id below).
"""

from __future__ import annotations

import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from test_intelligence.config import settings
from test_intelligence.db.models import TestOutcome
from test_intelligence.git.repo_info import get_git_info
from test_intelligence.paths import normalize_path
from test_intelligence.runners.subprocess_utils import (
    resolve_python_executable,
    run_subprocess,
)
from test_intelligence.safety import validate_repo_path


@dataclass(frozen=True)
class ParsedTestResult:
    node_id: str
    file_path: str
    outcome: TestOutcome
    duration_seconds: float
    error_message: str | None


@dataclass(frozen=True)
class PytestRunOutcome:
    """What actually happened, independent of whether/how it gets persisted."""

    results: list[ParsedTestResult]
    duration_seconds: float
    commit_sha: str | None
    branch: str | None


class PytestRunFailedError(RuntimeError):
    """Raised when pytest didn't produce a JUnit report at all (invocation-level
    failure), as opposed to a normal run where some tests fail.
    """

    def __init__(self, message: str, *, pytest_returncode: int, stdout_tail: str, stderr_tail: str):
        super().__init__(message)
        self.pytest_returncode = pytest_returncode
        self.stdout_tail = stdout_tail
        self.stderr_tail = stderr_tail


def _reconstruct_node_id(file_path: str, classname: str, name: str) -> str:
    """Rebuild pytest's own node ID from JUnit's (file, classname, name) triple.

    Verified against real output: for a plain function `test_foo` in
    `tests/test_bar.py`, JUnit gives classname="tests.test_bar", file="tests/test_bar.py"
    -> node_id "tests/test_bar.py::test_foo". For a method `test_foo` on `class
    TestGroup` in the same file, classname="tests.test_bar.TestGroup" -> node_id
    "tests/test_bar.py::TestGroup::test_foo" (the class name is the leftover suffix
    after stripping the module's own dotted path, which we derive from `file`).
    """
    module_dotted = file_path.replace("\\", "/").removesuffix(".py").replace("/", ".")

    if classname == module_dotted:
        return f"{file_path}::{name}"

    if classname.startswith(module_dotted + "."):
        remainder = classname[len(module_dotted) + 1 :]
        return f"{file_path}::{remainder.replace('.', '::')}::{name}"

    # Fallback for edge cases we haven't specifically verified (e.g. a custom
    # junit_prefix, or module layouts where the file/classname pairing is unusual):
    # still produces a stable, if less precise, identifier rather than raising.
    return f"{file_path}::{classname}::{name}"


def _parse_junit_xml(junit_path: Path) -> list[ParsedTestResult]:
    tree = ET.parse(junit_path)
    root = tree.getroot()

    results: list[ParsedTestResult] = []
    for testcase in root.iter("testcase"):
        classname = testcase.get("classname", "")
        name = testcase.get("name", "")
        raw_file_path = testcase.get("file") or classname.replace(".", "/") + ".py"
        file_path = normalize_path(raw_file_path)
        node_id = _reconstruct_node_id(file_path, classname, name)
        duration = float(testcase.get("time", 0.0))

        failure = testcase.find("failure")
        error = testcase.find("error")
        skipped = testcase.find("skipped")

        if failure is not None:
            outcome = TestOutcome.FAILED
            error_message = failure.get("message")
        elif error is not None:
            outcome = TestOutcome.ERROR
            error_message = error.get("message")
        elif skipped is not None:
            outcome = TestOutcome.SKIPPED
            error_message = skipped.get("message")
        else:
            outcome = TestOutcome.PASSED
            error_message = None

        results.append(
            ParsedTestResult(
                node_id=node_id,
                file_path=file_path,
                outcome=outcome,
                duration_seconds=duration,
                error_message=error_message,
            )
        )

    return results


async def run_pytest_and_parse(
    repo_path: str, extra_args: list[str] | None = None
) -> tuple[Path, PytestRunOutcome]:
    """Run the target repo's test suite once and parse the JUnit report.

    Returns the resolved repo path (callers need it again for git-info / naming)
    alongside the parsed outcome, since validate_repo_path is only called here.

    Args:
        extra_args: Additional pytest CLI args appended after the defaults — used by
            detect_flaky_tests to neutralize test-order-randomizing plugins so order
            stays fixed across repeated runs (see flaky/detector.py).
    """
    resolved_repo = validate_repo_path(repo_path)
    python_exe = resolve_python_executable(resolved_repo)
    commit_sha, branch = await get_git_info(resolved_repo)

    with tempfile.TemporaryDirectory() as tmp_dir:
        junit_path = Path(tmp_dir) / "junit.xml"
        args = [
            python_exe,
            "-m",
            "pytest",
            f"--junitxml={junit_path}",
            "-o",
            "junit_family=legacy",
            "--tb=short",
            "-q",
            "-p",
            "no:cacheprovider",
            *(extra_args or []),
        ]

        started = time.monotonic()
        result = await run_subprocess(
            args, cwd=resolved_repo, timeout_seconds=settings.ti_subprocess_timeout_seconds
        )
        duration_seconds = time.monotonic() - started

        if not junit_path.exists():
            raise PytestRunFailedError(
                "pytest ran but produced no JUnit report — likely a collection-time "
                "failure (bad conftest.py, import error, etc.) rather than failing tests.",
                pytest_returncode=result.returncode,
                stdout_tail=result.stdout[-2000:],
                stderr_tail=result.stderr[-2000:],
            )

        results = _parse_junit_xml(junit_path)

    return resolved_repo, PytestRunOutcome(
        results=results,
        duration_seconds=duration_seconds,
        commit_sha=commit_sha,
        branch=branch,
    )
