"""Tests for record_test_run's pytest+JUnit XML execution layer.

_reconstruct_node_id is tested directly against the exact (file, classname, name)
triples pytest's real JUnit output produces (verified empirically — see the
docstring on pytest_runner.py — not guessed from the schema docs). The rest run a
real pytest subprocess against small fixture repos, same philosophy as
test_coverage_runner.py: no mocking of subprocess or XML parsing.
"""

from __future__ import annotations

from pathlib import Path

from test_intelligence.db.models import TestOutcome
from test_intelligence.runners.pytest_runner import (
    _reconstruct_node_id,
    run_pytest_and_parse,
)

SAMPLE_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "sample_repo"
FAILING_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "failing_repo"


def test_reconstruct_node_id_for_a_plain_function():
    assert (
        _reconstruct_node_id("tests/test_bar.py", "tests.test_bar", "test_foo")
        == "tests/test_bar.py::test_foo"
    )


def test_reconstruct_node_id_for_a_class_method():
    assert (
        _reconstruct_node_id("tests/test_bar.py", "tests.test_bar.TestGroup", "test_foo")
        == "tests/test_bar.py::TestGroup::test_foo"
    )


def test_reconstruct_node_id_falls_back_gracefully_for_unrecognised_shapes():
    # Doesn't match the module_dotted-prefix pattern at all (e.g. a custom
    # junit_prefix) — should still produce *a* stable identifier, not raise.
    node_id = _reconstruct_node_id("tests/test_bar.py", "some.other.prefix", "test_foo")
    assert node_id == "tests/test_bar.py::some.other.prefix::test_foo"


async def test_run_pytest_and_parse_reports_every_outcome_for_a_mixed_repo():
    resolved_repo, outcome = await run_pytest_and_parse(str(FAILING_REPO))

    assert resolved_repo == FAILING_REPO.resolve()
    outcomes = {r.outcome for r in outcome.results}
    assert outcomes == {TestOutcome.PASSED, TestOutcome.FAILED, TestOutcome.SKIPPED}

    failed = next(r for r in outcome.results if r.outcome == TestOutcome.FAILED)
    assert failed.node_id.endswith("test_mixed.py::test_fails")
    assert failed.error_message  # JUnit captured a real assertion message

    passed = next(r for r in outcome.results if r.outcome == TestOutcome.PASSED)
    assert passed.error_message is None


async def test_run_pytest_and_parse_does_not_leak_this_projects_own_git_identity():
    # Neither fixture repo is independently version-controlled — both must report
    # (None, None) rather than accidentally picking up this project's own commit/
    # branch via GitPython's parent-directory search. See git/repo_info.py.
    _, outcome = await run_pytest_and_parse(str(SAMPLE_REPO))
    assert outcome.commit_sha is None
    assert outcome.branch is None
