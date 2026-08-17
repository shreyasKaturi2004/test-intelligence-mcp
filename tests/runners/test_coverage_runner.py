"""Tests for analyze_coverage's real implementation.

Runs pytest+coverage as a genuine subprocess against tests/fixtures/sample_repo — a
small, deterministic throwaway repo checked into this project — and asserts on the
parsed coverage.json numbers. No mocking of subprocess or coverage.py: the whole
point of this tool is real numbers, so its own tests hold it to that.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from test_intelligence.runners.coverage_runner import analyze_coverage_impl
from test_intelligence.safety import RepoPathNotAllowedError

FIXTURE_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "sample_repo"


async def test_analyze_coverage_reports_real_numbers_for_fixture_repo():
    result = await analyze_coverage_impl(str(FIXTURE_REPO))

    assert result["status"] == "ok"
    assert result["tests_passed"] is True
    assert 0 < result["overall_coverage_percent"] < 100

    calculator_entry = next(
        f for f in result["files"] if f["file"].endswith("calculator.py")
    )
    # divide()'s ValueError branch is never exercised by test_calculator.py,
    # so this file must show up as partially, not fully, covered.
    assert calculator_entry["uncovered_line_count"] > 0
    assert calculator_entry["coverage_percent"] < 100


async def test_analyze_coverage_can_scope_to_a_test_path():
    result = await analyze_coverage_impl(str(FIXTURE_REPO), test_path="tests/test_calculator.py")

    assert result["status"] == "ok"
    assert result["tests_passed"] is True


async def test_analyze_coverage_rejects_paths_outside_the_allowlist():
    with pytest.raises(RepoPathNotAllowedError):
        await analyze_coverage_impl(r"C:\Windows\System32")


async def test_analyze_coverage_reports_missing_repo_as_error():
    with pytest.raises(FileNotFoundError):
        await analyze_coverage_impl(str(FIXTURE_REPO.parent / "does-not-exist"))
