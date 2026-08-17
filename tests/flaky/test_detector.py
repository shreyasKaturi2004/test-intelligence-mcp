"""Tests for detect_flaky_tests: real repeated pytest subprocess runs against
fixture repos, no mocking — including the fixture repo with a deliberately,
deterministically flaky test (see tests/fixtures/flaky_repo/tests/test_flaky.py).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select

from test_intelligence.db.models import FlakyReport, Repository
from test_intelligence.db.session import session_scope
from test_intelligence.flaky.detector import detect_flaky_tests_impl

SAMPLE_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "sample_repo"
FLAKY_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "flaky_repo"
COUNTER_FILE = FLAKY_REPO / "tests" / ".flaky_counter"


@pytest.fixture(autouse=True)
def reset_flaky_counter():
    """test_alternates' pass/fail state persists to disk across subprocess runs
    (by design — see the fixture file) — reset it before every test in this module
    so each test starts from the same deterministic state (next run passes).
    """
    COUNTER_FILE.unlink(missing_ok=True)
    yield
    COUNTER_FILE.unlink(missing_ok=True)


class RecordingProgressReporter:
    def __init__(self):
        self.calls: list[tuple[float, float | None, str | None]] = []

    async def report_progress(self, progress, total=None, message=None):
        self.calls.append((progress, total, message))


@pytest.fixture
async def cleanup_repos():
    created_repo_ids: list[int] = []
    yield created_repo_ids
    async with session_scope() as session:
        for repo_id in created_repo_ids:
            repo = await session.get(Repository, repo_id)
            if repo is not None:
                await session.delete(repo)  # cascades to flaky_reports


async def test_detect_flaky_tests_requires_at_least_two_runs():
    result = await detect_flaky_tests_impl(str(FLAKY_REPO), runs=1)
    assert result["status"] == "error"
    assert result["error"] == "insufficient_runs"


async def test_detect_flaky_tests_does_not_flag_a_fully_stable_repo(cleanup_repos):
    result = await detect_flaky_tests_impl(str(SAMPLE_REPO), runs=3)
    cleanup_repos.append(result["repo_id"])

    assert result["status"] == "ok"
    assert result["runs_completed"] == 3
    assert result["flaky_test_count"] == 0
    assert result["flaky_tests"] == []


async def test_detect_flaky_tests_catches_the_deliberately_flaky_test(cleanup_repos):
    result = await detect_flaky_tests_impl(str(FLAKY_REPO), runs=4)
    cleanup_repos.append(result["repo_id"])

    assert result["status"] == "ok"
    assert result["runs_completed"] == 4
    assert result["flaky_test_count"] == 1

    flaky = result["flaky_tests"][0]
    assert flaky["node_id"].endswith("test_flaky.py::test_alternates")
    # counter alternates pass/fail every run starting from pass -> 2 of 4 disagree
    # with whichever outcome is the (tied) majority
    assert flaky["runs_observed"] == 4
    assert flaky["inconsistency_count"] == 2
    assert flaky["flakiness_rate"] == 0.5
    assert set(flaky["outcomes"]) == {"passed", "failed"}

    # test_stable must never appear in the flaky list
    assert all(t["node_id"].endswith("test_alternates") for t in result["flaky_tests"])


async def test_detect_flaky_tests_persists_a_flaky_report(cleanup_repos):
    await detect_flaky_tests_impl(str(FLAKY_REPO), runs=4)

    async with session_scope() as session:
        repo = (
            await session.execute(
                select(Repository).where(Repository.name == str(FLAKY_REPO.resolve()))
            )
        ).scalar_one()
        cleanup_repos.append(repo.id)

        reports = (
            await session.execute(select(FlakyReport).where(FlakyReport.repo_id == repo.id))
        ).scalars().all()

    assert len(reports) == 1
    assert reports[0].node_id.endswith("test_flaky.py::test_alternates")
    assert reports[0].runs_observed == 4
    assert reports[0].inconsistency_count == 2


async def test_detect_flaky_tests_reports_progress(cleanup_repos):
    reporter = RecordingProgressReporter()
    result = await detect_flaky_tests_impl(str(SAMPLE_REPO), runs=3, progress=reporter)
    cleanup_repos.append(result["repo_id"])

    assert result["status"] == "ok"
    # one call before each run (0/3, 1/3, 2/3) plus a final 3/3 "Done" call
    assert len(reporter.calls) == 4
    assert reporter.calls[0] == (0, 3, "Running suite (run 1 of 3)")
    assert reporter.calls[-1] == (3, 3, "Done")
