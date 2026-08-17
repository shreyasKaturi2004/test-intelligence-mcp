"""End-to-end tests for record_test_run: real pytest subprocess -> real JUnit parse
-> real commit to the database, all the way through. Uses session_scope directly
(like test_session.py) rather than the rollback-isolated db_session fixture, since
record_test_run_impl commits for real — so these clean up what they write.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select

from test_intelligence.db.models import FileChange, Repository, TestResult
from test_intelligence.db.session import session_scope
from test_intelligence.runners.record_run import record_test_run_impl

FAILING_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "failing_repo"


@pytest.fixture
async def cleanup_repos():
    created_repo_ids: list[int] = []
    yield created_repo_ids
    async with session_scope() as session:
        for repo_id in created_repo_ids:
            repo = await session.get(Repository, repo_id)
            if repo is not None:
                await session.delete(repo)  # cascades to test_runs/test_results


async def test_record_test_run_persists_repository_run_and_all_results(cleanup_repos):
    result = await record_test_run_impl(str(FAILING_REPO))
    cleanup_repos.append(result["repo_id"])

    assert result["status"] == "ok"
    assert result["total_tests"] == 3
    assert result["passed_count"] == 1
    assert result["failed_count"] == 1
    assert result["skipped_count"] == 1
    assert result["commit_sha"] is None  # failing_repo isn't its own git repo
    assert result["branch"] is None
    assert result["files_changed"] == 0  # no git history to diff against

    async with session_scope() as session:
        results = (
            await session.execute(
                select(TestResult).where(TestResult.run_id == result["run_id"])
            )
        ).scalars().all()
        assert len(results) == 3
        assert {r.node_id.rsplit("::", 1)[-1] for r in results} == {
            "test_passes",
            "test_fails",
            "test_skipped",
        }


async def test_record_test_run_reuses_the_same_repository_across_repeated_calls(
    cleanup_repos,
):
    first = await record_test_run_impl(str(FAILING_REPO))
    cleanup_repos.append(first["repo_id"])
    second = await record_test_run_impl(str(FAILING_REPO))

    assert first["repo_id"] == second["repo_id"]
    assert first["run_id"] != second["run_id"]


async def test_record_test_run_populates_file_changes_from_a_real_git_diff(
    git_history_repo, cleanup_repos
):
    repo_dir, _commit1_sha, commit2_sha = git_history_repo

    result = await record_test_run_impl(str(repo_dir))
    cleanup_repos.append(result["repo_id"])

    assert result["status"] == "ok"
    assert result["commit_sha"] == commit2_sha
    assert result["branch"] == "main"
    # HEAD~1..HEAD changed exactly pkg/calculator.py and tests/test_calculator.py
    assert result["files_changed"] == 2

    async with session_scope() as session:
        changes = (
            await session.execute(
                select(FileChange).where(FileChange.run_id == result["run_id"])
            )
        ).scalars().all()

    changes_by_path = {c.file_path: c for c in changes}
    assert set(changes_by_path) == {"pkg/calculator.py", "tests/test_calculator.py"}
    assert changes_by_path["pkg/calculator.py"].lines_added > 0
    # subtract()'s bug makes test_subtract_negative fail -> every file in this run
    # is marked tests_failed_after=True (the deliberately coarse, honest signal —
    # see record_run.py's comment on why it's not per-file-path attribution).
    assert changes_by_path["pkg/calculator.py"].tests_failed_after is True
    assert changes_by_path["tests/test_calculator.py"].tests_failed_after is True
