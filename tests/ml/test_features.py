"""Tests for per-file feature extraction, against the real git_history_repo fixture
(see tests/conftest.py) — real git log/git show queries, not mocked git output.
"""

from __future__ import annotations

from datetime import UTC, datetime

from test_intelligence.ml.features import UNKNOWN_FEATURE_VALUE, extract_file_features


async def test_live_extraction_reflects_current_state(db_session, git_history_repo):
    repo_dir, _commit1_sha, _commit2_sha = git_history_repo

    features = await extract_file_features(
        db_session,
        repo_id=0,  # no FileChange/TestResult rows recorded for this fixture repo
        repo_path=repo_dir,
        file_path="pkg/calculator.py",
        lines_added=5,
        lines_deleted=0,
        as_of=None,
        commit_sha=None,
        coverage_percent=87.5,
    )

    # commit2's content: add() (complexity 1) + subtract() with one branch (complexity 2)
    assert features.cyclomatic_complexity == 3.0
    assert features.file_size_bytes == (repo_dir / "pkg" / "calculator.py").stat().st_size
    assert features.distinct_authors == 2  # alice AND bob have both touched this file
    assert features.days_since_last_modified > 300  # commit2 was backdated to 2024-02-01
    assert features.coverage_percent == 87.5
    assert features.lines_added == 5
    assert features.lines_deleted == 0


async def test_historical_extraction_reflects_state_as_of_the_first_commit(
    db_session, git_history_repo
):
    repo_dir, commit1_sha, _commit2_sha = git_history_repo
    as_of = datetime(2024, 1, 2, tzinfo=UTC)  # one day after commit1

    features = await extract_file_features(
        db_session,
        repo_id=0,
        repo_path=repo_dir,
        file_path="pkg/calculator.py",
        lines_added=2,
        lines_deleted=0,
        as_of=as_of,
        commit_sha=commit1_sha,
        coverage_percent=None,
    )

    # commit1's content: add() only (complexity 1) — subtract() didn't exist yet
    assert features.cyclomatic_complexity == 1.0
    assert features.distinct_authors == 1  # only alice, as of this point in history
    # commit1 was exactly one day before as_of
    assert 0.9 < features.days_since_last_modified < 1.1
    # coverage_percent=None (not knowable historically) -> the explicit sentinel
    assert features.coverage_percent == UNKNOWN_FEATURE_VALUE


async def test_historical_extraction_does_not_see_future_authors(db_session, git_history_repo):
    """A feature extracted as-of commit1's time must not know commit2 (bob) exists
    yet — this is the whole point of as_of-based historical extraction: training
    examples must only ever see what was true at that point in time, never a
    future state, or the model would be training on information it couldn't have
    had for a real prediction.
    """
    repo_dir, commit1_sha, _commit2_sha = git_history_repo
    as_of = datetime(2024, 1, 2, tzinfo=UTC)

    features = await extract_file_features(
        db_session,
        repo_id=0,
        repo_path=repo_dir,
        file_path="pkg/calculator.py",
        lines_added=0,
        lines_deleted=0,
        as_of=as_of,
        commit_sha=commit1_sha,
        coverage_percent=None,
    )
    assert features.distinct_authors == 1


async def test_extraction_handles_a_file_with_no_history_gracefully(db_session, git_history_repo):
    repo_dir, _commit1_sha, _commit2_sha = git_history_repo

    features = await extract_file_features(
        db_session,
        repo_id=0,
        repo_path=repo_dir,
        file_path="pkg/never_existed.py",
        lines_added=0,
        lines_deleted=0,
        as_of=None,
        commit_sha=None,
        coverage_percent=None,
    )
    assert features.days_since_last_modified == UNKNOWN_FEATURE_VALUE
    assert features.distinct_authors == 0
    assert features.file_size_bytes == 0
    assert features.cyclomatic_complexity == 0.0


async def test_to_vector_matches_feature_names_order():
    from test_intelligence.ml.features import FEATURE_NAMES, FileFeatures

    features = FileFeatures(
        lines_added=1,
        lines_deleted=2,
        times_changed_historically=3,
        past_failure_count=4,
        coverage_percent=5.0,
        tests_touching_file=6,
        days_since_last_modified=7.0,
        distinct_authors=8,
        file_size_bytes=9,
        cyclomatic_complexity=10.0,
    )
    assert len(features.to_vector()) == len(FEATURE_NAMES)
    assert features.to_vector() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
