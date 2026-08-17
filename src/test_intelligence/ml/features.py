"""Per-file feature extraction for the PR-risk model.

Two extraction modes share one code path, distinguished by `as_of`:

- **Historical** (`as_of` = a past timestamp, `commit_sha` = the commit that existed
  then): used when building training examples from rows already in the database.
  Git history can be queried "as of" a past point without checking anything out
  (`git log --before=...`, `git show <sha>:<path>`), so file size and cyclomatic
  complexity reflect the file's *actual state at that commit*, not its current
  state. `coverage_percent` is NOT computable historically without re-running the
  full suite at that exact commit (too expensive to do per training example), so it
  arrives as `None` -> stored as the sentinel -1.0 ("unknown").

- **Live** (`as_of` = None): used by predict_pr_risk (Milestone 8) to score the
  *current* working tree. Reads the file straight off disk and accepts a real,
  freshly-computed `coverage_percent` from analyze_coverage.

Either way, the DB-backed features (times_changed_historically, past_failure_count,
tests_touching_file) are counted only over rows at-or-before `as_of` — for live
mode that means "everything recorded so far," which is exactly what a real PR-risk
prediction should be able to see.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import git
from radon.complexity import cc_visit
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from test_intelligence.db.models import FileChange, TestOutcome, TestResult, TestRun

# Sentinel for "we don't know" rather than 0.0, which would otherwise be
# indistinguishable from "genuinely zero coverage" / "genuinely zero days old".
UNKNOWN_FEATURE_VALUE = -1.0

FEATURE_NAMES = [
    "lines_added",
    "lines_deleted",
    "times_changed_historically",
    "past_failure_count",
    "coverage_percent",
    "tests_touching_file",
    "days_since_last_modified",
    "distinct_authors",
    "file_size_bytes",
    "cyclomatic_complexity",
]


@dataclass(frozen=True)
class FileFeatures:
    lines_added: int
    lines_deleted: int
    times_changed_historically: int
    past_failure_count: int
    coverage_percent: float
    tests_touching_file: int
    days_since_last_modified: float
    distinct_authors: int
    file_size_bytes: int
    cyclomatic_complexity: float

    def to_vector(self) -> list[float]:
        return [
            float(self.lines_added),
            float(self.lines_deleted),
            float(self.times_changed_historically),
            float(self.past_failure_count),
            self.coverage_percent,
            float(self.tests_touching_file),
            self.days_since_last_modified,
            float(self.distinct_authors),
            float(self.file_size_bytes),
            self.cyclomatic_complexity,
        ]


def _git_history_features_sync(
    repo_path: Path, file_path: str, as_of: datetime | None
) -> tuple[float, int]:
    """(days_since_last_modified, distinct_authors) as of `as_of` (or now, if None).

    Both UNKNOWN_FEATURE_VALUE / 0 if repo_path isn't a git repo, no longer exists
    on disk (a repo recorded in the past may since have moved or been deleted —
    training on historical rows must degrade gracefully, not crash, when that
    happens), or the file has no history yet.
    """
    try:
        repo = git.Repo(repo_path, search_parent_directories=False)
    except (git.InvalidGitRepositoryError, git.NoSuchPathError):
        return UNKNOWN_FEATURE_VALUE, 0

    try:
        commits = list(repo.iter_commits(paths=file_path, until=as_of))
    except (git.GitCommandError, ValueError):
        return UNKNOWN_FEATURE_VALUE, 0

    if not commits:
        return UNKNOWN_FEATURE_VALUE, 0

    reference_time = as_of if as_of is not None else datetime.now(commits[0].committed_datetime.tzinfo)
    last_modified = commits[0].committed_datetime  # iter_commits is newest-first
    days_since_last_modified = max((reference_time - last_modified).total_seconds() / 86400, 0.0)
    distinct_authors = len({c.author.email for c in commits})

    return days_since_last_modified, distinct_authors


def _file_content_and_size_sync(
    repo_path: Path, file_path: str, commit_sha: str | None
) -> tuple[str | None, int]:
    """Source text (for complexity analysis) and byte size, either from a specific
    historical commit (`git show sha:path`) or straight off disk for live mode.
    """
    if commit_sha is not None:
        try:
            repo = git.Repo(repo_path, search_parent_directories=False)
            content = repo.git.show(f"{commit_sha}:{file_path}")
            return content, len(content.encode("utf-8"))
        except (git.InvalidGitRepositoryError, git.NoSuchPathError, git.GitCommandError):
            return None, 0

    full_path = repo_path / file_path
    try:
        content = full_path.read_text(encoding="utf-8")
        return content, full_path.stat().st_size
    except (OSError, UnicodeDecodeError):
        return None, 0


def _cyclomatic_complexity(source: str | None) -> float:
    """Sum of per-function/method complexity from radon. 0.0 for unparseable
    content (wrong language, syntax error) or a file with no functions at all —
    both are legitimate "nothing complex here" signals, not extraction failures.
    """
    if not source:
        return 0.0
    try:
        blocks = cc_visit(source)
    except SyntaxError:
        return 0.0
    return float(sum(b.complexity for b in blocks))


async def _count_file_changes(
    session: AsyncSession, repo_id: int, file_path: str, as_of: datetime | None
) -> int:
    query = (
        select(func.count())
        .select_from(FileChange)
        .join(TestRun, FileChange.run_id == TestRun.id)
        .where(TestRun.repo_id == repo_id, FileChange.file_path == file_path)
    )
    if as_of is not None:
        query = query.where(TestRun.started_at <= as_of)
    return (await session.execute(query)).scalar_one()


async def _count_past_failures(
    session: AsyncSession, repo_id: int, file_path: str, as_of: datetime | None
) -> int:
    query = (
        select(func.count())
        .select_from(TestResult)
        .join(TestRun, TestResult.run_id == TestRun.id)
        .where(
            TestRun.repo_id == repo_id,
            TestResult.file_path == file_path,
            TestResult.outcome.in_([TestOutcome.FAILED, TestOutcome.ERROR]),
        )
    )
    if as_of is not None:
        query = query.where(TestRun.started_at <= as_of)
    return (await session.execute(query)).scalar_one()


async def _count_tests_touching_file(
    session: AsyncSession, repo_id: int, file_path: str, as_of: datetime | None
) -> int:
    query = (
        select(func.count(func.distinct(TestResult.node_id)))
        .select_from(TestResult)
        .join(TestRun, TestResult.run_id == TestRun.id)
        .where(TestRun.repo_id == repo_id, TestResult.file_path == file_path)
    )
    if as_of is not None:
        query = query.where(TestRun.started_at <= as_of)
    return (await session.execute(query)).scalar_one()


async def extract_file_features(
    session: AsyncSession,
    *,
    repo_id: int,
    repo_path: Path,
    file_path: str,
    lines_added: int,
    lines_deleted: int,
    as_of: datetime | None,
    commit_sha: str | None,
    coverage_percent: float | None,
) -> FileFeatures:
    """Build one file's feature vector for either training (as_of=a past run's
    timestamp, commit_sha=that run's commit) or live prediction (as_of=None,
    commit_sha=None -> reads the working tree as it is right now).
    """
    # Sequential, not asyncio.gather: a single AsyncSession/AsyncConnection cannot
    # run concurrent operations — SQLAlchemy raises InvalidRequestError
    # ("provisioning a new connection; concurrent operations are not permitted")
    # if two queries against the same session are in flight at once.
    times_changed = await _count_file_changes(session, repo_id, file_path, as_of)
    past_failures = await _count_past_failures(session, repo_id, file_path, as_of)
    tests_touching = await _count_tests_touching_file(session, repo_id, file_path, as_of)

    # These two don't touch the session, so they're safe to run concurrently with
    # each other on worker threads.
    (days_since_modified, distinct_authors), (content, file_size) = await asyncio.gather(
        asyncio.to_thread(_git_history_features_sync, repo_path, file_path, as_of),
        asyncio.to_thread(_file_content_and_size_sync, repo_path, file_path, commit_sha),
    )
    complexity = _cyclomatic_complexity(content)

    return FileFeatures(
        lines_added=lines_added,
        lines_deleted=lines_deleted,
        times_changed_historically=times_changed,
        past_failure_count=past_failures,
        coverage_percent=coverage_percent if coverage_percent is not None else UNKNOWN_FEATURE_VALUE,
        tests_touching_file=tests_touching,
        days_since_last_modified=days_since_modified,
        distinct_authors=distinct_authors,
        file_size_bytes=file_size,
        cyclomatic_complexity=complexity,
    )
