"""Shared read/write query helpers against the DB models, used by more than one
MCP tool (record_test_run writes through get_or_create_repository; get_test_history
and, later, train_risk_model/predict_pr_risk read through the others).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from test_intelligence.db.models import Repository, TestResult, TestRun


async def get_or_create_repository(session: AsyncSession, resolved_repo_path: Path) -> Repository:
    """Look up the Repository row for this local path, creating it on first sight.

    `name` doubles as the repo's identity key here: it's set to the resolved
    absolute path, which is trivially unique per local checkout (unlike a bare
    directory name like "myrepo", which collides across different locations) and
    still human-readable. `path` duplicates the same value in its own column,
    matching the schema's "name, path or remote URL" shape from the data model.
    """
    identity = str(resolved_repo_path)

    existing = (
        await session.execute(select(Repository).where(Repository.name == identity))
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    repo = Repository(name=identity, path=identity)
    session.add(repo)
    await session.flush()  # assigns repo.id without ending the caller's transaction
    return repo


async def get_test_history(
    session: AsyncSession, file_path: str | None, limit: int
) -> list[dict[str, Any]]:
    """Most-recent-first test result history, optionally filtered to one file path,
    across every repository this server has recorded runs for.
    """
    query = (
        select(TestResult, TestRun, Repository)
        .join(TestRun, TestResult.run_id == TestRun.id)
        .join(Repository, TestRun.repo_id == Repository.id)
        # id.desc() as a tiebreaker matters in practice: Postgres's now() resolves to
        # the same value for every call within one transaction, so two runs recorded
        # back-to-back inside the same transaction can otherwise get identical
        # started_at timestamps and land in an arbitrary order.
        .order_by(TestRun.started_at.desc(), TestRun.id.desc())
        .limit(limit)
    )
    if file_path:
        query = query.where(TestResult.file_path == file_path)

    rows = (await session.execute(query)).all()

    return [
        {
            "repo_name": repo.name,
            "run_id": run.id,
            "commit_sha": run.commit_sha,
            "branch": run.branch,
            "started_at": run.started_at.isoformat(),
            "node_id": result.node_id,
            "file_path": result.file_path,
            "outcome": result.outcome.value,
            "duration_seconds": result.duration_seconds,
            "error_message": result.error_message,
        }
        for result, run, repo in rows
    ]
