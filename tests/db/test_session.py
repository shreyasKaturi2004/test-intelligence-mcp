"""Tests for session_scope() itself: does it really commit on success and roll back
on exception? These deliberately use session_scope directly against the real test
database (not the savepoint-isolated db_session fixture in conftest.py) because the
whole point is to verify session_scope's own commit/rollback behaviour, which needs
real commits to observe.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from test_intelligence.db.models import Repository
from test_intelligence.db.session import session_scope


async def test_session_scope_commits_on_clean_exit():
    async with session_scope() as session:
        session.add(Repository(name="scope-commit-repo"))

    try:
        async with session_scope() as session:
            fetched = (
                await session.execute(
                    select(Repository).where(Repository.name == "scope-commit-repo")
                )
            ).scalar_one_or_none()
            assert fetched is not None
    finally:
        async with session_scope() as session:
            repo = (
                await session.execute(
                    select(Repository).where(Repository.name == "scope-commit-repo")
                )
            ).scalar_one_or_none()
            if repo is not None:
                await session.delete(repo)


async def test_session_scope_rolls_back_on_exception():
    with pytest.raises(RuntimeError):
        async with session_scope() as session:
            session.add(Repository(name="scope-rollback-repo"))
            await session.flush()
            raise RuntimeError("simulated failure mid-transaction")

    async with session_scope() as session:
        fetched = (
            await session.execute(
                select(Repository).where(Repository.name == "scope-rollback-repo")
            )
        ).scalar_one_or_none()
        assert fetched is None
