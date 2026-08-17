"""Async engine + session factory.

One `AsyncEngine` is created per process and reused (creating a new one per request
would mean re-establishing a connection pool constantly). Each unit of work gets its
own `AsyncSession` from `session_scope()`, which commits on success and rolls back on
any exception — callers never need to remember to call `.commit()` themselves.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from test_intelligence.config import settings

engine = create_async_engine(settings.database_url, pool_pre_ping=True)

async_session_factory = async_sessionmaker(engine, expire_on_commit=False)


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Yield an AsyncSession bound to a single transaction.

    Usage:
        async with session_scope() as session:
            session.add(some_model)
            # commits automatically on clean exit; rolls back on exception
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
