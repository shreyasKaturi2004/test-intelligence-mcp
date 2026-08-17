"""Shared pytest fixtures for this project's own test suite.

Testing philosophy for the DB layer: use a real, disposable Postgres database (not
sqlite, not mocks) so these tests actually exercise the same driver, SQL dialect, and
migration path as production. That's also what GitHub Actions CI will provide via a
Postgres service container (Milestone 9), so local and CI runs behave identically.

The DATABASE_URL override below MUST happen before any `test_intelligence.*` module
is imported anywhere in the test session — `test_intelligence.config.settings` and
`test_intelligence.db.session.engine` are both constructed once, at import time, from
whatever DATABASE_URL is visible then. Because conftest.py is always imported by
pytest before any test module, doing it here at module level (not inside a fixture)
guarantees the ordering.

The host:port portion is read from whatever DATABASE_URL is already in the
environment (falling back to the local-dev default) rather than hardcoded, so this
works unmodified wherever Postgres actually is reachable — localhost:5433 for local
dev/docker-compose, but also CI, a different port, or a non-localhost host — without
this file needing to know which. Only the database *name* is swapped, since the
whole point is running against an isolated, disposable database, never whatever
DATABASE_URL's caller actually pointed at.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest
import pytest_asyncio
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from alembic import command

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_DEFAULT_DATABASE_URL = (
    "postgresql+asyncpg://test_intelligence:test_intelligence@localhost:5433/test_intelligence"
)


def _with_db_name(database_url: str, db_name: str) -> str:
    parts = urlsplit(database_url)
    return urlunsplit(parts._replace(path=f"/{db_name}"))


# The "real" dev/CI database — whatever DATABASE_URL the environment already
# provides (e.g. set via $GITHUB_ENV in CI) — used only as a maintenance connection
# to issue CREATE DATABASE / DROP DATABASE for the disposable test database below
# (you can't drop or create the database you're currently connected to).
ADMIN_DATABASE_URL = os.environ.get("DATABASE_URL", _DEFAULT_DATABASE_URL)
TEST_DB_NAME = "test_intelligence_test"

os.environ["DATABASE_URL"] = _with_db_name(ADMIN_DATABASE_URL, TEST_DB_NAME)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def _test_database():
    """Create a fresh test-only database and run the real Alembic migrations against
    it (the exact same migration scripts used in dev/prod), once per test session.

    Using `alembic upgrade head` here — rather than `Base.metadata.create_all()` —
    means these tests also double as a check that the migrations themselves are
    correct, not just the ORM models.
    """
    admin_engine = create_async_engine(ADMIN_DATABASE_URL, isolation_level="AUTOCOMMIT")
    async with admin_engine.connect() as conn:
        await conn.execute(text(f'DROP DATABASE IF EXISTS "{TEST_DB_NAME}" WITH (FORCE)'))
        await conn.execute(text(f'CREATE DATABASE "{TEST_DB_NAME}"'))
    await admin_engine.dispose()

    def _upgrade() -> None:
        # alembic.command.upgrade is synchronous; run it on a worker thread so it
        # doesn't try to nest inside the event loop pytest-asyncio is already running
        # (alembic/env.py calls asyncio.run() internally, which requires no loop to
        # already be running in the current thread).
        cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
        command.upgrade(cfg, "head")

    await asyncio.to_thread(_upgrade)

    yield


@pytest_asyncio.fixture
async def db_session():
    """One AsyncSession per test, wrapped in an outer transaction that's always
    rolled back at teardown — so tests can freely INSERT/UPDATE/DELETE and even call
    `session.commit()` without leaking state into the next test or needing to
    truncate tables manually. This is the standard SQLAlchemy 2.0 pattern for test
    isolation (`join_transaction_mode="create_savepoint"` turns a nested commit into
    a SAVEPOINT release instead of ending the outer transaction).
    """
    from test_intelligence.db.session import engine

    connection = await engine.connect()
    outer_transaction = await connection.begin()
    session_factory = async_sessionmaker(
        bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint"
    )
    session = session_factory()

    try:
        yield session
    finally:
        await session.close()
        await outer_transaction.rollback()
        await connection.close()


HISTORY_REPO_DIR = PROJECT_ROOT / "tests" / "fixtures" / "history_repo"


@pytest.fixture(scope="session")
def git_history_repo():
    """A real, disposable git repo with two controlled commits touching the same
    file, recreated fresh every test session (never committed to this project's own
    history — its .git/ is gitignored) so ml/features.py's historical extraction
    (git log --before, git show <sha>:<path>) and record_test_run's file_changes
    population have something real and deterministic to run against.

    Commit 1 (2024-01-01, alice@example.com): calculator.py with add() only.
    Commit 2 (2024-02-01, bob@example.com): adds subtract() (with a real bug that
    makes one test genuinely fail) and a second test file exercising it — two
    distinct authors, a real diff, a real complexity increase, and a real test
    failure to assert against.

    Returns (repo_dir, commit1_sha, commit2_sha).
    """
    import shutil
    import stat

    import git

    def _force_remove_readonly(func, path, _exc):
        # git marks objects under .git/objects/ read-only on Windows; shutil.rmtree
        # can't delete them without this — clear the flag and retry once.
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if HISTORY_REPO_DIR.exists():
        shutil.rmtree(HISTORY_REPO_DIR, onexc=_force_remove_readonly)
    (HISTORY_REPO_DIR / "pkg").mkdir(parents=True)
    (HISTORY_REPO_DIR / "tests").mkdir(parents=True)

    (HISTORY_REPO_DIR / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'
    )
    (HISTORY_REPO_DIR / "pkg" / "__init__.py").write_text("")

    repo = git.Repo.init(HISTORY_REPO_DIR, initial_branch="main")

    def _commit(message: str, author_name: str, author_email: str, when: str) -> str:
        with repo.config_writer() as cfg:
            cfg.set_value("user", "name", author_name)
            cfg.set_value("user", "email", author_email)
        repo.git.add(A=True)
        commit = repo.index.commit(
            message, author_date=when, commit_date=when
        )
        return commit.hexsha

    (HISTORY_REPO_DIR / "pkg" / "calculator.py").write_text(
        "def add(a, b):\n    return a + b\n"
    )
    (HISTORY_REPO_DIR / "tests" / "test_calculator.py").write_text(
        "from pkg.calculator import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    commit1_sha = _commit(
        "add calculator with add()", "Alice", "alice@example.com", "2024-01-01 00:00:00 +0000"
    )

    (HISTORY_REPO_DIR / "pkg" / "calculator.py").write_text(
        "def add(a, b):\n"
        "    return a + b\n"
        "\n"
        "\n"
        "def subtract(a, b):\n"
        "    # bug: sign is wrong when a < b\n"
        "    if a < b:\n"
        "        return b - a\n"
        "    return a - b\n"
    )
    (HISTORY_REPO_DIR / "tests" / "test_calculator.py").write_text(
        "from pkg.calculator import add, subtract\n"
        "\n"
        "\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n"
        "\n"
        "\n"
        "def test_subtract():\n"
        "    assert subtract(5, 3) == 2\n"
        "\n"
        "\n"
        "def test_subtract_negative():\n"
        "    assert subtract(3, 5) == -2\n"
    )
    commit2_sha = _commit(
        "add subtract()", "Bob", "bob@example.com", "2024-02-01 00:00:00 +0000"
    )

    return HISTORY_REPO_DIR, commit1_sha, commit2_sha
