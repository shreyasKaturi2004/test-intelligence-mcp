"""Tests for the shared DB query helpers (get_or_create_repository, get_test_history)."""

from __future__ import annotations

from sqlalchemy import select

from test_intelligence.db.models import Repository, TestOutcome, TestResult, TestRun
from test_intelligence.db.queries import get_or_create_repository, get_test_history


async def test_get_or_create_repository_creates_once_then_reuses(db_session, tmp_path):
    first = await get_or_create_repository(db_session, tmp_path)
    await db_session.flush()
    second = await get_or_create_repository(db_session, tmp_path)

    assert first.id == second.id

    matches = (
        await db_session.execute(select(Repository).where(Repository.name == str(tmp_path)))
    ).scalars().all()
    assert len(matches) == 1


async def test_get_test_history_orders_most_recent_first_and_filters_by_file(
    db_session, tmp_path
):
    repo = await get_or_create_repository(db_session, tmp_path)
    await db_session.flush()

    older_run = TestRun(repo_id=repo.id, passed_count=1, failed_count=0, skipped_count=0)
    db_session.add(older_run)
    await db_session.flush()
    db_session.add(
        TestResult(
            run_id=older_run.id,
            node_id="tests/test_a.py::test_x",
            file_path="tests/test_a.py",
            outcome=TestOutcome.PASSED,
        )
    )
    await db_session.flush()

    newer_run = TestRun(repo_id=repo.id, passed_count=0, failed_count=1, skipped_count=0)
    db_session.add(newer_run)
    await db_session.flush()
    db_session.add(
        TestResult(
            run_id=newer_run.id,
            node_id="tests/test_b.py::test_y",
            file_path="tests/test_b.py",
            outcome=TestOutcome.FAILED,
        )
    )
    await db_session.flush()

    history = await get_test_history(db_session, file_path=None, limit=50)
    node_ids_in_order = [h["node_id"] for h in history]
    assert node_ids_in_order.index("tests/test_b.py::test_y") < node_ids_in_order.index(
        "tests/test_a.py::test_x"
    )

    filtered = await get_test_history(db_session, file_path="tests/test_a.py", limit=50)
    assert [h["node_id"] for h in filtered] == ["tests/test_a.py::test_x"]


async def test_get_test_history_respects_limit(db_session, tmp_path):
    repo = await get_or_create_repository(db_session, tmp_path)
    await db_session.flush()

    for i in range(5):
        run = TestRun(repo_id=repo.id, passed_count=1, failed_count=0, skipped_count=0)
        db_session.add(run)
        await db_session.flush()
        db_session.add(
            TestResult(
                run_id=run.id,
                node_id=f"tests/test_n.py::test_{i}",
                file_path="tests/test_n.py",
                outcome=TestOutcome.PASSED,
            )
        )
        await db_session.flush()

    history = await get_test_history(db_session, file_path=None, limit=3)
    assert len(history) == 3
