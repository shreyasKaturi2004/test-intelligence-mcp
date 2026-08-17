"""Tests for the ORM models and their relationships/cascades, run against a real
disposable Postgres database (see tests/conftest.py) rather than mocks — this
project's whole job is analysing real test behaviour, so its own tests should hold
themselves to the same standard.
"""

from __future__ import annotations

from sqlalchemy import select

from test_intelligence.db.models import (
    FileChange,
    FlakyReport,
    Repository,
    RiskPrediction,
    TestOutcome,
    TestResult,
    TestRun,
)


async def test_create_and_fetch_repository(db_session):
    repo = Repository(name="demo-repo", path="/tmp/demo-repo")
    db_session.add(repo)
    await db_session.commit()

    fetched = (
        await db_session.execute(select(Repository).where(Repository.name == "demo-repo"))
    ).scalar_one()

    assert fetched.id is not None
    assert fetched.path == "/tmp/demo-repo"
    assert fetched.remote_url is None
    assert fetched.created_at is not None


async def test_run_graph_persists_results_and_file_changes(db_session):
    repo = Repository(name="graph-repo")
    db_session.add(repo)
    await db_session.flush()  # assigns repo.id without ending the test transaction

    run = TestRun(
        repo_id=repo.id,
        commit_sha="a" * 40,
        branch="main",
        duration_seconds=12.5,
        passed_count=1,
        failed_count=1,
        skipped_count=0,
    )
    db_session.add(run)
    await db_session.flush()

    db_session.add_all(
        [
            TestResult(
                run_id=run.id,
                node_id="tests/test_x.py::test_ok",
                file_path="tests/test_x.py",
                outcome=TestOutcome.PASSED,
                duration_seconds=0.01,
            ),
            TestResult(
                run_id=run.id,
                node_id="tests/test_x.py::test_fail",
                file_path="tests/test_x.py",
                outcome=TestOutcome.FAILED,
                duration_seconds=0.02,
                error_message="AssertionError: expected 1 got 2",
            ),
            FileChange(
                run_id=run.id,
                file_path="src/thing.py",
                lines_added=10,
                lines_deleted=2,
                tests_failed_after=True,
            ),
        ]
    )
    await db_session.commit()

    results = (
        await db_session.execute(select(TestResult).where(TestResult.run_id == run.id))
    ).scalars().all()
    assert {r.outcome for r in results} == {TestOutcome.PASSED, TestOutcome.FAILED}

    changes = (
        await db_session.execute(select(FileChange).where(FileChange.run_id == run.id))
    ).scalars().all()
    assert len(changes) == 1
    assert changes[0].tests_failed_after is True


async def test_deleting_repository_cascades_to_runs_results_and_changes(db_session):
    repo = Repository(name="cascade-repo")
    db_session.add(repo)
    await db_session.flush()

    run = TestRun(repo_id=repo.id, passed_count=1, failed_count=0, skipped_count=0)
    db_session.add(run)
    await db_session.flush()

    db_session.add(
        TestResult(
            run_id=run.id,
            node_id="tests/test_y.py::test_ok",
            file_path="tests/test_y.py",
            outcome=TestOutcome.PASSED,
        )
    )
    await db_session.commit()

    await db_session.delete(repo)
    await db_session.commit()

    remaining_runs = (
        await db_session.execute(select(TestRun).where(TestRun.repo_id == repo.id))
    ).scalars().all()
    remaining_results = (
        await db_session.execute(select(TestResult).where(TestResult.run_id == run.id))
    ).scalars().all()
    assert remaining_runs == []
    assert remaining_results == []


async def test_flaky_report_and_risk_prediction_store_independently_of_runs(db_session):
    repo = Repository(name="flaky-repo")
    db_session.add(repo)
    await db_session.flush()

    db_session.add(
        FlakyReport(
            repo_id=repo.id,
            node_id="tests/test_z.py::test_flaky",
            runs_observed=5,
            inconsistency_count=2,
        )
    )
    db_session.add(
        RiskPrediction(
            repo_id=repo.id,
            commit_sha="b" * 40,
            file_path="src/risky.py",
            predicted_probability=0.73,
        )
    )
    await db_session.commit()

    flaky = (
        await db_session.execute(select(FlakyReport).where(FlakyReport.repo_id == repo.id))
    ).scalar_one()
    assert flaky.runs_observed == 5
    assert flaky.inconsistency_count == 2

    prediction = (
        await db_session.execute(select(RiskPrediction).where(RiskPrediction.repo_id == repo.id))
    ).scalar_one()
    assert prediction.actual_outcome is None  # not yet evaluated — filled in later
    assert 0.0 <= prediction.predicted_probability <= 1.0
