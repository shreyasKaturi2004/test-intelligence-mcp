"""Tests for predict_pr_risk_impl: real git diff -> real live feature extraction ->
real (trained-on-synthetic-data, since these tests don't need real predictive
power) model inference -> ranked, persisted predictions.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select

from test_intelligence.db.models import Repository, RiskPrediction
from test_intelligence.db.session import session_scope
from test_intelligence.ml import model_store
from test_intelligence.ml.prediction import predict_pr_risk_impl
from test_intelligence.ml.training import train_risk_model_impl
from test_intelligence.safety import RepoPathNotAllowedError

FIXTURE_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "sample_repo"


@pytest.fixture
def isolated_model_path(tmp_path, monkeypatch):
    model_path = tmp_path / "model.joblib"
    monkeypatch.setattr(model_store.settings, "ti_model_path", str(model_path))
    return model_path


@pytest.fixture
async def cleanup_repos():
    created_repo_ids: list[int] = []
    yield created_repo_ids
    async with session_scope() as session:
        for repo_id in created_repo_ids:
            repo = await session.get(Repository, repo_id)
            if repo is not None:
                await session.delete(repo)  # cascades to risk_predictions


async def test_predict_pr_risk_without_a_trained_model_returns_a_clear_error(
    isolated_model_path,
):
    result = await predict_pr_risk_impl(str(FIXTURE_REPO), base_ref="main")
    assert result["status"] == "error"
    assert result["error"] == "no_trained_model"


async def test_predict_pr_risk_rejects_disallowed_path(isolated_model_path):
    await train_risk_model_impl()
    with pytest.raises(RepoPathNotAllowedError):
        await predict_pr_risk_impl(r"C:\Windows\System32", base_ref="main")


async def test_predict_pr_risk_ranks_changed_files(
    isolated_model_path, git_history_repo, cleanup_repos
):
    repo_dir, commit1_sha, commit2_sha = git_history_repo
    await train_risk_model_impl()

    result = await predict_pr_risk_impl(str(repo_dir), base_ref=commit1_sha)
    cleanup_repos.append(result["repo_id"])

    assert result["status"] == "ok"
    assert result["commit_sha"] == commit2_sha
    assert result["model_real_sample_count"] == 0  # trained on synthetic-only data

    predictions = result["predictions"]
    assert {p["file"] for p in predictions} == {
        "pkg/calculator.py",
        "tests/test_calculator.py",
    }
    for p in predictions:
        assert 0.0 <= p["predicted_risk_probability"] <= 1.0

    # sorted highest risk first
    probabilities = [p["predicted_risk_probability"] for p in predictions]
    assert probabilities == sorted(probabilities, reverse=True)


async def test_predict_pr_risk_persists_predictions_for_later_evaluation(
    isolated_model_path, git_history_repo, cleanup_repos
):
    repo_dir, commit1_sha, commit2_sha = git_history_repo
    await train_risk_model_impl()

    result = await predict_pr_risk_impl(str(repo_dir), base_ref=commit1_sha)
    cleanup_repos.append(result["repo_id"])

    async with session_scope() as session:
        rows = (
            await session.execute(
                select(RiskPrediction).where(RiskPrediction.commit_sha == commit2_sha)
            )
        ).scalars().all()

    assert len(rows) == len(result["predictions"])
    assert all(r.actual_outcome is None for r in rows)  # not yet evaluated


async def test_predict_pr_risk_returns_empty_predictions_for_no_diff(
    isolated_model_path, git_history_repo, cleanup_repos
):
    repo_dir, _commit1_sha, commit2_sha = git_history_repo
    await train_risk_model_impl()

    # diffing HEAD against itself -> no changes
    result = await predict_pr_risk_impl(str(repo_dir), base_ref=commit2_sha)

    assert result["status"] == "ok"
    assert result["predictions"] == []
