"""Tests for train_risk_model_impl: the full pipeline (real DB examples, if any,
blended with synthetic bootstrap data -> train -> evaluate -> persist -> honest
report). Uses the real database and a real trained model file, not mocks.
"""

from __future__ import annotations

import pytest

from test_intelligence.db.models import Repository
from test_intelligence.db.session import session_scope
from test_intelligence.ml import model_store
from test_intelligence.ml.training import (
    MIN_REAL_SAMPLES_FOR_RELIABLE_METRICS,
    train_risk_model_impl,
)
from test_intelligence.runners.record_run import record_test_run_impl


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
                await session.delete(repo)  # cascades to test_runs/test_results/file_changes


async def test_train_risk_model_trains_on_synthetic_data_and_flags_small_real_set(
    isolated_model_path,
):
    result = await train_risk_model_impl()

    assert result["status"] == "ok"
    assert result["synthetic_sample_count"] > 0
    # Not asserting real_sample_count == 0 here — only that it's well below the
    # reliability threshold, which holds regardless of what other tests in this
    # session may or may not have left behind (each cleans up via cleanup_repos,
    # but this test shouldn't be coupled to that being perfect).
    assert result["real_sample_count"] < MIN_REAL_SAMPLES_FOR_RELIABLE_METRICS
    assert "caveat" in result

    assert set(result["metrics"]) == {"accuracy", "precision", "recall", "f1"}
    for value in result["metrics"].values():
        assert 0.0 <= value <= 1.0


async def test_train_risk_model_persists_a_loadable_model(isolated_model_path):
    result = await train_risk_model_impl()
    assert result["status"] == "ok"

    loaded = model_store.load_model()
    assert loaded is not None
    _model, metadata = loaded
    assert metadata.real_sample_count == result["real_sample_count"]
    assert metadata.metrics == result["metrics"]


async def test_train_risk_model_incorporates_real_examples_from_record_test_run(
    isolated_model_path, git_history_repo, cleanup_repos
):
    repo_dir, _commit1_sha, _commit2_sha = git_history_repo

    record_result = await record_test_run_impl(str(repo_dir))
    cleanup_repos.append(record_result["repo_id"])
    assert record_result["status"] == "ok"
    assert record_result["files_changed"] >= 1  # a real diff exists between the two commits

    result = await train_risk_model_impl()

    assert result["status"] == "ok"
    assert result["real_sample_count"] >= record_result["files_changed"]
    # One real run's worth of examples is nowhere near 30 -> the caveat must still
    # be present, not silently dropped just because real_sample_count > 0.
    assert "caveat" in result
