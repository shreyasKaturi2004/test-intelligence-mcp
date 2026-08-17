"""Tests for saving/loading the trained model — round-trips through the real
filesystem (joblib), not mocked, since a subtly broken serialization is exactly the
kind of bug that only shows up when you actually reload the file.
"""

from __future__ import annotations

import os

import pytest
from sklearn.ensemble import GradientBoostingClassifier

from test_intelligence.ml import model_store
from test_intelligence.ml.model_store import ModelMetadata, load_model, save_model
from test_intelligence.ml.synthetic import generate_synthetic_training_data


@pytest.fixture
def isolated_model_path(tmp_path, monkeypatch):
    model_path = tmp_path / "model.joblib"
    monkeypatch.setattr(model_store.settings, "ti_model_path", str(model_path))
    return model_path


def test_load_model_returns_none_when_nothing_has_been_trained_yet(isolated_model_path):
    assert load_model() is None


def test_save_then_load_round_trips_a_real_model(isolated_model_path):
    df = generate_synthetic_training_data(n_samples=50)
    from test_intelligence.ml.features import FEATURE_NAMES

    model = GradientBoostingClassifier(random_state=42)
    model.fit(df[FEATURE_NAMES], df["label"])

    metadata = ModelMetadata(
        trained_at="2024-01-01T00:00:00+00:00",
        feature_names=FEATURE_NAMES,
        real_sample_count=0,
        synthetic_sample_count=50,
        metrics={"accuracy": 0.6},
    )
    saved_path = save_model(model, metadata)
    assert os.path.exists(saved_path)

    loaded = load_model()
    assert loaded is not None
    loaded_model, loaded_metadata = loaded

    assert loaded_metadata.real_sample_count == 0
    assert loaded_metadata.synthetic_sample_count == 50
    assert loaded_metadata.metrics == {"accuracy": 0.6}

    # the reloaded model must actually still work, not just deserialize
    predictions = loaded_model.predict(df[FEATURE_NAMES])
    assert len(predictions) == len(df)
