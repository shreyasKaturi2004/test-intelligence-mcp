"""Persist/load the trained risk model, shared by train_risk_model (writes it) and
predict_pr_risk (Milestone 8, reads it).

joblib rather than pickle directly: it's the standard scikit-learn-recommended
serializer for objects containing large numpy arrays (more efficient than stdlib
pickle for that case), though it uses pickle underneath — same caveat applies:
never load a model file from an untrusted source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingClassifier

from test_intelligence.config import settings


@dataclass
class ModelMetadata:
    trained_at: str
    feature_names: list[str]
    real_sample_count: int
    synthetic_sample_count: int
    metrics: dict[str, float] = field(default_factory=dict)


def save_model(model: GradientBoostingClassifier, metadata: ModelMetadata) -> Path:
    model_path = Path(settings.ti_model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, model_path)
    return model_path


def load_model() -> tuple[GradientBoostingClassifier, ModelMetadata] | None:
    """None if no model has been trained yet — callers (predict_pr_risk) must
    treat that as a normal, expected state ("train_risk_model hasn't run yet"),
    not an error.
    """
    model_path = Path(settings.ti_model_path)
    if not model_path.exists():
        return None
    payload = joblib.load(model_path)
    return payload["model"], payload["metadata"]


def now_iso() -> str:
    return datetime.now(UTC).isoformat()
