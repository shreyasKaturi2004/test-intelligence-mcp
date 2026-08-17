"""train_risk_model's implementation: gather real examples (if any exist), blend in
synthetic bootstrap data (see synthetic.py for why), train a GradientBoostingClassifier,
evaluate on a held-out split, and report honestly — including an explicit caveat
whenever the real training set is too small for the metrics to mean anything about
real-world predictive power.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sqlalchemy import select

from test_intelligence.db.models import FileChange, Repository, TestRun
from test_intelligence.db.session import session_scope
from test_intelligence.ml.features import FEATURE_NAMES, extract_file_features
from test_intelligence.ml.model_store import ModelMetadata, now_iso, save_model
from test_intelligence.ml.synthetic import generate_synthetic_training_data

# Below this many *real* examples, metrics are reported but explicitly flagged as
# not meaningful — chosen as a round, conservative number, not derived from any
# statistical test; the honest point is "very few", not a precise threshold.
MIN_REAL_SAMPLES_FOR_RELIABLE_METRICS = 30

# Below this many examples of EITHER class, a stratified train/test split isn't
# possible at all (scikit-learn requires at least 2 per class to stratify).
MIN_SAMPLES_PER_CLASS_FOR_SPLIT = 2


async def _gather_real_examples() -> pd.DataFrame:
    """One row per historical FileChange row (across every repo, matching
    train_risk_model's no-repo_path signature), features extracted as-of that
    run's own timestamp/commit — never the file's current state — and labelled by
    the tests_failed_after flag record_test_run already computed at record time.
    """
    async with session_scope() as session:
        rows = (
            await session.execute(
                select(FileChange, TestRun, Repository)
                .join(TestRun, FileChange.run_id == TestRun.id)
                .join(Repository, TestRun.repo_id == Repository.id)
            )
        ).all()

        records: list[dict[str, Any]] = []
        for file_change, run, repo in rows:
            if repo.path is None:
                continue
            features = await extract_file_features(
                session,
                repo_id=repo.id,
                repo_path=Path(repo.path),
                file_path=file_change.file_path,
                lines_added=file_change.lines_added,
                lines_deleted=file_change.lines_deleted,
                as_of=run.started_at,
                commit_sha=run.commit_sha,
                coverage_percent=None,  # not knowable historically — see features.py
            )
            record = dict(zip(FEATURE_NAMES, features.to_vector(), strict=True))
            record["label"] = int(file_change.tests_failed_after)
            record["source"] = "real"
            records.append(record)

    if not records:
        return pd.DataFrame(columns=[*FEATURE_NAMES, "label", "source"])
    return pd.DataFrame.from_records(records)


async def train_risk_model_impl() -> dict[str, Any]:
    real_df = await _gather_real_examples()
    synthetic_df = generate_synthetic_training_data()
    real_count = len(real_df)
    synthetic_count = len(synthetic_df)

    combined = pd.concat([real_df, synthetic_df], ignore_index=True)
    features = combined[FEATURE_NAMES]
    labels = combined["label"].astype(int)

    class_counts = labels.value_counts()
    if len(class_counts) < 2 or class_counts.min() < MIN_SAMPLES_PER_CLASS_FOR_SPLIT:
        return {
            "status": "error",
            "error": "insufficient_class_diversity",
            "message": (
                "Training data doesn't contain at least 2 examples of both "
                "outcomes (a test failed after the change / it didn't) to train "
                "and evaluate a classifier."
            ),
            "real_sample_count": real_count,
            "synthetic_sample_count": synthetic_count,
        }

    features_train, features_test, labels_train, labels_test = train_test_split(
        features, labels, test_size=0.25, random_state=42, stratify=labels
    )

    model = GradientBoostingClassifier(random_state=42)
    model.fit(features_train, labels_train)
    predictions = model.predict(features_test)

    metrics = {
        "accuracy": round(float(accuracy_score(labels_test, predictions)), 4),
        "precision": round(
            float(precision_score(labels_test, predictions, zero_division=0)), 4
        ),
        "recall": round(float(recall_score(labels_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(labels_test, predictions, zero_division=0)), 4),
    }

    metadata = ModelMetadata(
        trained_at=now_iso(),
        feature_names=FEATURE_NAMES,
        real_sample_count=real_count,
        synthetic_sample_count=synthetic_count,
        metrics=metrics,
    )
    model_path = save_model(model, metadata)

    result: dict[str, Any] = {
        "status": "ok",
        "model_path": str(model_path),
        "real_sample_count": real_count,
        "synthetic_sample_count": synthetic_count,
        "total_sample_count": real_count + synthetic_count,
        "test_set_size": len(labels_test),
        "metrics": metrics,
    }

    if real_count < MIN_REAL_SAMPLES_FOR_RELIABLE_METRICS:
        result["caveat"] = (
            f"Only {real_count} real training example(s) recorded so far (via "
            "record_test_run) — this training run is dominated by synthetic, "
            "artificially-generated bootstrap data (see ml/synthetic.py for why "
            "and how it's generated). These metrics describe how well the model "
            "fits that synthetic relationship, NOT real predictive power on an "
            "actual repository. Keep calling record_test_run on real repos, then "
            "retrain, before trusting these numbers for anything beyond "
            "confirming the training pipeline itself works."
        )

    return result
