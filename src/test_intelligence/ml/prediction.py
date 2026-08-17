"""predict_pr_risk's implementation: diff base_ref..HEAD, extract *live* features
for each changed file (see features.py's docstring for the historical/live split),
score them with the trained model, rank, and persist for later evaluation.

Persisting each prediction to risk_predictions (with actual_outcome left NULL) is
what would let a future tool honestly evaluate the model against reality — did the
files it flagged as risky actually break? — rather than only ever reporting
training-set metrics. Nothing in this milestone reads that column back yet; it's
there so the data exists to do that evaluation later without a schema change.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from test_intelligence.db.models import RiskPrediction
from test_intelligence.db.queries import get_or_create_repository
from test_intelligence.db.session import session_scope
from test_intelligence.git.diff import get_file_diff_stats
from test_intelligence.git.repo_info import get_git_info
from test_intelligence.ml.features import FEATURE_NAMES, extract_file_features
from test_intelligence.ml.model_store import load_model
from test_intelligence.runners.coverage_runner import analyze_coverage_impl
from test_intelligence.safety import validate_repo_path


async def _live_coverage_by_file(repo_path: Path) -> dict[str, float]:
    """Best-effort: {file_path: coverage_percent} for the repo's current state.

    Coverage is a "nice to have" feature, not a hard requirement — a target repo
    without pytest-cov installed, or one whose suite doesn't even collect, still
    gets a prediction; those files just fall back to the "unknown" sentinel in
    features.py rather than blocking the whole tool.
    """
    report = await analyze_coverage_impl(str(repo_path))
    if report.get("status") != "ok":
        return {}
    return {f["file"]: f["coverage_percent"] for f in report.get("files", [])}


async def predict_pr_risk_impl(repo_path: str, base_ref: str) -> dict[str, Any]:
    resolved_repo = validate_repo_path(repo_path)

    model_and_metadata = load_model()
    if model_and_metadata is None:
        return {
            "status": "error",
            "error": "no_trained_model",
            "message": "No trained model found — call train_risk_model at least once before predict_pr_risk.",
        }
    model, metadata = model_and_metadata

    diff_stats = await get_file_diff_stats(resolved_repo, from_ref=base_ref, to_ref="HEAD")
    if not diff_stats:
        return {
            "status": "ok",
            "base_ref": base_ref,
            "message": (
                f"No file differences found between '{base_ref}' and HEAD — either "
                "nothing changed, base_ref doesn't exist, or this isn't a git repo."
            ),
            "predictions": [],
        }

    commit_sha, _branch = await get_git_info(resolved_repo)
    coverage_by_file = await _live_coverage_by_file(resolved_repo)

    async with session_scope() as session:
        repo = await get_or_create_repository(session, resolved_repo)

        predictions = []
        for diff in diff_stats:
            features = await extract_file_features(
                session,
                repo_id=repo.id,
                repo_path=resolved_repo,
                file_path=diff.file_path,
                lines_added=diff.lines_added,
                lines_deleted=diff.lines_deleted,
                as_of=None,  # live: current working tree state
                commit_sha=None,  # live: read from disk, not a historical git show
                coverage_percent=coverage_by_file.get(diff.file_path),
            )
            # Predict from a DataFrame with the same column names/order used at
            # training time (see training.py) — a bare array works too, but
            # triggers sklearn's "X does not have valid feature names" warning and
            # relies on positional-order matching that a future refactor could
            # silently break.
            feature_row = pd.DataFrame([features.to_vector()], columns=FEATURE_NAMES)
            probability = float(model.predict_proba(feature_row)[0][1])
            predictions.append(
                {
                    "file": diff.file_path,
                    "predicted_risk_probability": round(probability, 4),
                    "lines_added": diff.lines_added,
                    "lines_deleted": diff.lines_deleted,
                }
            )

        predictions.sort(key=lambda p: p["predicted_risk_probability"], reverse=True)

        if commit_sha is not None:
            session.add_all(
                [
                    RiskPrediction(
                        repo_id=repo.id,
                        commit_sha=commit_sha,
                        file_path=p["file"],
                        predicted_probability=p["predicted_risk_probability"],
                    )
                    for p in predictions
                ]
            )

        return {
            "status": "ok",
            "repo_id": repo.id,
            "base_ref": base_ref,
            "commit_sha": commit_sha,
            "model_trained_at": metadata.trained_at,
            "model_real_sample_count": metadata.real_sample_count,
            "predictions": predictions,
        }
