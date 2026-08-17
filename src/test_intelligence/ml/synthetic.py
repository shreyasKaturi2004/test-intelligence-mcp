"""Synthetic training data for the cold-start problem.

## The cold-start problem

train_risk_model needs labelled examples: "given these features about a file
change, did a test tied to that file fail afterward?" On day one, this server has
recorded zero real runs — there's no history to learn from, and a fresh
GradientBoostingClassifier trained on nothing is useless.

## Options considered, and why synthetic data was chosen

1. **Replay an open-source repo's real git/CI history** — clone a real project,
   walk its commits, check each one out, install its dependencies at that point in
   history, run its suite, extract real features and real labels. This produces
   the most *realistic* data, but is expensive and fragile to build reliably:
   dependency installation breaks across years of history (deprecated packages,
   Python version drift), full-history checkouts are slow, and it introduces a
   hard external dependency (a specific repo's specific history) that this
   project's own CI would need to reproduce on every run.

2. **Replay this project's own commits** — same idea, smaller scope. Doesn't avoid
   the core cost problem, and this project's own history is short and does not
   represent the breadth of file-change patterns a general-purpose risk model
   should generalize across.

3. **Synthetic data generation (chosen)** — generate feature vectors from
   plausible distributions and derive labels from a deliberately-designed,
   domain-informed generative rule (more churn + more past failures + lower
   coverage + higher complexity -> higher failure probability, plus noise) rather
   than pure randomness. This is fast, fully reproducible, requires no external
   repo, and is enough to exercise the *entire* pipeline end-to-end — feature
   extraction, training, evaluation — honestly.

The honest tradeoff: a model trained purely on synthetic data has learned the
*shape* of a plausible risk relationship, not the real one — its metrics on
synthetic held-out data will look reasonable, but that says nothing about real
predictive power on an actual repository. train_risk_model (see training.py)
blends in real data the moment any exists and honestly flags in its own return
value when the training set is still synthetic-dominated, rather than ever
presenting synthetic-derived metrics as if they were validated on real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from test_intelligence.ml.features import FEATURE_NAMES

DEFAULT_SYNTHETIC_SAMPLES = 500


def generate_synthetic_training_data(
    n_samples: int = DEFAULT_SYNTHETIC_SAMPLES, seed: int = 42
) -> pd.DataFrame:
    """Return a DataFrame with FEATURE_NAMES columns plus a `label` column (0/1)
    and a `source` column fixed to "synthetic" (see training.py, which
    concatenates this with any real examples and reports the split honestly).
    """
    rng = np.random.default_rng(seed)

    lines_added = rng.exponential(scale=20, size=n_samples).round()
    lines_deleted = rng.exponential(scale=10, size=n_samples).round()
    times_changed = rng.poisson(lam=3, size=n_samples)
    past_failures = rng.poisson(lam=0.5 + 0.3 * times_changed, size=n_samples)
    coverage_percent = np.clip(rng.normal(loc=70, scale=20, size=n_samples), 0, 100)
    tests_touching = rng.poisson(lam=2, size=n_samples)
    days_since_modified = rng.exponential(scale=30, size=n_samples)
    distinct_authors = rng.poisson(lam=1.5, size=n_samples) + 1
    file_size_bytes = rng.lognormal(mean=8, sigma=1.2, size=n_samples)
    cyclomatic_complexity = rng.gamma(shape=2, scale=3, size=n_samples)

    # Domain-informed generative rule for the label: standardize each risk factor
    # onto a comparable scale, weight by plausible real-world influence, and pass
    # through a logistic link — this is what makes the relationship *learnable*
    # (as opposed to labelling with a coin flip, which a classifier could never
    # beat chance on, defeating the point of exercising the pipeline).
    def z(x: np.ndarray) -> np.ndarray:
        std = x.std() or 1.0
        return (x - x.mean()) / std

    risk_logit = (
        0.35 * z(lines_added + lines_deleted)
        + 0.45 * z(past_failures)
        + 0.30 * z(times_changed)
        - 0.40 * z(coverage_percent)
        + 0.25 * z(cyclomatic_complexity)
        - 0.15 * z(days_since_modified)
        + rng.normal(scale=0.6, size=n_samples)  # irreducible noise
    )
    probability_of_failure = 1 / (1 + np.exp(-risk_logit))
    label = rng.binomial(1, probability_of_failure)

    frame = pd.DataFrame(
        {
            "lines_added": lines_added,
            "lines_deleted": lines_deleted,
            "times_changed_historically": times_changed,
            "past_failure_count": past_failures,
            "coverage_percent": coverage_percent,
            "tests_touching_file": tests_touching,
            "days_since_last_modified": days_since_modified,
            "distinct_authors": distinct_authors,
            "file_size_bytes": file_size_bytes,
            "cyclomatic_complexity": cyclomatic_complexity,
            "label": label,
            "source": "synthetic",
        }
    )
    assert list(frame.columns[: len(FEATURE_NAMES)]) == FEATURE_NAMES
    return frame
