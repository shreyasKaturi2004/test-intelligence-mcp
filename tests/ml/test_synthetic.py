"""Tests for the synthetic bootstrap training data generator (see synthetic.py's
module docstring for why synthetic data was chosen for the cold-start problem).
"""

from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from test_intelligence.ml.features import FEATURE_NAMES
from test_intelligence.ml.synthetic import generate_synthetic_training_data


def test_generated_data_has_expected_shape_and_columns():
    df = generate_synthetic_training_data(n_samples=200)
    assert len(df) == 200
    assert list(df.columns) == [*FEATURE_NAMES, "label", "source"]
    assert set(df["source"]) == {"synthetic"}
    assert set(df["label"].unique()) <= {0, 1}


def test_generation_is_reproducible_given_the_same_seed():
    first = generate_synthetic_training_data(n_samples=100, seed=7)
    second = generate_synthetic_training_data(n_samples=100, seed=7)
    assert first.equals(second)


def test_different_seeds_produce_different_data():
    first = generate_synthetic_training_data(n_samples=100, seed=1)
    second = generate_synthetic_training_data(n_samples=100, seed=2)
    assert not first.equals(second)


def test_both_classes_are_represented():
    df = generate_synthetic_training_data(n_samples=500)
    counts = df["label"].value_counts()
    assert counts.get(0, 0) > 50
    assert counts.get(1, 0) > 50


def test_the_generative_relationship_is_actually_learnable():
    """The whole point of hand-designing the generative rule (rather than a coin
    flip) is that a classifier trained on it should do meaningfully better than
    random guessing — this is what makes it useful for exercising the training
    pipeline honestly. AUC 0.5 would mean the "signal" is indistinguishable from
    noise, which would make the entire bootstrap strategy pointless.
    """
    df = generate_synthetic_training_data(n_samples=1000, seed=123)
    features = df[FEATURE_NAMES]
    labels = df["label"]

    features_train, features_test, labels_train, labels_test = train_test_split(
        features, labels, test_size=0.25, random_state=42, stratify=labels
    )
    model = GradientBoostingClassifier(random_state=42)
    model.fit(features_train, labels_train)
    probabilities = model.predict_proba(features_test)[:, 1]

    auc = roc_auc_score(labels_test, probabilities)
    assert auc > 0.6
