"""Minimal tests (standard-library unittest, no pytest required).

Run from the repository root with:

    python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import TARGET, generate_synthetic_students
from src.models import GaussianNaiveBayes, LogisticRegressionGD, RandomForest
from src.preprocessing import (
    Preprocessor,
    classification_metrics,
    roc_auc,
    stratified_split,
)


class TestSyntheticData(unittest.TestCase):
    def test_deterministic_and_shaped(self):
        a = generate_synthetic_students(n_samples=200, seed=7)
        b = generate_synthetic_students(n_samples=200, seed=7)
        self.assertEqual(a.shape, (200, 11))
        self.assertTrue(a.equals(b))

    def test_target_is_binary_and_balanced_enough(self):
        df = generate_synthetic_students()
        self.assertEqual(set(df[TARGET].unique()), {0, 1})
        self.assertTrue(0.4 < df[TARGET].mean() < 0.85)


class TestPreprocessing(unittest.TestCase):
    def test_split_is_stratified_and_disjoint(self):
        df = generate_synthetic_students()
        train, test = stratified_split(df, test_size=0.2, seed=42)
        self.assertEqual(len(train) + len(test), len(df))
        self.assertAlmostEqual(
            train[TARGET].mean(), test[TARGET].mean(), delta=0.03
        )

    def test_transform_has_no_nans(self):
        df = generate_synthetic_students()
        train, test = stratified_split(df)
        pre = Preprocessor()
        X_train = pre.fit_transform(train)
        X_test = pre.transform(test)
        self.assertFalse(np.isnan(X_train).any())
        self.assertFalse(np.isnan(X_test).any())
        self.assertEqual(X_train.shape[1], X_test.shape[1])


class TestModelsAndMetrics(unittest.TestCase):
    def test_models_output_valid_probabilities(self):
        df = generate_synthetic_students(n_samples=400)
        train, test = stratified_split(df)
        pre = Preprocessor()
        X_train, X_test = pre.fit_transform(train), pre.transform(test)
        y_train = train[TARGET].to_numpy()
        for model in [
            LogisticRegressionGD(epochs=200),
            GaussianNaiveBayes(),
            RandomForest(n_trees=10),
        ]:
            probs = model.fit(X_train, y_train).predict_proba(X_test)
            self.assertEqual(probs.shape, (len(test),))
            self.assertTrue(((probs >= 0) & (probs <= 1)).all())

    def test_roc_auc_perfect_and_chance(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)

    def test_metrics_keys(self):
        metrics = classification_metrics(
            np.array([0, 1, 1, 0]), np.array([0.2, 0.9, 0.6, 0.4])
        )
        self.assertEqual(
            set(metrics),
            {"accuracy", "balanced_accuracy", "precision", "recall",
             "f1", "roc_auc"},
        )


if __name__ == "__main__":
    unittest.main()
