"""Leakage-safe preprocessing and evaluation helpers (NumPy/pandas only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET


class Preprocessor:
    """Median imputation + one-hot encoding + standardisation.

    All statistics (medians, means, standard deviations, categories) are
    learned on the training split only and then applied to any other split.
    """

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        self.medians_ = df[NUMERIC_FEATURES].median()
        filled = df[NUMERIC_FEATURES].fillna(self.medians_)
        self.categories_ = {
            col: sorted(df[col].unique()) for col in CATEGORICAL_FEATURES
        }
        matrix = self._to_matrix(df, filled)
        self.means_ = matrix.mean(axis=0)
        self.stds_ = matrix.std(axis=0)
        self.stds_[self.stds_ == 0] = 1.0
        self.feature_names_ = list(NUMERIC_FEATURES) + [
            f"{col}={cat}"
            for col in CATEGORICAL_FEATURES
            for cat in self.categories_[col]
        ]
        return self

    def _to_matrix(self, df: pd.DataFrame, filled: pd.DataFrame) -> np.ndarray:
        blocks = [filled.to_numpy(dtype=float)]
        for col in CATEGORICAL_FEATURES:
            for cat in self.categories_[col]:
                blocks.append((df[col] == cat).to_numpy(dtype=float).reshape(-1, 1))
        return np.hstack(blocks)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        filled = df[NUMERIC_FEATURES].fillna(self.medians_)
        matrix = self._to_matrix(df, filled)
        return (matrix - self.means_) / self.stds_

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


def stratified_split(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split preserving the class balance."""
    rng = np.random.default_rng(seed)
    test_idx: list[int] = []
    for _, group in df.groupby(TARGET):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        test_idx.extend(idx[: int(round(len(idx) * test_size))].tolist())
    test = df.loc[sorted(test_idx)].reset_index(drop=True)
    train = df.drop(index=test_idx).reset_index(drop=True)
    return train, test


def stratified_folds(y: np.ndarray, n_folds: int = 5, seed: int = 42):
    """Yield (train_idx, val_idx) pairs for stratified cross-validation."""
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    for cls in np.unique(y):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        fold_of[idx] = np.arange(len(idx)) % n_folds
    for fold in range(n_folds):
        val = np.where(fold_of == fold)[0]
        train = np.where(fold_of != fold)[0]
        yield train, val


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic (ties handled by ranks)."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Average ranks for tied scores.
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = ranks[order[i : j + 1]].mean()
        i = j + 1
    pos, neg = y_true == 1, y_true == 0
    return float(
        (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
        / (pos.sum() * neg.sum())
    )


def roc_curve(y_true: np.ndarray, scores: np.ndarray):
    """False/true positive rates across all distinct thresholds."""
    thresholds = np.unique(np.concatenate([[np.inf], scores, [-np.inf]]))[::-1]
    tpr, fpr = [], []
    pos, neg = (y_true == 1).sum(), (y_true == 0).sum()
    for thr in thresholds:
        pred = scores >= thr
        tpr.append(((pred == 1) & (y_true == 1)).sum() / pos)
        fpr.append(((pred == 1) & (y_true == 0)).sum() / neg)
    return np.array(fpr), np.array(tpr)


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Accuracy, balanced accuracy, precision, recall, F1 and ROC AUC."""
    pred = (probs >= 0.5).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "accuracy": (tp + tn) / len(y_true),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc(y_true, probs),
    }
