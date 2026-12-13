"""Classifiers implemented from scratch with NumPy.

scikit-learn is intentionally not required: implementing logistic
regression, k-NN, Gaussian naive Bayes and a small random forest by hand
keeps the dependency list tiny and shows the mechanics behind each method.
Every model exposes the same ``fit`` / ``predict_proba`` interface, where
``predict_proba`` returns the estimated probability of class 1.
"""

from __future__ import annotations

import numpy as np


class LogisticRegressionGD:
    """Binary logistic regression trained with full-batch gradient descent."""

    def __init__(self, learning_rate: float = 0.1, epochs: int = 1_000,
                 l2: float = 0.01):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionGD":
        n, d = X.shape
        self.weights_ = np.zeros(d)
        self.bias_ = 0.0
        for _ in range(self.epochs):
            p = self._sigmoid(X @ self.weights_ + self.bias_)
            error = p - y
            grad_w = X.T @ error / n + self.l2 * self.weights_
            grad_b = error.mean()
            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b
        return self

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._sigmoid(X @ self.weights_ + self.bias_)


class KNearestNeighbours:
    """k-NN classifier; probability = share of positive neighbours."""

    def __init__(self, k: int = 15):
        self.k = k

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNearestNeighbours":
        self.X_train_ = X
        self.y_train_ = y
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # Squared Euclidean distances via the ||a-b||^2 identity.
        sq = (
            (X ** 2).sum(axis=1, keepdims=True)
            - 2 * X @ self.X_train_.T
            + (self.X_train_ ** 2).sum(axis=1)
        )
        neighbours = np.argpartition(sq, self.k, axis=1)[:, : self.k]
        return self.y_train_[neighbours].mean(axis=1)


class GaussianNaiveBayes:
    """Gaussian naive Bayes with per-class mean/variance per feature."""

    def __init__(self, var_smoothing: float = 1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        self.classes_ = np.unique(y)
        self.means_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        self.vars_ = np.array(
            [X[y == c].var(axis=0) + self.var_smoothing for c in self.classes_]
        )
        self.priors_ = np.array([(y == c).mean() for c in self.classes_])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_likelihood = []
        for i in range(len(self.classes_)):
            var, mean = self.vars_[i], self.means_[i]
            ll = -0.5 * np.sum(
                np.log(2 * np.pi * var) + (X - mean) ** 2 / var, axis=1
            )
            log_likelihood.append(ll + np.log(self.priors_[i]))
        log_likelihood = np.array(log_likelihood).T
        log_likelihood -= log_likelihood.max(axis=1, keepdims=True)
        probs = np.exp(log_likelihood)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs[:, 1]


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "probability")

    def __init__(self, probability: float):
        self.feature = -1
        self.threshold = 0.0
        self.left = None
        self.right = None
        self.probability = probability


class DecisionTree:
    """Small CART tree (Gini impurity, quantile candidate thresholds)."""

    def __init__(self, max_depth: int = 7, min_samples_leaf: int = 5,
                 max_features: int | None = None, seed: int = 0):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTree":
        self.rng_ = np.random.default_rng(self.seed)
        self.root_ = self._build(X, y, depth=0)
        return self

    def _best_split(self, X, y):
        n, d = X.shape
        n_features = self.max_features or d
        features = self.rng_.choice(d, size=min(n_features, d), replace=False)
        total_pos = y.sum()
        best = (np.inf, -1, 0.0)  # weighted impurity, feature, threshold

        for feature in features:
            order = np.argsort(X[:, feature])
            x_sorted, y_sorted = X[order, feature], y[order]
            # Candidate split positions: 15 quantiles of the sorted feature.
            positions = np.unique(
                np.linspace(self.min_samples_leaf,
                            n - self.min_samples_leaf, 15).astype(int)
            )
            cumulative_pos = np.cumsum(y_sorted)
            for pos in positions:
                if x_sorted[pos - 1] == x_sorted[pos]:
                    continue
                left_pos, right_pos = cumulative_pos[pos - 1], total_pos - cumulative_pos[pos - 1]
                left_n, right_n = pos, n - pos
                p_left, p_right = left_pos / left_n, right_pos / right_n
                impurity = (
                    left_n * p_left * (1 - p_left)
                    + right_n * p_right * (1 - p_right)
                ) / n
                if impurity < best[0]:
                    threshold = (x_sorted[pos - 1] + x_sorted[pos]) / 2
                    best = (impurity, feature, threshold)
        return best

    def _build(self, X, y, depth) -> _Node:
        node = _Node(probability=float(y.mean()))
        if (
            depth >= self.max_depth
            or len(y) < 2 * self.min_samples_leaf
            or y.min() == y.max()
        ):
            return node
        _, feature, threshold = self._best_split(X, y)
        if feature == -1:
            return node
        left_mask = X[:, feature] <= threshold
        if left_mask.sum() < self.min_samples_leaf or (~left_mask).sum() < self.min_samples_leaf:
            return node
        node.feature, node.threshold = feature, threshold
        node.left = self._build(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build(X[~left_mask], y[~left_mask], depth + 1)
        return node

    def _predict_one(self, node: _Node, row: np.ndarray) -> float:
        while node.feature != -1:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.probability

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_one(self.root_, row) for row in X])


class RandomForest:
    """Bagged decision trees with per-split feature subsampling."""

    def __init__(self, n_trees: int = 60, max_depth: int = 7,
                 min_samples_leaf: int = 5, seed: int = 42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForest":
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        max_features = max(1, int(np.sqrt(d)))
        self.trees_ = []
        for i in range(self.n_trees):
            indices = rng.integers(0, n, n)  # bootstrap sample
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_features,
                seed=int(rng.integers(0, 2**31 - 1)),
            ).fit(X[indices], y[indices])
            self.trees_.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.mean([tree.predict_proba(X) for tree in self.trees_], axis=0)
