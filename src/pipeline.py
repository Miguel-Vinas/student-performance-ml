"""End-to-end pipeline: synthetic data -> EDA -> CV comparison -> test metrics.

Run from the repository root with:

    python3 run_pipeline.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import NUMERIC_FEATURES, TARGET, generate_synthetic_students
from .models import (
    GaussianNaiveBayes,
    KNearestNeighbours,
    LogisticRegressionGD,
    RandomForest,
)
from .preprocessing import (
    Preprocessor,
    classification_metrics,
    roc_curve,
    stratified_folds,
    stratified_split,
)

ROOT = Path(__file__).resolve().parent.parent
SEED = 42

MODELS = {
    "Logistic regression": lambda: LogisticRegressionGD(),
    "k-NN (k=15)": lambda: KNearestNeighbours(k=15),
    "Gaussian naive Bayes": lambda: GaussianNaiveBayes(),
    "Random forest (60 trees)": lambda: RandomForest(seed=SEED),
}


def eda(df: pd.DataFrame) -> pd.DataFrame:
    """Basic exploratory summary, saved to results/eda_summary.csv."""
    summary = df[NUMERIC_FEATURES].describe().T[
        ["mean", "std", "min", "50%", "max"]
    ].rename(columns={"50%": "median"})
    summary["missing"] = df[NUMERIC_FEATURES].isna().sum()
    summary["corr_with_passed"] = [
        df[col].corr(df[TARGET]) for col in NUMERIC_FEATURES
    ]
    return summary.round(3)


def cross_validate(X: np.ndarray, y: np.ndarray) -> dict[str, dict]:
    """5-fold stratified CV on the training set for every model."""
    results = {}
    for name, make_model in MODELS.items():
        fold_metrics = []
        for train_idx, val_idx in stratified_folds(y, n_folds=5, seed=SEED):
            model = make_model().fit(X[train_idx], y[train_idx])
            probs = model.predict_proba(X[val_idx])
            fold_metrics.append(classification_metrics(y[val_idx], probs))
        results[name] = {
            metric: float(np.mean([m[metric] for m in fold_metrics]))
            for metric in fold_metrics[0]
        }
        results[name]["roc_auc_std"] = float(
            np.std([m["roc_auc"] for m in fold_metrics])
        )
    return results


def make_figures(df, y_test, test_probs, metrics_df) -> None:
    figures = ROOT / "results" / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    # 1. Feature distributions by outcome.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, col, label in [
        (axes[0], "study_hours_week", "Study hours / week"),
        (axes[1], "attendance_rate", "Attendance rate"),
    ]:
        for cls, name in [(0, "Failed"), (1, "Passed")]:
            ax.hist(df.loc[df[TARGET] == cls, col], bins=25, alpha=0.6,
                    label=name)
        ax.set_xlabel(label)
        ax.set_ylabel("Students (synthetic)")
        ax.legend()
    fig.suptitle("Synthetic feature distributions by outcome")
    fig.tight_layout()
    fig.savefig(figures / "feature_distributions.png", dpi=150)
    plt.close(fig)

    # 2. ROC curves on the held-out test set.
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, probs in test_probs.items():
        fpr, tpr = roc_curve(y_test, probs)
        auc = metrics_df.loc[name, "test_roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves — held-out test set (synthetic data)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "roc_curves.png", dpi=150)
    plt.close(fig)

    # 3. CV vs test ROC AUC per model.
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(metrics_df))
    ax.bar(x - 0.2, metrics_df["cv_roc_auc"], width=0.4,
           yerr=metrics_df["cv_roc_auc_std"], capsize=4,
           label="5-fold CV (train)")
    ax.bar(x + 0.2, metrics_df["test_roc_auc"], width=0.4,
           label="Held-out test")
    ax.set_xticks(x, metrics_df.index, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("ROC AUC")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Model comparison — ROC AUC (synthetic data)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "model_comparison.png", dpi=150)
    plt.close(fig)


def main() -> pd.DataFrame:
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    print("1/5 Generating synthetic dataset (seed=42, n=2000) ...")
    df = generate_synthetic_students()
    df.to_csv(ROOT / "data" / "synthetic_students.csv", index=False)
    print(f"    pass rate: {df[TARGET].mean():.1%}, "
          f"missing values: {int(df.isna().sum().sum())}")

    print("2/5 Exploratory data analysis ...")
    summary = eda(df)
    summary.to_csv(ROOT / "results" / "eda_summary.csv")
    print(summary.to_string())

    print("3/5 Stratified 80/20 split + preprocessing (fit on train only) ...")
    train, test = stratified_split(df, test_size=0.2, seed=SEED)
    preprocessor = Preprocessor()
    X_train = preprocessor.fit_transform(train)
    X_test = preprocessor.transform(test)
    y_train = train[TARGET].to_numpy()
    y_test = test[TARGET].to_numpy()
    print(f"    train={len(train)}, test={len(test)}, "
          f"features after encoding={X_train.shape[1]}")

    print("4/5 5-fold cross-validation on the training set ...")
    cv_results = cross_validate(X_train, y_train)

    print("5/5 Final fit on full training set + held-out test evaluation ...")
    rows, test_probs = {}, {}
    for name, make_model in MODELS.items():
        model = make_model().fit(X_train, y_train)
        probs = model.predict_proba(X_test)
        test_probs[name] = probs
        test_metrics = classification_metrics(y_test, probs)
        rows[name] = {
            **{f"cv_{k}": v for k, v in cv_results[name].items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        }

    metrics_df = pd.DataFrame(rows).T.round(4)
    metrics_df.index.name = "model"
    metrics_df.to_csv(ROOT / "results" / "metrics.csv")
    make_figures(df, y_test, test_probs, metrics_df)

    print("\nResults (synthetic data — see README for limitations):")
    print(metrics_df[["cv_roc_auc", "cv_roc_auc_std", "test_accuracy",
                      "test_f1", "test_roc_auc"]].to_string())
    print("\nSaved: data/synthetic_students.csv, results/eda_summary.csv, "
          "results/metrics.csv, results/figures/*.png")
    return metrics_df


if __name__ == "__main__":
    main()
