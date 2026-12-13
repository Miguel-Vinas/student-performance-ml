"""Deterministic synthetic data generation.

The dataset is entirely synthetic: it is simulated from the assumptions
documented below and in the README. It does not describe real students and
must not be used to draw conclusions about real academic performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
N_SAMPLES = 2_000

NUMERIC_FEATURES = [
    "previous_grade",
    "study_hours_week",
    "attendance_rate",
    "sleep_hours",
    "assignments_completed_rate",
    "part_time_hours_week",
    "commute_minutes",
    "tutoring",
    "internet_access",
]
CATEGORICAL_FEATURES = ["study_mode"]
TARGET = "passed"


def generate_synthetic_students(
    n_samples: int = N_SAMPLES, seed: int = SEED
) -> pd.DataFrame:
    """Generate a synthetic student-performance dataset.

    The outcome is sampled from a logistic model whose coefficients encode
    plausible, hand-chosen effects (previous grade, study time, attendance,
    etc.) plus unobserved noise, so no classifier can reach perfect accuracy.
    A small share of missing values is injected into two columns on purpose,
    to exercise the imputation step of the pipeline.
    """
    rng = np.random.default_rng(seed)
    n = n_samples

    previous_grade = np.clip(rng.normal(6.5, 1.5, n), 0, 10)
    study_hours = np.clip(rng.normal(12, 5, n), 0, 35)
    attendance = np.clip(rng.normal(0.82, 0.12, n), 0.2, 1.0)
    sleep_hours = np.clip(rng.normal(7.0, 1.0, n), 3.5, 10)
    # Assignment completion correlates with attendance, plus its own noise.
    assignments = np.clip(
        0.25 + 0.7 * attendance + rng.normal(0, 0.12, n), 0, 1
    )
    has_job = rng.random(n) < 0.4
    part_time = np.where(has_job, np.clip(rng.normal(12, 5, n), 2, 30), 0.0)
    commute = np.clip(rng.normal(35, 20, n), 0, 120)
    tutoring = (rng.random(n) < 0.25).astype(int)
    internet = (rng.random(n) < 0.92).astype(int)
    study_mode = rng.choice(
        ["solo", "group", "mixed"], size=n, p=[0.45, 0.25, 0.30]
    )
    mode_effect = np.select(
        [study_mode == "group", study_mode == "mixed"], [0.15, 0.25], default=0.0
    )

    # Unobserved factors (motivation, health, exam-day luck, ...) cap how
    # well any model can possibly do on these features.
    unobserved = rng.normal(0, 0.8, n)

    logit = (
        0.15
        + 0.55 * (previous_grade - 6.5)
        + 0.09 * (study_hours - 12)
        + 3.0 * (attendance - 0.82)
        + 0.25 * (sleep_hours - 7.0)
        + 1.8 * (assignments - 0.82)
        - 0.04 * part_time
        - 0.008 * (commute - 35)
        + 0.5 * tutoring
        + 0.4 * internet
        + mode_effect
        + unobserved
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    passed = (rng.random(n) < probability).astype(int)

    df = pd.DataFrame(
        {
            "previous_grade": previous_grade.round(2),
            "study_hours_week": study_hours.round(1),
            "attendance_rate": attendance.round(3),
            "sleep_hours": sleep_hours.round(2),
            "assignments_completed_rate": assignments.round(3),
            "part_time_hours_week": part_time.round(1),
            "commute_minutes": commute.round(0),
            "tutoring": tutoring,
            "internet_access": internet,
            "study_mode": study_mode,
            TARGET: passed,
        }
    )

    # Inject ~3% missing values (MCAR) into two columns.
    for column in ["sleep_hours", "commute_minutes"]:
        mask = rng.random(n) < 0.03
        df.loc[mask, column] = np.nan

    return df
