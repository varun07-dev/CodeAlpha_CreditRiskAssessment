"""Dataset loading, data quality inspection, and leakage-free group-aware splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    BILL_COLUMNS,
    DATA_PATH,
    PAY_AMT_COLUMNS,
    PAY_STATUS_COLUMNS,
    RANDOM_STATE,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEST_N_SPLITS,
)


def load_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the credit default dataset and verify required columns and target values."""
    df = pd.read_csv(path)
    expected_cols = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    if "ID" in df.columns:
        raise ValueError("Dataset must not include raw 'ID' column as a feature.")

    unique_targets = set(df[TARGET_COLUMN].dropna().unique().tolist())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Unexpected target values in {TARGET_COLUMN}: {unique_targets}")

    return df[expected_cols].copy()


def get_feature_group_ids(X: pd.DataFrame) -> np.ndarray:
    """Assign a deterministic group ID to every unique 23-feature signature."""
    hashes = pd.util.hash_pandas_object(X[RAW_FEATURE_COLUMNS], index=False)
    group_ids, _ = pd.factorize(hashes, sort=False)
    return group_ids


def split_train_test_grouped(
    df: pd.DataFrame,
    n_splits: int = TEST_N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, np.ndarray]:
    """Create a stratified, group-aware train/test split with zero feature-signature leakage.

    All 30,000 observations are preserved while ensuring identical 23-feature profiles
    never span across the training and test boundary.
    """
    X = df[RAW_FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    groups = get_feature_group_ids(X)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(X, y, groups=groups))

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()
    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()
    train_groups = groups[train_idx]

    return X_train, X_test, y_train, y_test, train_groups


def summarize_dataset(df: pd.DataFrame) -> Dict:
    """Compute verified dataset statistics, duplicate diagnostics, and class distributions."""
    X = df[RAW_FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    grouped = df.groupby(RAW_FEATURE_COLUMNS, dropna=False)
    dup_groups = [grp for _, grp in grouped if len(grp) > 1]
    conflict_groups = [grp for grp in dup_groups if grp[TARGET_COLUMN].nunique() > 1]
    consistent_groups = [grp for grp in dup_groups if grp[TARGET_COLUMN].nunique() == 1]

    n_rows = int(len(df))
    n_defaults = int((y == 1).sum())
    n_non_defaults = int((y == 0).sum())

    pay0_rates = (
        df.groupby("PAY_0")[TARGET_COLUMN]
        .agg(count="count", defaults="sum", default_rate="mean")
        .reset_index()
        .to_dict(orient="records")
    )

    edu_counts = {int(k): int(v) for k, v in df["EDUCATION"].value_counts().sort_index().items()}
    mar_counts = {int(k): int(v) for k, v in df["MARRIAGE"].value_counts().sort_index().items()}
    sex_counts = {int(k): int(v) for k, v in df["SEX"].value_counts().sort_index().items()}

    return {
        "n_rows": n_rows,
        "n_features": int(len(RAW_FEATURE_COLUMNS)),
        "n_columns": int(df.shape[1]),
        "missing_values_total": int(df.isnull().sum().sum()),
        "target_counts": {"0": n_non_defaults, "1": n_defaults},
        "target_rates": {
            "0": float(n_non_defaults / n_rows),
            "1": float(n_defaults / n_rows),
        },
        "exact_full_duplicates": int(df.duplicated().sum()),
        "unique_feature_profiles": int(len(grouped)),
        "feature_duplicate_groups": int(len(dup_groups)),
        "feature_duplicate_excess_rows": int(sum(len(g) - 1 for g in dup_groups)),
        "feature_duplicate_total_rows": int(sum(len(g) for g in dup_groups)),
        "consistent_duplicate_groups": int(len(consistent_groups)),
        "conflicting_duplicate_groups": int(len(conflict_groups)),
        "conflicting_duplicate_rows": int(sum(len(g) for g in conflict_groups)),
        "sex_counts": sex_counts,
        "education_counts": edu_counts,
        "marriage_counts": mar_counts,
        "negative_bill_counts": {c: int((df[c] < 0).sum()) for c in BILL_COLUMNS},
        "over_limit_bill1_count": int((df["BILL_AMT1"] > df["LIMIT_BAL"]).sum()),
        "limit_bal_stats": {
            "min": float(df["LIMIT_BAL"].min()),
            "median": float(df["LIMIT_BAL"].median()),
            "mean": float(df["LIMIT_BAL"].mean()),
            "max": float(df["LIMIT_BAL"].max()),
        },
        "age_stats": {
            "min": int(df["AGE"].min()),
            "median": float(df["AGE"].median()),
            "mean": float(df["AGE"].mean()),
            "max": int(df["AGE"].max()),
        },
        "bill_amt_min": float(df[BILL_COLUMNS].min().min()),
        "bill_amt_max": float(df[BILL_COLUMNS].max().max()),
        "pay_amt_min": float(df[PAY_AMT_COLUMNS].min().min()),
        "pay_amt_max": float(df[PAY_AMT_COLUMNS].max().max()),
        "pay0_default_rates": pay0_rates,
    }
