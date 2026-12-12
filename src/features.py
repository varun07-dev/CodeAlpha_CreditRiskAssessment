"""Stateless sklearn-compatible feature engineering transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import BILL_COLUMNS, PAY_AMT_COLUMNS, PAY_STATUS_COLUMNS, RAW_FEATURE_COLUMNS


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic row-wise feature engineering for credit card default risk.

    Because every transformation depends only on a single customer's 23 raw inputs
    (no dataset-level aggregations), it introduces zero train/test leakage and
    behaves identically during training, cross-validation, and inference.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(RAW_FEATURE_COLUMNS, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            d = pd.DataFrame(X, columns=RAW_FEATURE_COLUMNS)
        else:
            d = X[RAW_FEATURE_COLUMNS].copy()

        # Consolidate undocumented categorical codes cleanly:
        # EDUCATION: {0, 5, 6} -> 4 (Others / Unknown)
        # MARRIAGE: {0} -> 3 (Others / Unknown)
        d["EDUCATION_CLEAN"] = d["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
        d["MARRIAGE_CLEAN"] = d["MARRIAGE"].replace({0: 3})

        # Positive delinquency months only (clipping -2, -1, 0 -> 0)
        delay_cols = []
        for col in PAY_STATUS_COLUMNS:
            delay_col = f"{col}_DELAY"
            d[delay_col] = d[col].clip(lower=0)
            delay_cols.append(delay_col)

        delay_df = d[delay_cols]
        d["MAX_DELAY"] = delay_df.max(axis=1)
        d["AVG_DELAY"] = delay_df.mean(axis=1)
        d["NUM_DELAYED_MONTHS"] = (d[PAY_STATUS_COLUMNS] > 0).sum(axis=1)
        d["NUM_SEVERE_DELAYS"] = (d[PAY_STATUS_COLUMNS] >= 2).sum(axis=1)
        d["PAY_TREND"] = d["PAY_0_DELAY"] - d["PAY_6_DELAY"]

        # Credit limit utilization & trend ratios
        limit_safe = d["LIMIT_BAL"].clip(lower=1.0)
        d["UTIL_RATE_1"] = d["BILL_AMT1"] / limit_safe
        d["AVG_UTIL_RATE"] = d[BILL_COLUMNS].mean(axis=1) / limit_safe
        d["MAX_UTIL_RATE"] = d[BILL_COLUMNS].max(axis=1) / limit_safe
        d["BILL_TREND"] = (d["BILL_AMT1"] - d["BILL_AMT6"]) / limit_safe

        # Payment coverage ratios (bounded to [0, 2] to prevent extreme ratio spikes on tiny bills)
        total_pos_bill = d[BILL_COLUMNS].clip(lower=0).sum(axis=1)
        total_pay = d[PAY_AMT_COLUMNS].sum(axis=1)
        d["TOTAL_PAY_TO_BILL"] = np.where(
            total_pos_bill > 0,
            np.clip(total_pay / total_pos_bill, 0.0, 2.0),
            1.0,
        )
        d["LAST_PAY_TO_BILL"] = np.where(
            d["BILL_AMT2"] > 0,
            np.clip(d["PAY_AMT1"] / d["BILL_AMT2"], 0.0, 2.0),
            1.0,
        )
        d["AVG_PAY_TO_LIMIT"] = d[PAY_AMT_COLUMNS].mean(axis=1) / limit_safe

        # Preserve legitimate negative bills as an explicit credit-balance indicator
        d["HAS_NEGATIVE_BILL"] = (d[BILL_COLUMNS].min(axis=1) < 0).astype(int)
        d["OVER_LIMIT_MONTHS"] = d[BILL_COLUMNS].gt(d["LIMIT_BAL"], axis=0).sum(axis=1)

        # Drop raw uncleaned EDUCATION & MARRIAGE so only cleaned versions are encoded
        d = d.drop(columns=["EDUCATION", "MARRIAGE"])
        return d


ENGINEERED_CATEGORICAL_COLUMNS = [
    "SEX",
    "EDUCATION_CLEAN",
    "MARRIAGE_CLEAN",
] + PAY_STATUS_COLUMNS

ENGINEERED_NUMERIC_COLUMNS = (
    ["LIMIT_BAL", "AGE"]
    + BILL_COLUMNS
    + PAY_AMT_COLUMNS
    + [f"{c}_DELAY" for c in PAY_STATUS_COLUMNS]
    + [
        "MAX_DELAY",
        "AVG_DELAY",
        "NUM_DELAYED_MONTHS",
        "NUM_SEVERE_DELAYS",
        "PAY_TREND",
        "UTIL_RATE_1",
        "AVG_UTIL_RATE",
        "MAX_UTIL_RATE",
        "BILL_TREND",
        "TOTAL_PAY_TO_BILL",
        "LAST_PAY_TO_BILL",
        "AVG_PAY_TO_LIMIT",
        "HAS_NEGATIVE_BILL",
        "OVER_LIMIT_MONTHS",
    ]
)
