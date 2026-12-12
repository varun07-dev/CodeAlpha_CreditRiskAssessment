"""Preprocessing pipeline builders shared across training and inference."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    CreditFeatureEngineer,
    ENGINEERED_CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
)


def build_preprocessor() -> ColumnTransformer:
    """Construct the ColumnTransformer for engineered numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ENGINEERED_NUMERIC_COLUMNS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ENGINEERED_CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
    )


def build_model_pipeline(classifier) -> Pipeline:
    """Wrap feature engineering, preprocessing, and a classifier into one sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("features", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )
