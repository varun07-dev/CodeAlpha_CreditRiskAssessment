"""Prediction engine and local model-sensitivity explanation for CREDITWISE."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, PAY_STATUS_LABELS, RAW_FEATURE_COLUMNS
from src.features import CreditFeatureEngineer
from src.validation import validate_customer_input

DEFAULT_BUNDLE_PATH = MODELS_DIR / "creditwise_selected_bundle.pkl"

FEATURE_HUMAN_NAMES = {
    "LIMIT_BAL": "Credit Limit (NT$)",
    "SEX": "Gender",
    "EDUCATION": "Education Level",
    "MARRIAGE": "Marital Status",
    "AGE": "Age (Years)",
    "PAY_0": "Repayment Status (Sep 2005)",
    "PAY_2": "Repayment Status (Aug 2005)",
    "PAY_3": "Repayment Status (Jul 2005)",
    "PAY_4": "Repayment Status (Jun 2005)",
    "PAY_5": "Repayment Status (May 2005)",
    "PAY_6": "Repayment Status (Apr 2005)",
    "BILL_AMT1": "Bill Statement (Sep 2005)",
    "BILL_AMT2": "Bill Statement (Aug 2005)",
    "BILL_AMT3": "Bill Statement (Jul 2005)",
    "BILL_AMT4": "Bill Statement (Jun 2005)",
    "BILL_AMT5": "Bill Statement (May 2005)",
    "BILL_AMT6": "Bill Statement (Apr 2005)",
    "PAY_AMT1": "Previous Payment (Sep 2005)",
    "PAY_AMT2": "Previous Payment (Aug 2005)",
    "PAY_AMT3": "Previous Payment (Jul 2005)",
    "PAY_AMT4": "Previous Payment (Jun 2005)",
    "PAY_AMT5": "Previous Payment (May 2005)",
    "PAY_AMT6": "Previous Payment (Apr 2005)",
}


@lru_cache(maxsize=2)
def load_prediction_bundle(bundle_path: str | Path = DEFAULT_BUNDLE_PATH) -> Dict[str, Any]:
    """Load the selected trained & calibrated CREDITWISE model bundle."""
    path = Path(bundle_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model bundle not found at {path}. Run `python -m src.train_evaluate` first."
        )
    bundle = joblib.load(path)
    model = bundle["model"]
    classes = list(getattr(model, "classes_", [0, 1]))
    if classes != [0, 1]:
        raise ValueError(f"Unexpected model class ordering: {classes}; expected [0, 1].")
    # Ensure bit-exact deterministic floating-point summation and fast single-row inference
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        clf = model.named_steps["classifier"]
        if hasattr(clf, "n_jobs"):
            clf.n_jobs = 1
    return bundle


def _classify_risk_band(probability: float, threshold: float) -> Dict[str, str]:
    """Map calibrated probability to an interpretable educational risk tier."""
    if probability < 0.15:
        return {
            "band": "Lower Risk Tier",
            "level": "low",
            "summary": (
                f"Estimated default probability ({probability * 100:.2f}%) is below the "
                "dataset base rate (22.12%) and well below the classification threshold."
            ),
        }
    if probability < threshold:
        return {
            "band": "Moderate Risk Tier",
            "level": "moderate",
            "summary": (
                f"Estimated default probability ({probability * 100:.2f}%) indicates elevated "
                f"risk near the historical base rate (22.12%) but below the decision threshold ({threshold * 100:.0f}%)."
            ),
        }
    return {
        "band": "Elevated Risk Tier",
        "level": "high",
        "summary": (
            f"Estimated default probability ({probability * 100:.2f}%) meets or exceeds the "
            f"selected classification threshold ({threshold * 100:.0f}%), triggering a positive default flag."
        ),
    }


def _compute_local_sensitivities(
    model,
    input_df: pd.DataFrame,
    base_prob: float,
    feature_medians: Dict[str, float],
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """Measure exact model sensitivity when each input feature is replaced by its training median."""
    perturbed_rows = []
    for col in RAW_FEATURE_COLUMNS:
        row_copy = input_df.iloc[0].to_dict()
        row_copy[col] = feature_medians[col]
        perturbed_rows.append(row_copy)

    perturbed_df = pd.DataFrame(perturbed_rows, columns=RAW_FEATURE_COLUMNS)
    perturbed_probs = model.predict_proba(perturbed_df)[:, 1]

    drivers = []
    for col, p_med in zip(RAW_FEATURE_COLUMNS, perturbed_probs):
        # Positive delta means the applicant's value increases predicted risk vs training median
        delta = float(base_prob - p_med)
        drivers.append(
            {
                "feature": col,
                "label": FEATURE_HUMAN_NAMES.get(col, col),
                "applicant_value": input_df.iloc[0][col],
                "median_value": feature_medians[col],
                "probability_impact_pp": delta * 100.0,
                "abs_impact_pp": abs(delta * 100.0),
                "direction": "Increases risk" if delta > 0 else ("Reduces risk" if delta < 0 else "Neutral"),
            }
        )

    drivers.sort(key=lambda item: item["abs_impact_pp"], reverse=True)
    return drivers[:top_k]


def predict_default_risk(
    customer_input: Dict[str, Any],
    threshold_override: Optional[float] = None,
    bundle_path: str | Path = DEFAULT_BUNDLE_PATH,
) -> Dict[str, Any]:
    """Validate customer inputs and return calibrated default probability, class, and drivers."""
    input_df = validate_customer_input(customer_input)
    bundle = load_prediction_bundle(str(bundle_path))

    model = bundle["model"]
    threshold = float(threshold_override) if threshold_override is not None else float(bundle["threshold"])
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Classification threshold must be in (0, 1); got {threshold}.")

    probs = model.predict_proba(input_df)[0]
    prob_no_default = float(probs[0])
    prob_default = float(probs[1])
    predicted_class = int(prob_default >= threshold)

    # Compute engineered financial indicators for transparent display
    eng = CreditFeatureEngineer().transform(input_df).iloc[0]
    risk_tier = _classify_risk_band(prob_default, threshold)
    drivers = _compute_local_sensitivities(
        model=model,
        input_df=input_df,
        base_prob=prob_default,
        feature_medians=bundle["feature_medians"],
    )

    return {
        "model_name": bundle["model_name"],
        "calibration_method": bundle["calibration"],
        "predicted_class": predicted_class,
        "predicted_label": "Default Risk Flagged (1)" if predicted_class == 1 else "No Default Predicted (0)",
        "default_probability": prob_default,
        "non_default_probability": prob_no_default,
        "threshold": threshold,
        "risk_band": risk_tier["band"],
        "risk_level": risk_tier["level"],
        "risk_summary": risk_tier["summary"],
        "financial_indicators": {
            "latest_utilization_pct": float(eng["UTIL_RATE_1"] * 100.0),
            "avg_utilization_pct": float(eng["AVG_UTIL_RATE"] * 100.0),
            "total_pay_to_bill_pct": float(eng["TOTAL_PAY_TO_BILL"] * 100.0),
            "delayed_months_count": int(eng["NUM_DELAYED_MONTHS"]),
            "max_delay_months": int(eng["MAX_DELAY"]),
            "over_limit_months": int(eng["OVER_LIMIT_MONTHS"]),
            "latest_pay_status_label": PAY_STATUS_LABELS.get(int(input_df.iloc[0]["PAY_0"]), str(input_df.iloc[0]["PAY_0"])),
        },
        "top_drivers": drivers,
    }
