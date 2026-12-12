"""Input validation for inference and UI forms."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from src.config import ALLOWED_CATEGORICAL, NUMERIC_BOUNDS, RAW_FEATURE_COLUMNS


def validate_customer_input(payload: Dict[str, Any]) -> pd.DataFrame:
    """Validate and normalize a single customer payload into an ordered 23-column DataFrame.

    Raises ValueError with clear, user-readable messages on missing or invalid inputs.
    """
    if not isinstance(payload, dict):
        raise ValueError("Customer input must be provided as a dictionary.")

    missing = [col for col in RAW_FEATURE_COLUMNS if col not in payload or payload[col] is None]
    if missing:
        raise ValueError(f"Missing required customer fields: {', '.join(missing)}")

    cleaned: Dict[str, int | float] = {}

    for col in RAW_FEATURE_COLUMNS:
        raw_val = payload[col]
        if isinstance(raw_val, bool):
            raise ValueError(f"Invalid boolean value for {col}.")

        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{col}' must be numeric; got {raw_val!r}.") from exc

        if pd.isna(num_val):
            raise ValueError(f"Field '{col}' cannot be NaN.")

        if col in ALLOWED_CATEGORICAL:
            if not num_val.is_integer():
                raise ValueError(f"Categorical field '{col}' must be an integer code; got {raw_val!r}.")
            int_val = int(num_val)
            if int_val not in ALLOWED_CATEGORICAL[col]:
                allowed_str = ", ".join(str(v) for v in sorted(ALLOWED_CATEGORICAL[col]))
                raise ValueError(
                    f"Invalid code {int_val} for '{col}'. Allowed values: {allowed_str}."
                )
            cleaned[col] = int_val
        elif col in NUMERIC_BOUNDS:
            low, high = NUMERIC_BOUNDS[col]
            if num_val < low or num_val > high:
                raise ValueError(
                    f"Field '{col}' value {num_val:g} is out of valid range [{low:,}, {high:,}]."
                )
            cleaned[col] = int(round(num_val)) if num_val.is_integer() else float(num_val)

    return pd.DataFrame([cleaned], columns=RAW_FEATURE_COLUMNS)
