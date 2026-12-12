"""Project configuration, paths, schema definitions, and domain mappings."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "credit_default.csv"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
BACKUPS_DIR = BASE_DIR / "backups" / "v1_baseline"

RANDOM_STATE = 42
TEST_N_SPLITS = 5   # First fold of StratifiedGroupKFold (~20%) serves as untouched test set
INNER_CV_SPLITS = 4

TARGET_COLUMN = "DEFAULT"

PAY_STATUS_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]
DEMOGRAPHIC_COLUMNS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]

RAW_FEATURE_COLUMNS = (
    DEMOGRAPHIC_COLUMNS + PAY_STATUS_COLUMNS + BILL_COLUMNS + PAY_AMT_COLUMNS
)

SEX_LABELS = {
    1: "Male",
    2: "Female",
}

# Raw UCI codes vs consolidated clean codes
EDUCATION_RAW_LABELS = {
    1: "Graduate School",
    2: "University",
    3: "High School",
    4: "Others",
    5: "Unknown (5)",
    6: "Unknown (6)",
    0: "Unknown (0)",
}

EDUCATION_UI_OPTIONS = {
    1: "Graduate School",
    2: "University",
    3: "High School",
    4: "Others / Unspecified",
}

MARRIAGE_RAW_LABELS = {
    1: "Married",
    2: "Single",
    3: "Others",
    0: "Unknown (0)",
}

MARRIAGE_UI_OPTIONS = {
    1: "Married",
    2: "Single",
    3: "Others / Unspecified",
}

PAY_STATUS_LABELS = {
    -2: "-2: No consumption",
    -1: "-1: Paid in full",
    0: "0: Revolving credit (paid minimum/partial)",
    1: "1: Payment delay — 1 month",
    2: "2: Payment delay — 2 months",
    3: "3: Payment delay — 3 months",
    4: "4: Payment delay — 4 months",
    5: "5: Payment delay — 5 months",
    6: "6: Payment delay — 6 months",
    7: "7: Payment delay — 7 months",
    8: "8: Payment delay — 8 months",
    9: "9: Payment delay — 9+ months",
}

PAY_MONTH_DESCRIPTIONS = {
    "PAY_0": "September 2005 (Most Recent)",
    "PAY_2": "August 2005",
    "PAY_3": "July 2005",
    "PAY_4": "June 2005",
    "PAY_5": "May 2005",
    "PAY_6": "April 2005 (Earliest)",
}

BILL_MONTH_DESCRIPTIONS = {
    "BILL_AMT1": "September 2005 Statement (NT$)",
    "BILL_AMT2": "August 2005 Statement (NT$)",
    "BILL_AMT3": "July 2005 Statement (NT$)",
    "BILL_AMT4": "June 2005 Statement (NT$)",
    "BILL_AMT5": "May 2005 Statement (NT$)",
    "BILL_AMT6": "April 2005 Statement (NT$)",
}

PAY_AMT_MONTH_DESCRIPTIONS = {
    "PAY_AMT1": "September 2005 Payment (NT$)",
    "PAY_AMT2": "August 2005 Payment (NT$)",
    "PAY_AMT3": "July 2005 Payment (NT$)",
    "PAY_AMT4": "June 2005 Payment (NT$)",
    "PAY_AMT5": "May 2005 Payment (NT$)",
    "PAY_AMT6": "April 2005 Payment (NT$)",
}

# Bounds aligned with UCI dataset (allowing reasonable headroom above historical max)
NUMERIC_BOUNDS = {
    "LIMIT_BAL": (10_000, 1_000_000),
    "AGE": (21, 100),
    **{col: (-500_000, 5_000_000) for col in BILL_COLUMNS},
    **{col: (0, 5_000_000) for col in PAY_AMT_COLUMNS},
}

ALLOWED_CATEGORICAL = {
    "SEX": {1, 2},
    "EDUCATION": {0, 1, 2, 3, 4, 5, 6},
    "MARRIAGE": {0, 1, 2, 3},
    **{col: set(range(-2, 10)) for col in PAY_STATUS_COLUMNS},
}
