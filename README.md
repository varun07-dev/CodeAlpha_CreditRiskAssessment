# CREDITWISE — Credit Risk Prediction System

An end-to-end, statistically validated machine learning and financial analytics application that estimates next-month credit card payment default probability using the **UCI Default of Credit Card Clients** dataset, paired with an interactive **Streamlit** dashboard.

> **Educational Disclaimer:** This project is an academic and internship demonstration only. It uses historical 2005 Taiwan credit card data (in New Taiwan Dollars, NT\$) and **must not** be used for real-world lending, underwriting, or financial decisions.

---

## 1. Overview & Problem Statement

Consumer credit card portfolios carry asymmetric financial risk: failing to identify a defaulting account (**False Negative**) exposes a lender to principal loss, whereas flagging a reliable cardholder (**False Positive**) creates unnecessary friction or lost business.

**Objectives:**
- Audit and repair data-leakage, category-encoding, and probability-calibration issues present in the V1 baseline pipeline.
- Build a reproducible, modular `scikit-learn` pipeline (`src/`) with identical transformations during cross-validation, evaluation, and live inference.
- Calibrate predicted default probabilities so outputs reflect true empirical risk rather than class-weight distortion.
- Deliver a clean, beginner-friendly **CREDITWISE** Streamlit interface (`Home`, `Check Credit Risk`, `About & Model Information`) backed strictly by verified evaluation artifacts.

### Key Application Features
- **Home:** Clear overview and 3-step workflow with a direct **Check Credit Risk** action.
- **Check Credit Risk:** Plain-English form groups (*Customer Information*, *Repayment History*, *Billing Information* in NT\$), optional synthetic demo profiles, strict input validation, and separate display of **Estimated default probability**, **Predicted Risk Classification** (`Higher estimated default risk` vs. `Lower estimated default risk` at the `29%` threshold), and a non-technical explanation.
- **About & Model Information:** Plain-English performance summary, limitations/fairness disclosures, and an expandable **Technical Model Evaluation** section with verified V2/V1 metrics, confusion matrices, ROC/PR curves, calibration plots, and threshold trade-offs.

---

## 2. Dataset Source, Attribution & Statistics

- **Source:** UCI Machine Learning Repository — *Default of Credit Card Clients* (Dataset ID `350`), originally studied in Yeh, I. C., & Lien, C. H. (2009), *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*, *Expert Systems with Applications*, 36(2), 2473–2480.
- **File:** `data/credit_default.csv`
- **Dimensions:** `30,000` records × `24` columns (`23` explanatory features + `DEFAULT` target; `ID` column properly excluded).
- **Data Types & Missingness:** All `int64`, `0` missing values.
- **Target Distribution (`DEFAULT`):**
  - `0` (No Default): `23,364` (`77.88%`)
  - `1` (Default): `6,636` (`22.12%`)
- **Feature Ranges & Financial Notes:**
  - `LIMIT_BAL`: `10,000` to `1,000,000` NT\$ (median `140,000`, mean `167,484.32`).
  - `AGE`: `21` to `79` years (median `34`, mean `35.49`).
  - `BILL_AMT1`–`BILL_AMT6`: `-339,603` to `1,664,089` NT\$ (`590`–`688` negative overpayment/credit balances per month, preserved as legitimate financial states; `2,115` accounts have `BILL_AMT1 > LIMIT_BAL`).
  - `PAY_AMT1`–`PAY_AMT6`: `0` to `1,684,259` NT\$.
  - `SEX`: `{1: 11,888 (Male), 2: 18,112 (Female)}`.
  - `EDUCATION`: `{1: 10,585 (Grad), 2: 14,030 (Univ), 3: 4,917 (HS), 4: 123 (Others)}` plus undocumented codes `{0: 14, 5: 280, 6: 51}`.
  - `MARRIAGE`: `{1: 13,659 (Married), 2: 15,964 (Single), 3: 323 (Others)}` plus undocumented code `{0: 54}`.
- **Duplicate & Leakage Audit:**
  - `29,944` unique 23-feature profiles across `30,000` rows (`52` feature-duplicate groups involving `108` rows: `31` consistent-target groups and `21` conflicting-target groups; `35` exact 24-column duplicates).
  - `51` of `52` duplicate groups are inactive/zero-bill accounts or identical small recurring payments where distinct cardholders happen to share identical discrete values. All `30,000` records are retained to preserve population prevalence (`22.12%`), while **group-aware splitting** guarantees zero identical feature profiles cross between train and test sets (eliminating the `15` overlapping test rows present in V1).

---

## 3. Exploratory Data Analysis Highlights

- **Non-Monotonic `PAY_0` Default Rates:**
  - `-2` (No consumption): `13.23%` (`365 / 2,759`)
  - `-1` (Paid in full): `16.78%` (`954 / 5,686`)
  - `0` (Revolving credit): `12.81%` (`1,888 / 14,737`)
  - `1` (1-month delay): `33.95%` (`1,252 / 3,688`)
  - `2` (2-month delay): `69.14%` (`1,844 / 2,667`)
  - `3` (3-month delay): `75.78%` (`244 / 322`)
- **Linear Correlations with `DEFAULT`:** Highest positive correlation with recent repayment status (`PAY_0`: `+0.32`, `PAY_2`: `+0.26`, `PAY_3`: `+0.24`) and strongest negative correlation with credit limit (`LIMIT_BAL`: `-0.15`) and recent payment (`PAY_AMT1`: `-0.07`).

---

## 4. Data Preprocessing & Feature Engineering

Implemented inside `src/features.py` (`CreditFeatureEngineer`) and `src/preprocessing.py`:
1. **Leakage-Free Splitting (`src/data_audit.py`):** 5-fold `StratifiedGroupKFold` (`random_state=42`, grouped by 23-feature signature) assigns `24,000` rows (`22.12%` default) to training and `6,000` rows (`22.12%` default) to the untouched test set with **`0` overlapping feature signatures**.
2. **Consistent Category Consolidation:**
   - `EDUCATION` codes `{0, 5, 6}` mapped to `4` (*Others / Unspecified*).
   - `MARRIAGE` code `{0}` mapped to `3` (*Others / Unspecified*).
3. **Categorical Handling of `PAY_0`–`PAY_6`:** One-hot encoded as discrete repayment states (preserving non-monotonic differences across `-2`, `-1`, `0`), paired with clipped positive delay magnitudes (`clip(lower=0)`).
4. **Row-Wise Domain Ratios (`CreditFeatureEngineer`):**
   - Delinquency summary: `MAX_DELAY`, `AVG_DELAY`, `NUM_DELAYED_MONTHS`, `NUM_SEVERE_DELAYS` (`>= 2` months), `PAY_TREND`.
   - Utilization & billing behavior: `UTIL_RATE_1`, `AVG_UTIL_RATE`, `MAX_UTIL_RATE`, `BILL_TREND`, `OVER_LIMIT_MONTHS`, `HAS_NEGATIVE_BILL`.
   - Repayment coverage: `TOTAL_PAY_TO_BILL`, `LAST_PAY_TO_BILL` (clipped `[0, 2]`), `AVG_PAY_TO_LIMIT`.
5. **Scaling & Encoding:** `StandardScaler` on numeric/engineered features + `OneHotEncoder(handle_unknown="ignore")` on categorical statuses, fitted strictly within each training fold.

---

## 5. Machine Learning Methodology & Hyperparameters

Three model families were tuned using 4-fold `StratifiedGroupKFold` on `X_train` (`24,000` rows), calibrated inside CV (`uncalibrated` vs. Platt `sigmoid` vs. `isotonic`), and assigned a decision threshold maximizing out-of-fold F1 on `X_train` only:

| Model | Selected Hyperparameters | Selected Calibration | CV-Selected Threshold |
| :--- | :--- | :--- | :---: |
| **Logistic Regression** | `C=0.05`, `class_weight=None`, `max_iter=2000` | Platt (`sigmoid`) | `0.28` |
| **Decision Tree** | `max_depth=6`, `min_samples_leaf=50`, `class_weight="balanced"` | `isotonic` | `0.27` |
| **Random Forest (Selected)** | `n_estimators=250`, `max_depth=10`, `min_samples_leaf=8`, `max_features="sqrt"`, `class_weight=None` | `uncalibrated` (best CV Log Loss `0.4258`) | `0.29` |

---

## 6. Mathematical Definitions & Evaluation Metrics

With positive class `DEFAULT = 1`:

- $\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$
- $\text{Precision} = \frac{TP}{TP + FP}$
- $\text{Recall} = \frac{TP}{TP + FN}$
- $\text{F1} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$
- $\text{Balanced Accuracy} = \frac{1}{2}\left(\frac{TP}{TP + FN} + \frac{TN}{TN + FP}\right)$
- $\text{Brier Score} = \frac{1}{N}\sum_{i=1}^{N}(\hat{p}_i - y_i)^2$
- $\text{Log Loss} = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i)\right]$

Accuracy alone is misleading on imbalanced default data (a constant `0` predictor achieves `77.88%` accuracy with `0%` recall). Therefore, model selection prioritizes **ROC-AUC**, **PR-AUC**, **Default F1/Recall/Precision**, **Balanced Accuracy**, and **probability calibration** (**Brier Score**, **Log Loss**, **ECE**).

---

## 7. Verified Results: Historical V1 vs. V2 Test Set

### Historical V1 Baseline (Preserved in `backups/v1_baseline/`)
*(Evaluated on naive `train_test_split` with 15 overlapping test feature signatures and uncalibrated `class_weight="balanced"` at threshold `0.50`; actual test prevalence = `0.2212`)*

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Log Loss | Mean Pred Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (V1) | 67.82% | 36.77% | 63.23% | 46.49% | 0.7106 | 0.4910 | 0.2089 | 0.6072 | **45.51%** |
| Decision Tree (V1) | 73.37% | 42.93% | 62.02% | 50.74% | 0.7442 | 0.5037 | 0.1908 | 0.7963 | **41.57%** |
| Random Forest (V1) | 78.08% | 50.40% | 57.20% | 53.58% | 0.7733 | 0.5511 | 0.1717 | 0.5260 | **40.40%** |

### V2 Models (Untouched Leakage-Free Test Set, `N = 6,000`, Prevalence = `22.12%`)

| Model | Calibration | Threshold | Accuracy | Balanced Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Log Loss | Mean Pred Prob |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (V2) | `sigmoid` | `0.28` | 79.17% | 70.17% | 52.84% | 54.03% | 53.43% | 0.7695 | 0.5399 | 0.1364 | 0.4352 | **21.99%** |
| Decision Tree (V2) | `isotonic` | `0.27` | 79.43% | 70.26% | 53.48% | 53.81% | 53.64% | 0.7781 | 0.5453 | 0.1354 | 0.4310 | **22.00%** |
| **Random Forest (V2, Selected)** | `uncalibrated` | `0.29` | **79.48%** | **70.78%** | **53.51%** | **55.16%** | **54.32%** | **0.7897** | **0.5656** | **0.1335** | **0.4244** | **22.06%** |

*Key Gains:* Eliminated probability miscalibration (`Mean Pred Prob` aligned from `40.40%` -> `22.06%`, Brier Score improved from `0.1717` -> `0.1335`, Log Loss from `0.5260` -> `0.4244`), raised Random Forest ROC-AUC (`0.7733` -> `0.7897`) and PR-AUC (`0.5511` -> `0.5656`) even under a stricter leakage-free grouped split, and lifted Logistic Regression ROC-AUC from `0.7106` -> `0.7695`.

---

## 8. Visualizations

Generated automatically in `results/`:
- `results/target_distribution.png` — Dataset target class balance
- `results/correlation_heatmap.png` — Pearson correlation matrix
- `results/v2_model_comparison.png` — Test metric comparison across V2 models
- `results/v2_confusion_matrices.png` — V2 test confusion matrices
- `results/v2_roc_curves.png` — ROC curves
- `results/v2_pr_curves.png` — Precision–Recall curves
- `results/v2_calibration_curves.png` — Reliability diagrams comparing V1 vs. V2 calibration
- `results/v2_feature_importance.png` — Test-set permutation importance (top 15 raw features)
- `results/v2_prediction_distribution.png` — Calibrated probability distribution by true outcome

---

## 9. Installation & Execution (Windows PowerShell)

**Verified Environment:** Python `3.14.7` (virtual environment in `venv/`).

### Setup from a Fresh Terminal
```powershell
cd C:\PROJECTS\INTERN1\CREDIT-SCORING-MODEL
.\venv\Scripts\Activate.ps1
# Or if setting up a fresh venv:
# python -m venv venv
# .\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run V2 Training, Calibration & Evaluation
```powershell
.\venv\Scripts\python.exe -m src.train_evaluate
```

### Run Automated Test Suite
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Launch CREDITWISE Streamlit Application
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

---

## 10. Project Structure

```text
CREDIT-SCORING-MODEL/
├── app.py                              # CREDITWISE V3 Streamlit app (3-page UX)
├── requirements.txt                    # Pinned Python dependencies
├── README.md                           # Project documentation
├── data/
│   └── credit_default.csv              # 30,000-row UCI Credit Card dataset
├── src/
│   ├── config.py                       # Paths, schema, bounds, and domain mappings
│   ├── data_audit.py                   # Loading, diagnostics, and group-aware splitting
│   ├── features.py                     # Stateless CreditFeatureEngineer transformer
│   ├── preprocessing.py                # ColumnTransformer & sklearn Pipeline factory
│   ├── validation.py                   # Strict customer payload validation
│   ├── metrics.py                      # Formula-verified classification & calibration metrics
│   ├── train_evaluate.py               # Reproducible CV tuning, calibration & evaluation
│   └── predict.py                      # Calibrated inference & local sensitivity engine
├── models/
│   ├── creditwise_selected_bundle.pkl  # Selected V2 Random Forest deployment bundle
│   ├── logistic_regression_v2.pkl      # Calibrated V2 Logistic Regression pipeline
│   ├── decision_tree_v2.pkl            # Calibrated V2 Decision Tree pipeline
│   ├── random_forest_v2.pkl            # Tuned V2 Random Forest pipeline
│   └── *.pkl                           # Preserved original V1 models
├── results/
│   ├── v2_evaluation_summary.json      # Master verified evaluation metrics
│   ├── v2_model_comparison.csv         # V2 test comparison table
│   ├── v2_calibration_comparison.csv   # CV calibration study
│   ├── v2_threshold_sensitivity.csv    # FP/FN threshold trade-off table
│   ├── v2_feature_importance.csv       # Test permutation importance
│   ├── v1_baseline_verified_metrics.csv# Independent verification of V1 models
│   └── *.png                           # Evaluation & diagnostic plots
├── tests/
│   └── test_creditwise.py              # Automated data, metric, model & UI test suite
├── notebooks/                          # Original V1 exploratory & training scripts
└── backups/
    └── v1_baseline/                    # Immutable backup of original V1 models, results & code
```

---

## 11. Limitations & Future Improvements

- **Limitations:** Historical 2005 Taiwan cohort; lacks income, employment, and external bureau scores; demographic features (`SEX`, `AGE`, `MARRIAGE`, `EDUCATION`) are included solely for UCI benchmark parity and require fairness governance before any real-world deployment; feature importance indicates association, not causation.
- **Future Improvements:** Cost-sensitive threshold optimization using real recovery/loss-given-default rates, fairness-constrained modeling without sensitive demographic inputs, and out-of-time validation on modern credit cohorts.
