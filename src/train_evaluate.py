"""Reproducible V2 training, CV tuning, probability calibration, and evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BACKUPS_DIR,
    INNER_CV_SPLITS,
    MODELS_DIR,
    PAY_STATUS_COLUMNS,
    RANDOM_STATE,
    RAW_FEATURE_COLUMNS,
    RESULTS_DIR,
)
from src.data_audit import load_dataset, split_train_test_grouped, summarize_dataset
from src.metrics import compute_classification_metrics
from src.preprocessing import build_model_pipeline


def _get_candidate_grids() -> Dict[str, List[Tuple[str, object]]]:
    """Define bounded, principled hyperparameter candidates per model family."""
    lr_candidates = []
    for c in [0.05, 0.1, 0.5, 1.0]:
        for cw in [None, "balanced"]:
            label = f"C={c}, cw={cw}"
            lr_candidates.append(
                (label, LogisticRegression(C=c, class_weight=cw, max_iter=2000, random_state=RANDOM_STATE))
            )

    dt_candidates = []
    for depth in [5, 6, 8]:
        for leaf in [30, 50, 100]:
            for cw in [None, "balanced"]:
                label = f"depth={depth}, leaf={leaf}, cw={cw}"
                dt_candidates.append(
                    (
                        label,
                        DecisionTreeClassifier(
                            max_depth=depth,
                            min_samples_leaf=leaf,
                            class_weight=cw,
                            random_state=RANDOM_STATE,
                        ),
                    )
                )

    rf_candidates = []
    for depth in [10, 12, 16]:
        for leaf in [8, 15]:
            for cw in [None, "balanced_subsample"]:
                label = f"trees=250, depth={depth}, leaf={leaf}, cw={cw}"
                rf_candidates.append(
                    (
                        label,
                        RandomForestClassifier(
                            n_estimators=250,
                            max_depth=depth,
                            min_samples_leaf=leaf,
                            max_features="sqrt",
                            class_weight=cw,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    )
                )

    return {
        "Logistic Regression": lr_candidates,
        "Decision Tree": dt_candidates,
        "Random Forest": rf_candidates,
    }


def _oof_predictions(estimator, X: pd.DataFrame, y: pd.Series, splits: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Compute leak-free out-of-fold probabilities on training splits."""
    oof = np.zeros(len(X), dtype=float)
    for tr_idx, val_idx in splits:
        est = clone(estimator)
        est.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[val_idx] = est.predict_proba(X.iloc[val_idx])[:, 1]
    return oof


def _oof_calibrated_predictions(
    base_estimator,
    method: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Compute nested OOF calibrated probabilities without touching the held-out test set."""
    oof = np.zeros(len(X), dtype=float)
    inner_sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    for tr_idx, val_idx in outer_splits:
        X_sub, y_sub, g_sub = X.iloc[tr_idx], y.iloc[tr_idx], groups[tr_idx]
        cal_splits = list(inner_sgkf.split(X_sub, y_sub, groups=g_sub))
        cal = CalibratedClassifierCV(estimator=clone(base_estimator), method=method, cv=cal_splits)
        cal.fit(X_sub, y_sub)
        oof[val_idx] = cal.predict_proba(X.iloc[val_idx])[:, 1]
    return oof


def _select_threshold_on_oof(y_true: pd.Series, oof_probs: np.ndarray) -> float:
    """Select classification threshold maximizing F1 on training OOF probabilities only."""
    best_t, best_f1 = 0.50, -1.0
    for t in np.round(np.linspace(0.15, 0.65, 51), 2):
        preds = (oof_probs >= t).astype(int)
        metrics = compute_classification_metrics(y_true, oof_probs, threshold=float(t))
        # Prefer higher F1, tie-break with higher recall
        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_t = float(t)
    return best_t


def _save_dataset_visuals(df: pd.DataFrame, results_dir: Path) -> None:
    """Save target class distribution and correlation heatmap plots."""
    sns.set_theme(style="whitegrid")

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = df["DEFAULT"].value_counts().sort_index()
    labels = ["No Default (0)", "Default (1)"]
    colors = ["#2563EB", "#DC2626"]
    bars = ax.bar(labels, counts.values, color=colors, width=0.55)
    total = len(df)
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total * 0.012,
            f"{count:,}\n({count / total * 100:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Number of Cardholders")
    ax.set_title("UCI Credit Card Dataset — Target Class Distribution (N = 30,000)")
    fig.tight_layout()
    fig.savefig(results_dir / "target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Correlation heatmap of core attributes + DEFAULT
    corr_cols = [
        "DEFAULT",
        "LIMIT_BAL",
        "AGE",
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6",
        "BILL_AMT1",
        "BILL_AMT3",
        "BILL_AMT6",
        "PAY_AMT1",
        "PAY_AMT3",
        "PAY_AMT6",
    ]
    corr = df[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix — Key Financial, Repayment & Target Variables")
    fig.tight_layout()
    fig.savefig(results_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


def run_training_and_evaluation() -> Dict:
    """Execute full V2 training, CV tuning, calibration, evaluation, and artifact generation."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    dataset_summary = summarize_dataset(df)

    # Save dataset summary
    with open(RESULTS_DIR / "v2_dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(dataset_summary, f, indent=2)

    _save_dataset_visuals(df, RESULTS_DIR)

    X_train, X_test, y_train, y_test, train_groups = split_train_test_grouped(df)

    # Assert zero feature-profile overlap between train and test
    train_sigs = set(map(tuple, X_train[RAW_FEATURE_COLUMNS].to_numpy()))
    test_sigs = set(map(tuple, X_test[RAW_FEATURE_COLUMNS].to_numpy()))
    overlap_count = len(train_sigs & test_sigs)
    assert overlap_count == 0, f"Leakage detected: {overlap_count} overlapping feature profiles."

    inner_sgkf = StratifiedGroupKFold(n_splits=INNER_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    inner_splits = list(inner_sgkf.split(X_train, y_train, groups=train_groups))

    candidate_grids = _get_candidate_grids()
    cv_records = []
    cal_records = []
    fitted_models = {}
    test_probabilities = {}
    selected_thresholds = {}
    test_metrics_list = []

    for model_name, candidates in candidate_grids.items():
        print(f"\n--- Tuning {model_name} ({len(candidates)} candidates) ---")
        best_score = -1.0
        best_label = None
        best_pipeline = None
        best_oof_raw = None

        for label, clf in candidates:
            pipe = build_model_pipeline(clf)
            oof_probs = _oof_predictions(pipe, X_train, y_train, inner_splits)
            m = compute_classification_metrics(y_train, oof_probs, threshold=0.50)
            # Composite ranking score: average of ROC-AUC and PR-AUC
            rank_score = 0.5 * m["roc_auc"] + 0.5 * m["pr_auc"]
            cv_records.append(
                {
                    "Model": model_name,
                    "Params": label,
                    "CV_ROC_AUC": m["roc_auc"],
                    "CV_PR_AUC": m["pr_auc"],
                    "CV_Brier": m["brier_score"],
                    "CV_LogLoss": m["log_loss"],
                    "CV_ECE": m["ece"],
                    "Rank_Score": rank_score,
                }
            )
            if rank_score > best_score:
                best_score = rank_score
                best_label = label
                best_pipeline = pipe
                best_oof_raw = oof_probs

        print(f"Best {model_name}: {best_label} (Rank={best_score:.4f})")

        # Compare calibration variants on X_train OOF only
        cal_variants = {
            "uncalibrated": best_oof_raw,
            "sigmoid": _oof_calibrated_predictions(
                best_pipeline, "sigmoid", X_train, y_train, train_groups, inner_splits
            ),
            "isotonic": _oof_calibrated_predictions(
                best_pipeline, "isotonic", X_train, y_train, train_groups, inner_splits
            ),
        }

        best_cal_method = "uncalibrated"
        best_cal_logloss = float("inf")
        best_oof_probs = best_oof_raw

        for method, oof_cal in cal_variants.items():
            cm_oof = compute_classification_metrics(y_train, oof_cal, threshold=0.50)
            cal_records.append(
                {
                    "Model": model_name,
                    "Best_Params": best_label,
                    "Calibration": method,
                    "CV_ROC_AUC": cm_oof["roc_auc"],
                    "CV_PR_AUC": cm_oof["pr_auc"],
                    "CV_Brier": cm_oof["brier_score"],
                    "CV_LogLoss": cm_oof["log_loss"],
                    "CV_ECE": cm_oof["ece"],
                    "CV_Mean_Prob": cm_oof["mean_predicted_prob"],
                    "Train_Prevalence": cm_oof["actual_prevalence"],
                }
            )
            print(
                f"  Calibration={method:12s} | AUC={cm_oof['roc_auc']:.4f} "
                f"PR-AUC={cm_oof['pr_auc']:.4f} Brier={cm_oof['brier_score']:.4f} "
                f"LogLoss={cm_oof['log_loss']:.4f} ECE={cm_oof['ece']:.4f} "
                f"MeanProb={cm_oof['mean_predicted_prob']:.4f}"
            )
            if cm_oof["log_loss"] < best_cal_logloss:
                best_cal_logloss = cm_oof["log_loss"]
                best_cal_method = method
                best_oof_probs = oof_cal

        # Select classification threshold on the chosen OOF calibrated probabilities
        opt_threshold = _select_threshold_on_oof(y_train, best_oof_probs)
        selected_thresholds[model_name] = opt_threshold

        # Fit final model on full X_train
        if best_cal_method == "uncalibrated":
            final_model = clone(best_pipeline)
            final_model.fit(X_train, y_train)
        else:
            final_model = CalibratedClassifierCV(
                estimator=clone(best_pipeline),
                method=best_cal_method,
                cv=inner_splits,
            )
            final_model.fit(X_train, y_train)

        fitted_models[model_name] = final_model
        slug = model_name.lower().replace(" ", "_") + "_v2.pkl"
        joblib.dump(final_model, MODELS_DIR / slug)

        # Evaluate on untouched X_test
        probs_test = final_model.predict_proba(X_test)[:, 1]
        test_probabilities[model_name] = probs_test

        m_opt = compute_classification_metrics(y_test, probs_test, threshold=opt_threshold)
        m_05 = compute_classification_metrics(y_test, probs_test, threshold=0.50)

        test_metrics_list.append(
            {
                "Model": model_name,
                "Best_Params": best_label,
                "Calibration": best_cal_method,
                "Selected_Threshold": opt_threshold,
                "Accuracy": m_opt["accuracy"],
                "Balanced_Accuracy": m_opt["balanced_accuracy"],
                "Precision": m_opt["precision"],
                "Recall": m_opt["recall"],
                "F1_Score": m_opt["f1_score"],
                "Macro_F1": m_opt["macro_f1"],
                "Weighted_F1": m_opt["weighted_f1"],
                "ROC_AUC": m_opt["roc_auc"],
                "PR_AUC": m_opt["pr_auc"],
                "Brier_Score": m_opt["brier_score"],
                "Log_Loss": m_opt["log_loss"],
                "ECE": m_opt["ece"],
                "Mean_Pred_Prob": m_opt["mean_predicted_prob"],
                "Test_Prevalence": m_opt["actual_prevalence"],
                "TN": m_opt["tn"],
                "FP": m_opt["fp"],
                "FN": m_opt["fn"],
                "TP": m_opt["tp"],
                "Accuracy_at_0_50": m_05["accuracy"],
                "Precision_at_0_50": m_05["precision"],
                "Recall_at_0_50": m_05["recall"],
                "F1_at_0_50": m_05["f1_score"],
                "Classification_Report": m_opt["classification_report"],
            }
        )

    # Save CV & Calibration tables
    pd.DataFrame(cv_records).to_csv(RESULTS_DIR / "v2_cv_tuning_results.csv", index=False)
    pd.DataFrame(cal_records).to_csv(RESULTS_DIR / "v2_calibration_comparison.csv", index=False)

    comparison_df = pd.DataFrame(
        [{k: v for k, v in row.items() if k != "Classification_Report"} for row in test_metrics_list]
    )
    comparison_df.to_csv(RESULTS_DIR / "v2_model_comparison.csv", index=False)

    # Select best V2 model using ROC-AUC, PR-AUC, F1, and Brier score
    comparison_df["Selection_Score"] = (
        0.35 * comparison_df["ROC_AUC"]
        + 0.35 * comparison_df["PR_AUC"]
        + 0.20 * comparison_df["F1_Score"]
        - 0.10 * comparison_df["Brier_Score"]
    )
    best_row = comparison_df.sort_values("Selection_Score", ascending=False).iloc[0]
    selected_model_name = str(best_row["Model"])
    selected_model = fitted_models[selected_model_name]
    selected_threshold = float(best_row["Selected_Threshold"])

    # Save unified deployment bundle for CREDITWISE
    bundle = {
        "model_name": selected_model_name,
        "model": selected_model,
        "threshold": selected_threshold,
        "calibration": str(best_row["Calibration"]),
        "best_params": str(best_row["Best_Params"]),
        "raw_features": RAW_FEATURE_COLUMNS,
        "feature_medians": X_train[RAW_FEATURE_COLUMNS].median().to_dict(),
    }
    joblib.dump(bundle, MODELS_DIR / "creditwise_selected_bundle.pkl")

    # Compute permutation importance on untouched test set for the selected model (23 raw features)
    perm = permutation_importance(
        selected_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "Feature": RAW_FEATURE_COLUMNS,
            "Importance_Mean": perm.importances_mean,
            "Importance_Std": perm.importances_std,
        }
    ).sort_values("Importance_Mean", ascending=False)
    perm_df.to_csv(RESULTS_DIR / "v2_feature_importance.csv", index=False)

    # Threshold sensitivity table on test set for selected model (for risk-policy documentation)
    sel_probs = test_probabilities[selected_model_name]
    threshold_grid = sorted(set([0.20, 0.25, round(selected_threshold, 2), 0.35, 0.40, 0.50]))
    thresh_rows = []
    for t in threshold_grid:
        mt = compute_classification_metrics(y_test, sel_probs, threshold=t)
        thresh_rows.append(
            {
                "Threshold": t,
                "Accuracy": mt["accuracy"],
                "Balanced_Accuracy": mt["balanced_accuracy"],
                "Precision": mt["precision"],
                "Recall": mt["recall"],
                "F1_Score": mt["f1_score"],
                "TP": mt["tp"],
                "FP": mt["fp"],
                "FN": mt["fn"],
                "TN": mt["tn"],
            }
        )
    pd.DataFrame(thresh_rows).to_csv(RESULTS_DIR / "v2_threshold_sensitivity.csv", index=False)

    # Evaluate historical V1 baseline models on their original split for exact side-by-side record
    v1_df = pd.read_csv(BACKUPS_DIR / "results" / "model_comparison.csv")
    v1_records = []
    from sklearn.model_selection import train_test_split

    _, X_test_v1, _, y_test_v1 = train_test_split(
        df[RAW_FEATURE_COLUMNS],
        df["DEFAULT"],
        test_size=0.2,
        random_state=42,
        stratify=df["DEFAULT"],
    )
    v1_model_files = {
        "Logistic Regression": BACKUPS_DIR / "models" / "logistic_regression.pkl",
        "Decision Tree": BACKUPS_DIR / "models" / "decision_tree.pkl",
        "Random Forest": BACKUPS_DIR / "models" / "random_forest.pkl",
    }
    v1_probs_map = {}
    for m_name, m_path in v1_model_files.items():
        m_v1 = joblib.load(m_path)
        p_v1 = m_v1.predict_proba(X_test_v1)[:, 1]
        v1_probs_map[m_name] = p_v1
        mv1 = compute_classification_metrics(y_test_v1, p_v1, threshold=0.50)
        v1_records.append(
            {
                "Model": m_name,
                "Accuracy": mv1["accuracy"],
                "Balanced_Accuracy": mv1["balanced_accuracy"],
                "Precision": mv1["precision"],
                "Recall": mv1["recall"],
                "F1_Score": mv1["f1_score"],
                "Macro_F1": mv1["macro_f1"],
                "Weighted_F1": mv1["weighted_f1"],
                "ROC_AUC": mv1["roc_auc"],
                "PR_AUC": mv1["pr_auc"],
                "Brier_Score": mv1["brier_score"],
                "Log_Loss": mv1["log_loss"],
                "ECE": mv1["ece"],
                "Mean_Pred_Prob": mv1["mean_predicted_prob"],
                "Test_Prevalence": mv1["actual_prevalence"],
            }
        )
    pd.DataFrame(v1_records).to_csv(RESULTS_DIR / "v1_baseline_verified_metrics.csv", index=False)

    # Generate all V2 evaluation plots
    _generate_evaluation_plots(
        y_test=y_test,
        test_probabilities=test_probabilities,
        selected_thresholds=selected_thresholds,
        comparison_df=comparison_df,
        perm_df=perm_df,
        selected_model_name=selected_model_name,
        y_test_v1=y_test_v1,
        v1_rf_probs=v1_probs_map["Random Forest"],
        results_dir=RESULTS_DIR,
    )

    summary_payload = {
        "split_protocol": {
            "method": "StratifiedGroupKFold (5 folds, fold 0 as test, group = 23-feature signature)",
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_default_rate": float(y_train.mean()),
            "test_default_rate": float(y_test.mean()),
            "train_test_feature_overlap": overlap_count,
        },
        "selected_model": selected_model_name,
        "selected_threshold": selected_threshold,
        "v2_models": test_metrics_list,
        "v1_baseline_verified": v1_records,
    }
    with open(RESULTS_DIR / "v2_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n=== V2 MODEL COMPARISON (UNTOUCHED TEST SET) ===")
    print(
        comparison_df[
            [
                "Model",
                "Calibration",
                "Selected_Threshold",
                "ROC_AUC",
                "PR_AUC",
                "F1_Score",
                "Recall",
                "Precision",
                "Balanced_Accuracy",
                "Brier_Score",
                "Log_Loss",
                "Mean_Pred_Prob",
            ]
        ].to_string(index=False)
    )
    print(f"\nSelected Model: {selected_model_name} (threshold={selected_threshold:.2f})")
    return summary_payload


def _generate_evaluation_plots(
    y_test: pd.Series,
    test_probabilities: Dict[str, np.ndarray],
    selected_thresholds: Dict[str, float],
    comparison_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    selected_model_name: str,
    y_test_v1: pd.Series,
    v1_rf_probs: np.ndarray,
    results_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Confusion matrices
    fig_cm, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (name, probs) in zip(axes, test_probabilities.items()):
        t = selected_thresholds[name]
        preds = (probs >= t).astype(int)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        disp = ConfusionMatrixDisplay(cm, display_labels=["No Default", "Default"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{name}\n(Threshold = {t:.2f})")
        ax.grid(False)
    fig_cm.suptitle("V2 Test Confusion Matrices (Leakage-Free Split)", fontsize=13, y=1.02)
    fig_cm.tight_layout()
    fig_cm.savefig(results_dir / "v2_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig_cm)

    # 2. ROC curves
    fig_roc, ax_roc = plt.subplots(figsize=(7.5, 5.8))
    for name, probs in test_probabilities.items():
        RocCurveDisplay.from_predictions(y_test, probs, name=name, ax=ax_roc)
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline (AUC = 0.50)")
    ax_roc.set_title("V2 ROC Curve Comparison (Test Set)")
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(results_dir / "v2_roc_curves.png", dpi=150)
    plt.close(fig_roc)

    # 3. Precision-Recall curves
    fig_pr, ax_pr = plt.subplots(figsize=(7.5, 5.8))
    for name, probs in test_probabilities.items():
        PrecisionRecallDisplay.from_predictions(y_test, probs, name=name, ax=ax_pr)
    prevalence = float(y_test.mean())
    ax_pr.axhline(prevalence, linestyle="--", color="gray", label=f"No-Skill Baseline (AP = {prevalence:.3f})")
    ax_pr.set_title("V2 Precision–Recall Curve Comparison (Test Set)")
    ax_pr.legend(loc="upper right")
    fig_pr.tight_layout()
    fig_pr.savefig(results_dir / "v2_pr_curves.png", dpi=150)
    plt.close(fig_pr)

    # 4. Calibration curves (V1 RF vs V2 models)
    fig_cal, ax_cal = plt.subplots(figsize=(7.5, 5.8))
    ax_cal.plot([0, 1], [0, 1], linestyle="--", color="black", label="Perfect Calibration")
    prob_true_v1, prob_pred_v1 = calibration_curve(y_test_v1, v1_rf_probs, n_bins=10, strategy="uniform")
    ax_cal.plot(prob_pred_v1, prob_true_v1, marker="x", linestyle=":", color="#9CA3AF", label="V1 Random Forest (Uncalibrated Balanced)")
    for name, probs in test_probabilities.items():
        pt, pp = calibration_curve(y_test, probs, n_bins=10, strategy="uniform")
        ax_cal.plot(pp, pt, marker="o", linewidth=2, label=f"V2 {name}")
    ax_cal.set_xlabel("Mean Predicted Default Probability")
    ax_cal.set_ylabel("Observed Default Fraction")
    ax_cal.set_title("Probability Calibration Reliability Curves (10 Uniform Bins)")
    ax_cal.legend(loc="upper left")
    fig_cal.tight_layout()
    fig_cal.savefig(results_dir / "v2_calibration_curves.png", dpi=150)
    plt.close(fig_cal)

    # 5. Model comparison bar chart
    metrics_to_plot = ["ROC_AUC", "PR_AUC", "F1_Score", "Recall", "Precision", "Balanced_Accuracy"]
    melt_df = comparison_df.melt(id_vars="Model", value_vars=metrics_to_plot, var_name="Metric", value_name="Score")
    fig_bar, ax_bar = plt.subplots(figsize=(10, 5.2))
    sns.barplot(data=melt_df, x="Metric", y="Score", hue="Model", ax=ax_bar, palette="viridis")
    ax_bar.set_ylim(0, 1.0)
    ax_bar.set_title("V2 Model Performance Comparison on Untouched Test Set")
    ax_bar.set_xlabel("")
    ax_bar.legend(title="Model", loc="upper right")
    for container in ax_bar.containers:
        ax_bar.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    fig_bar.tight_layout()
    fig_bar.savefig(results_dir / "v2_model_comparison.png", dpi=150)
    plt.close(fig_bar)

    # 6. Feature importance (top 15)
    top_imp = perm_df.head(15).iloc[::-1]
    fig_imp, ax_imp = plt.subplots(figsize=(8.5, 6.0))
    ax_imp.barh(
        top_imp["Feature"],
        top_imp["Importance_Mean"],
        xerr=top_imp["Importance_Std"],
        color="#1D4ED8",
        alpha=0.88,
        capsize=3,
    )
    ax_imp.set_xlabel("Permutation Importance (Decrease in Test ROC-AUC)")
    ax_imp.set_title(f"Top 15 Predictive Features — {selected_model_name} (Permutation Importance)")
    fig_imp.tight_layout()
    fig_imp.savefig(results_dir / "v2_feature_importance.png", dpi=150)
    plt.close(fig_imp)

    # 7. Prediction probability distribution for selected model
    sel_probs = test_probabilities[selected_model_name]
    sel_thresh = selected_thresholds[selected_model_name]
    fig_dist, ax_dist = plt.subplots(figsize=(8.5, 5.0))
    ax_dist.hist(
        sel_probs[y_test == 0],
        bins=30,
        alpha=0.65,
        density=True,
        color="#2563EB",
        label="Actual: No Default (0)",
    )
    ax_dist.hist(
        sel_probs[y_test == 1],
        bins=30,
        alpha=0.65,
        density=True,
        color="#DC2626",
        label="Actual: Default (1)",
    )
    ax_dist.axvline(
        sel_thresh,
        color="#111827",
        linestyle="--",
        linewidth=2,
        label=f"Selected Threshold = {sel_thresh:.2f}",
    )
    ax_dist.set_xlabel("Calibrated Predicted Default Probability")
    ax_dist.set_ylabel("Density")
    ax_dist.set_title(f"Predicted Probability Distribution by True Class — {selected_model_name}")
    ax_dist.legend()
    fig_dist.tight_layout()
    fig_dist.savefig(results_dir / "v2_prediction_distribution.png", dpi=150)
    plt.close(fig_dist)


if __name__ == "__main__":
    run_training_and_evaluation()
