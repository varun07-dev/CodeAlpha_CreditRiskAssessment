"""Independent mathematical and scikit-learn evaluation metric computation."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with uniform probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_classification_metrics(
    y_true,
    y_prob,
    threshold: float = 0.5,
) -> Dict:
    """Calculate classification and probability calibration metrics from continuous probabilities.

    Cross-checks explicit TP/TN/FP/FN definitions against scikit-learn implementations.
    Positive class is DEFAULT = 1.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    total = tn + fp + fn + tp

    # Explicit formula verification
    acc_formula = (tp + tn) / total if total > 0 else 0.0
    prec_formula = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_formula = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_formula = (
        2.0 * (prec_formula * rec_formula) / (prec_formula + rec_formula)
        if (prec_formula + rec_formula) > 0
        else 0.0
    )
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bal_acc_formula = 0.5 * (rec_formula + specificity)

    acc_sk = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_sk = float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    rec_sk = float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    f1_sk = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    bal_acc_sk = float(balanced_accuracy_score(y_true_arr, y_pred_arr))

    assert np.isclose(acc_formula, acc_sk, atol=1e-12), "Accuracy mismatch"
    assert np.isclose(prec_formula, prec_sk, atol=1e-12), "Precision mismatch"
    assert np.isclose(rec_formula, rec_sk, atol=1e-12), "Recall mismatch"
    assert np.isclose(f1_formula, f1_sk, atol=1e-12), "F1 mismatch"
    assert np.isclose(bal_acc_formula, bal_acc_sk, atol=1e-12), "Balanced accuracy mismatch"

    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))
    logloss = float(log_loss(y_true_arr, np.clip(y_prob_arr, 1e-15, 1.0 - 1e-15)))
    ece = compute_ece(y_true_arr, y_prob_arr, n_bins=10)
    mean_pred_prob = float(y_prob_arr.mean())
    actual_prevalence = float(y_true_arr.mean())

    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=[0, 1],
        target_names=["No Default (0)", "Default (1)"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "threshold": float(threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": acc_sk,
        "precision": prec_sk,
        "recall": rec_sk,
        "f1_score": f1_sk,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": bal_acc_sk,
        "specificity": float(specificity),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "log_loss": logloss,
        "ece": ece,
        "mean_predicted_prob": mean_pred_prob,
        "actual_prevalence": actual_prevalence,
        "classification_report": report_dict,
    }
