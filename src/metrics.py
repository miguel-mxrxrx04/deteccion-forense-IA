"""
Forensic classification metrics:
  - AUC-ROC
  - PR-AUC (Average Precision)
  - Balanced Accuracy
  - F1-Score, Precision, Recall
  - Equal Error Rate (EER) and optimal EER decision threshold
  - Confusion Matrix (TN, FP, FN, TP)
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, float]:
    """
    Compute Equal Error Rate (EER): the operating point where False Positive Rate (FPR)
    equals False Negative Rate (FNR = 1 - TPR).
    Lower EER indicates a stronger forensic detector.

    Returns:
        (eer, eer_threshold)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    eer_threshold = float(thresholds[idx])
    return eer, eer_threshold


def compute_forensic_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute full suite of binary forensic detection metrics."""
    y_true = np.asarray(y_true).astype(int)
    y_probs = np.asarray(y_probs).astype(float)
    y_pred = (y_probs >= threshold).astype(int)

    unique_classes = np.unique(y_true)
    has_both = len(unique_classes) == 2

    auc_roc = float(roc_auc_score(y_true, y_probs)) if has_both else float("nan")
    ap = float(average_precision_score(y_true, y_probs)) if has_both else float("nan")
    eer, eer_thr = compute_eer(y_true, y_probs) if has_both else (float("nan"), threshold)

    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if has_both else float((y_pred == y_true).mean())
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "auc_roc": auc_roc,
        "pr_auc": ap,
        "balanced_accuracy": bal_acc,
        "f1_score": f1,
        "precision": precision,
        "recall": recall,
        "eer": eer,
        "eer_threshold": eer_thr,
        "threshold": threshold,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "num_samples": int(len(y_true)),
    }
