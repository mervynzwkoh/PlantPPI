"""Unified evaluation metrics and published benchmark baselines."""

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)


DEEPARAPPI_BASELINES = {
    "Task1": {
        "Description": "DeepAraPPI C1 Partition (Random 80/20 Reference)",
        "RCNN": 0.925,
        "Domain2vec": 0.868,
        "GO2vec": 0.939,
        "DeepAraPPI": 0.965,
    },
    "Task2": {
        "Description": "DeepAraPPI C2 Test Set: One Unseen Protein (Medium Difficulty)",
        "RCNN": 0.746,
        "Domain2vec": 0.780,
        "GO2vec": 0.871,
        "DeepAraPPI": 0.897,
    },
    "Task3": {
        "Description": "DeepAraPPI C3 Test Set: Both Unseen Proteins (High Difficulty)",
        "RCNN": 0.481,
        "Domain2vec": 0.681,
        "GO2vec": 0.803,
        "DeepAraPPI": 0.825,
    },
    "Task4_Rice": {
        "Description": "DeepAraPPI Oryza sativa Cross-Species Generalization",
        "RCNN": 0.248,
        "Domain2vec": 0.279,
        "GO2vec": 0.265,
        "DeepAraPPI": 0.305,
    },
}

ESMARAPPI_BASELINES = {
    "ESM_C2": {
        "Description": "ESMAraPPI C2 Test Set (One Unseen Protein, 37,444 pairs)",
        "ESMAraPPI": 0.834,
        "DeepAraPPI": 0.871,
        "TAGPPI": 0.700,
        "PIPR": 0.588,
        "RAPPPID": 0.516,
        "D-SCRIPT": 0.292,
    },
    "ESM_C3": {
        "Description": "ESMAraPPI C3 Test Set (Both Unseen Proteins, 8,866 pairs)",
        "ESMAraPPI": 0.810,
        "DeepAraPPI": 0.785,
        "TAGPPI": 0.554,
        "PIPR": 0.387,
        "RAPPPID": 0.371,
        "D-SCRIPT": 0.291,
    },
}


def compute_metrics(y_true, y_score, threshold: float = 0.5) -> Dict[str, float]:
    """Compute ranking, threshold-dependent, and Top-K PPI evaluation metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    idx_list = np.argsort(-y_score)
    gt_sorted = y_true[idx_list]
    top10 = float(np.sum(gt_sorted[:10]) / min(10, len(gt_sorted))) if len(gt_sorted) else 0.0
    top20 = float(np.sum(gt_sorted[:20]) / min(20, len(gt_sorted))) if len(gt_sorted) else 0.0
    top50 = float(np.sum(gt_sorted[:50]) / min(50, len(gt_sorted))) if len(gt_sorted) else 0.0

    auprc = float(average_precision_score(y_true, y_score))
    precision_arr, recall_arr, thresh_arr = precision_recall_curve(y_true, y_score)
    auc_pr_trapz = float(auc(recall_arr, precision_arr))

    try:
        auroc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        auroc = float("nan")

    y_pred = (y_score > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))

    f1_scores = np.divide(
        2 * (precision_arr * recall_arr),
        (precision_arr + recall_arr),
        out=np.zeros_like(precision_arr),
        where=(precision_arr + recall_arr) != 0,
    )
    best_idx = int(np.argmax(f1_scores))
    best_f1 = float(f1_scores[best_idx])
    best_thresh = float(thresh_arr[best_idx]) if best_idx < len(thresh_arr) else 0.5

    return {
        "AUPRC": auprc,
        "AUC_PR_Trapz": auc_pr_trapz,
        "AUROC": auroc,
        "Accuracy": accuracy,
        "Precision": precision,
        "Sensitivity_Recall": sensitivity,
        "Specificity": specificity,
        "F1_Score": f1,
        "MCC": mcc,
        "Top10": top10,
        "Top20": top20,
        "Top50": top50,
        "Best_Threshold": best_thresh,
        "Best_F1": best_f1,
        "Total_Samples": int(len(y_true)),
        "Positive_Samples": int(np.sum(y_true)),
        "Negative_Samples": int(len(y_true) - np.sum(y_true)),
    }
