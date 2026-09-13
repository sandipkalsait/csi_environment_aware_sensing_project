"""Evaluation Metrics Module for CSI Sensing System.

Computes comprehensive metrics:
- Activity Classification: Accuracy, Precision, Recall, Macro/Micro F1, Confusion Matrix
- Quality Model: MAE, RMSE, R²
- Selective Reliability: Selective Accuracy, Accepted Error Rate, Rejection Rate, Coverage
"""

from typing import Dict, Any, List, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def compute_classification_metrics(y_true: List[str], y_pred: List[str], classes: List[str]) -> Dict[str, Any]:
    """Compute classification metrics dictionary."""
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(prec), 4),
        "recall_macro": round(float(rec), 4),
        "f1_macro": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics for quality model."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def compute_reliability_metrics(y_true_correct: np.ndarray, reliability_decisions: np.ndarray) -> Dict[str, Any]:
    """Compute selective accuracy, accepted error rate, rejection rate, and coverage."""
    yt = np.asarray(y_true_correct, dtype=bool)
    dec = np.asarray(reliability_decisions, dtype=bool)

    total = len(yt)
    n_accepted = int(np.sum(dec))
    n_rejected = int(np.sum(~dec))

    coverage = float(n_accepted / total) if total > 0 else 0.0
    rejection_rate = float(n_rejected / total) if total > 0 else 0.0

    if n_accepted > 0:
        selective_accuracy = float(np.mean(yt[dec]))
        accepted_error_rate = float(1.0 - selective_accuracy)
    else:
        selective_accuracy = 0.0
        accepted_error_rate = 0.0

    unrestricted_accuracy = float(np.mean(yt)) if total > 0 else 0.0

    return {
        "unrestricted_accuracy": round(unrestricted_accuracy, 4),
        "selective_accuracy": round(selective_accuracy, 4),
        "accepted_error_rate": round(accepted_error_rate, 4),
        "coverage": round(coverage, 4),
        "rejection_rate": round(rejection_rate, 4),
        "total_samples": total,
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
    }
