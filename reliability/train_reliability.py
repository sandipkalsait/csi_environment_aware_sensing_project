"""Reliability Model Training Script.

Trains the ML Reliability Meta-Classifier using validation set predictions.
Optimizes the selective decision threshold to achieve target selective accuracy.
Evaluates coverage, selective precision, and rejection rate on held-out test set.
Saves model artifact to models/reliability/reliability_model.joblib.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import numpy as np

from reliability.dataset import build_reliability_dataset
from reliability.model import CSIReliabilityModel


def train_reliability_model(
    data_dir: Path = Path("data/raw/esp32"),
    model_output_dir: Path = Path("models/reliability"),
) -> CSIReliabilityModel:
    """Train and save ML reliability model."""
    print("=" * 60)
    print("TRAINING DATA-DRIVEN RELIABILITY MODEL")
    print("=" * 60)

    # Build dataset from validation set (for training meta-reliability)
    X_val, y_val_correct = build_reliability_dataset(data_dir, split="validation")
    # Build dataset from held-out test set (for evaluation)
    X_test, y_test_correct = build_reliability_dataset(data_dir, split="test")

    print(f"Reliability dataset summary:")
    print(f"  Val samples:  {X_val.shape[0]}")
    print(f"  Test samples: {X_test.shape[0]}")

    if X_val.shape[0] == 0:
        raise RuntimeError("No validation data found for reliability training.")

    model = CSIReliabilityModel(threshold=0.60)
    model.fit(X_val, y_val_correct, threshold=0.60)

    # Tune threshold on Validation Set
    val_scores = model.predict_reliability_score(X_val)
    best_thresh = 0.60
    best_selective_acc = 0.0

    for thresh in np.arange(0.40, 0.90, 0.05):
        accepted_mask = val_scores >= thresh
        if np.sum(accepted_mask) > 0:
            sel_acc = np.mean(y_val_correct[accepted_mask])
            if sel_acc > best_selective_acc:
                best_selective_acc = sel_acc
                best_thresh = float(thresh)

    model.threshold = best_thresh
    print(f"\nOptimal Validation Threshold: {best_thresh:.2f} (Selective Acc: {best_selective_acc:.4f})")

    # Evaluate on Held-Out Test set
    test_scores, test_decisions = model.evaluate_reliability(X_test)
    total_test = len(y_test_correct)
    accepted_mask = test_decisions
    rejected_mask = ~test_decisions

    n_accepted = int(np.sum(accepted_mask))
    n_rejected = int(np.sum(rejected_mask))
    coverage = float(n_accepted / total_test) if total_test > 0 else 0.0
    rejection_rate = float(n_rejected / total_test) if total_test > 0 else 0.0

    if n_accepted > 0:
        selective_accuracy = float(np.mean(y_test_correct[accepted_mask]))
        accepted_error_rate = 1.0 - selective_accuracy
    else:
        selective_accuracy = 0.0
        accepted_error_rate = 0.0

    unrestricted_accuracy = float(np.mean(y_test_correct)) if total_test > 0 else 0.0

    print("\nHeld-Out ESP32 Test Set Reliability Performance:")
    print(f"  Unrestricted Accuracy:      {unrestricted_accuracy:.4f}")
    print(f"  Accepted Predictions:       {n_accepted} / {total_test}")
    print(f"  Coverage:                   {coverage:.4f}")
    print(f"  Rejection Rate:             {rejection_rate:.4f}")
    print(f"  Selective Accuracy (Show):  {selective_accuracy:.4f}")
    print(f"  Selective Error Rate:       {accepted_error_rate:.4f}")

    # Save model artifact & metrics
    model_output_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_output_dir / "reliability_model.joblib"
    model.save(model_path)

    metrics = {
        "optimal_threshold": best_thresh,
        "unrestricted_accuracy": unrestricted_accuracy,
        "selective_accuracy": selective_accuracy,
        "selective_error_rate": accepted_error_rate,
        "coverage": coverage,
        "rejection_rate": rejection_rate,
        "n_test": total_test,
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
    }
    with open(model_output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Reliability Model Training Complete] Artifact saved to {model_path}")
    return model


if __name__ == "__main__":
    train_reliability_model()
