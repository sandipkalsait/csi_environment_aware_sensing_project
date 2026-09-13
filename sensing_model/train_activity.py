"""Activity Sensing Model Training Script.

Trains the ML Activity Recognition classifier using session-wise splits of raw ESP32 data.
Evaluates accuracy, macro F1, and confusion matrix on validation and held-out test sets.
Saves model artifact to models/sensing/activity_model.joblib.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from sensing_model.dataset import build_activity_dataset
from sensing_model.model import CSIActivityModel


def train_activity_model(
    data_dir: Path = Path("data/raw/esp32"),
    model_output_dir: Path = Path("models/sensing"),
) -> CSIActivityModel:
    """Train and save ML activity classifier."""
    print("=" * 60)
    print("TRAINING DATA-DRIVEN ACTIVITY SENSING MODEL")
    print("=" * 60)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = build_activity_dataset(data_dir)

    print(f"Dataset summary:")
    print(f"  Train windows: {X_train.shape[0]}")
    print(f"  Val windows:   {X_val.shape[0]}")
    print(f"  Test windows:  {X_test.shape[0]}")

    if X_train.shape[0] == 0:
        raise RuntimeError("No training data found. Run dataset_generator.py first.")

    model = CSIActivityModel(n_estimators=150, max_depth=12, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate on Validation set
    val_preds, val_confs, _ = model.predict(X_val)
    val_acc = float(accuracy_score(y_val, val_preds))
    val_prec, val_rec, val_f1, _ = precision_recall_fscore_support(y_val, val_preds, average="macro")

    print("\nValidation Performance Metrics:")
    print(f"  Accuracy:  {val_acc:.4f}")
    print(f"  Precision: {float(val_prec):.4f}")
    print(f"  Recall:    {float(val_rec):.4f}")
    print(f"  F1 Score:  {float(val_f1):.4f}")

    # Evaluate on Held-out Test set
    test_preds, test_confs, _ = model.predict(X_test)
    test_acc = float(accuracy_score(y_test, test_preds))
    test_prec, test_rec, test_f1, _ = precision_recall_fscore_support(y_test, test_preds, average="macro")
    cm = confusion_matrix(y_test, test_preds, labels=model.classes_)

    print("\nHeld-Out ESP32 Test Set Performance Metrics:")
    print(f"  Accuracy:  {test_acc:.4f}")
    print(f"  Precision: {float(test_prec):.4f}")
    print(f"  Recall:    {float(test_rec):.4f}")
    print(f"  F1 Score:  {float(test_f1):.4f}")
    print("\nConfusion Matrix:")
    print(f"Classes: {model.classes_}")
    print(cm)

    # Save model artifact and metrics
    model_output_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_output_dir / "activity_model.joblib"
    model.save(model_path)

    metrics = {
        "val_accuracy": val_acc,
        "val_f1_macro": float(val_f1),
        "test_accuracy": test_acc,
        "test_f1_macro": float(test_f1),
        "classes": model.classes_,
        "confusion_matrix": cm.tolist(),
        "n_train": int(X_train.shape[0]),
        "n_val": int(X_val.shape[0]),
        "n_test": int(X_test.shape[0]),
    }
    with open(model_output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Activity Model Training Complete] Artifact saved to {model_path}")
    return model


if __name__ == "__main__":
    train_activity_model()
