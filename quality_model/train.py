"""Quality Model Training Script.

Trains the ML Signal Quality Model using controlled degraded versions of raw ESP32 CSI windows.
Evaluates on validation set and saves trained model artifact to models/quality/quality_model.joblib.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from quality_model.dataset import build_quality_dataset
from quality_model.model import CSIQualityModel


def train_quality_model(
    data_dir: Path = Path("data/raw/esp32"),
    model_output_dir: Path = Path("models/quality"),
) -> CSIQualityModel:
    """Train and save ML quality model."""
    print("=" * 60)
    print("TRAINING DATA-DRIVEN SIGNAL QUALITY MODEL")
    print("=" * 60)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = build_quality_dataset(data_dir)

    print(f"Dataset summary:")
    print(f"  Train samples: {X_train.shape[0]}")
    print(f"  Val samples:   {X_val.shape[0]}")
    print(f"  Test samples:  {X_test.shape[0]}")

    if X_train.shape[0] == 0:
        raise RuntimeError("No training data found in data/raw/esp32. Run dataset_generator.py first.")

    model = CSIQualityModel(n_estimators=100, max_depth=12, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate on Validation set
    val_preds = model.predict(X_val)
    val_mae = float(mean_absolute_error(y_val, val_preds))
    val_rmse = float(np.sqrt(mean_squared_error(y_val, val_preds)))
    val_r2 = float(r2_score(y_val, val_preds))

    print("\nValidation Performance Metrics:")
    print(f"  MAE:  {val_mae:.4f}")
    print(f"  RMSE: {val_rmse:.4f}")
    print(f"  R²:   {val_r2:.4f}")

    # Evaluate on Test set
    test_preds = model.predict(X_test)
    test_mae = float(mean_absolute_error(y_test, test_preds))
    test_rmse = float(np.sqrt(mean_squared_error(y_test, test_preds)))
    test_r2 = float(r2_score(y_test, test_preds))

    print("\nTest Performance Metrics (Held-out ESP32):")
    print(f"  MAE:  {test_mae:.4f}")
    print(f"  RMSE: {test_rmse:.4f}")
    print(f"  R²:   {test_r2:.4f}")

    # Save artifact & metrics
    model_output_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_output_dir / "quality_model.joblib"
    model.save(model_path)

    metrics = {
        "val_mae": val_mae,
        "val_rmse": val_rmse,
        "val_r2": val_r2,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "n_train_samples": int(X_train.shape[0]),
        "n_val_samples": int(X_val.shape[0]),
        "n_test_samples": int(X_test.shape[0]),
        "note": "Quality labels are generated from controlled degradation of real CSI.",
    }
    with open(model_output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Quality Model Training Complete] Artifact saved to {model_path}")
    return model


if __name__ == "__main__":
    train_quality_model()
