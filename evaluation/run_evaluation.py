"""Master System Evaluation Script.

Evaluates and compares:
1. Baseline Sensing (Unrestricted model output)
2. Confidence-Only Filtering
3. Quality + Confidence Thresholding
4. Data-Driven Reliability-Aware System

Runs against held-out ESP32 test sessions across clean and degraded CSI conditions.
Generates evaluation_report.json and prints comparative performance table.
"""

import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import numpy as np
import pandas as pd

from data.loaders.esp32_loader import ESP32Loader
from preprocessing.window_builder import CSIWindowBuilder
from quality_model.degradation import apply_controlled_degradation
from pipeline import run_csi_sensing_pipeline
from evaluation.metrics import compute_classification_metrics, compute_reliability_metrics


def run_full_evaluation(
    data_dir: Path = Path("data/raw/esp32/test"),
    output_dir: Path = Path("evaluation"),
) -> Dict[str, Any]:
    """Execute end-to-end evaluation benchmark."""
    print("=" * 70)
    print("ESP32 HELD-OUT TEST SET EVALUATION BENCHMARK")
    print("=" * 70)

    loader = ESP32Loader()
    window_builder = CSIWindowBuilder(window_size=100, stride=100)

    if not data_dir.exists():
        raise FileNotFoundError(f"Test directory not found at {data_dir}. Run dataset_generator.py first.")

    session_dirs = [d for d in data_dir.glob("*") if d.is_dir()]
    print(f"Loaded {len(session_dirs)} held-out ESP32 test sessions.")

    records = []

    for sess_dir in session_dirs:
        csv_path = sess_dir / "csi_raw.csv"
        if not csv_path.exists():
            continue

        session = loader.load_session(csv_path)
        ground_truth = session.activity_label
        windows, _ = window_builder.create_session_windows(session)

        for win in windows:
            degradations = [
                ("Clean", 0.0, 0.0, 0.0, 0.0),
                ("Mild Noise", 0.4, 0.0, 0.0, 0.0),
                ("Moderate Degradation", 1.2, 0.04, 0.10, 0.04),
                ("Severe Corruption", 2.2, 0.08, 0.25, 0.08),
            ]

            for condition, noise, outlier, drop, miss in degradations:
                corrupted, true_q, _ = apply_controlled_degradation(
                    win,
                    noise_level=noise,
                    outlier_prob=outlier,
                    packet_drop_prob=drop,
                    missing_ratio=miss,
                )

                res = run_csi_sensing_pipeline(corrupted, reliability_threshold=0.60, use_ml=True)

                pred_activity = res["prediction"]["activity"]
                confidence = res["confidence"]
                quality_score = res["quality_score"]
                reliability_score = res["reliability_score"]
                reliable = res["reliability_check"]["reliable"]

                is_correct = (pred_activity == ground_truth)

                records.append({
                    "condition": condition,
                    "ground_truth": ground_truth,
                    "pred_activity": pred_activity,
                    "is_correct": is_correct,
                    "quality_score": quality_score,
                    "confidence": confidence,
                    "reliability_score": reliability_score,
                    "reliable": reliable,
                    "show_conf_only": (confidence >= 0.60),
                    "show_qual_conf": (quality_score >= 0.50 and confidence >= 0.60),
                })

    df = pd.DataFrame(records)
    print(f"Evaluated {len(df)} total test window instances.")

    # 1. Baseline Sensing Model (Unrestricted)
    base_acc = float(df["is_correct"].mean())

    # 2. Confidence-Only Filtering
    conf_mask = df["show_conf_only"]
    conf_cov = float(conf_mask.mean())
    conf_acc = float(df[conf_mask]["is_correct"].mean()) if conf_mask.sum() > 0 else 0.0

    # 3. Quality + Confidence Filtering
    qc_mask = df["show_qual_conf"]
    qc_cov = float(qc_mask.mean())
    qc_acc = float(df[qc_mask]["is_correct"].mean()) if qc_mask.sum() > 0 else 0.0

    # 4. Data-Driven Reliability Model
    rel_mask = df["reliable"]
    rel_cov = float(rel_mask.mean())
    rel_acc = float(df[rel_mask]["is_correct"].mean()) if rel_mask.sum() > 0 else 0.0
    rel_err = float(1.0 - rel_acc) if rel_mask.sum() > 0 else 0.0

    print("\n" + "=" * 70)
    print("COMPARATIVE EVALUATION SUMMARY")
    print("=" * 70)

    summary_data = [
        {"Strategy": "1. Unrestricted Baseline Sensing", "Coverage": "100.0%", "Accuracy (Accepted)": f"{base_acc:.1%}", "Error Rate (Accepted)": f"{1.0 - base_acc:.1%}"},
        {"Strategy": "2. Confidence-Only Filtering (Conf >= 0.60)", "Coverage": f"{conf_cov:.1%}", "Accuracy (Accepted)": f"{conf_acc:.1%}", "Error Rate (Accepted)": f"{1.0 - conf_acc:.1%}"},
        {"Strategy": "3. Quality + Confidence Filtering", "Coverage": f"{qc_cov:.1%}", "Accuracy (Accepted)": f"{qc_acc:.1%}", "Error Rate (Accepted)": f"{1.0 - qc_acc:.1%}"},
        {"Strategy": "4. Data-Driven Reliability Model (Target)", "Coverage": f"{rel_cov:.1%}", "Accuracy (Accepted)": f"{rel_acc:.1%}", "Error Rate (Accepted)": f"{rel_err:.1%}"},
    ]

    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dict = {
        "total_test_windows": len(df),
        "unrestricted_baseline_accuracy": base_acc,
        "confidence_filtering": {"coverage": conf_cov, "accuracy": conf_acc},
        "quality_confidence_filtering": {"coverage": qc_cov, "accuracy": qc_acc},
        "reliability_system": {"coverage": rel_cov, "selective_accuracy": rel_acc, "accepted_error_rate": rel_err},
    }

    with open(output_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)

    print(f"\n[Evaluation Complete] Saved report to {output_dir / 'evaluation_report.json'}")
    return report_dict


if __name__ == "__main__":
    run_full_evaluation()
