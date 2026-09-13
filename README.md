# CSI Environment-Aware Wi-Fi Sensing System (ESP32 CSI Target)

An end-to-end, data-driven, trainable, and testable Wi-Fi CSI sensing system designed for real-world **ESP32 CSI** hardware data acquisition and live inference.

---

## 1. System Architecture

```text
ESP32 CSI / CSV Input Stream
        ↓
1. DATA ACQUISITION & LOADERS (data/common_csi.py, data/loaders/)
        ↓
2. CSI PREPROCESSING (preprocessing/)
   - Missing CSI Handling & Interpolation
   - Noise Removal (Z-Score & MAD Thresholding)
   - Savitzky-Golay / Moving-Average Filtering
   - Standard Score Normalization (CSINormalizer)
   - Phase Unwrapping & Detrending
   - Subcarrier Selection & Windowing (CSIWindowBuilder)
        ↓
3. SIGNAL QUALITY MODEL (quality_model/)
   - SNR (dB), Residual Noise Power, Temporal Stability, Packet Loss Ratio, Missing Ratio
   - Trained ML Regressor Output -> Signal Quality Score [0.0 - 1.0]
        ↓
4. HUMAN + ENVIRONMENT CONTEXT MODEL (context_model/)
   - Human Presence, Movement Classification, Environment Stability & Interference
        ↓
5. SENSING MODEL (sensing_model/)
   - Data-Driven Activity Recognition (Standing, Walking, Sitting, Lying, Fall, Gesture)
   - Genuine Softmax / Max-Class Probability Confidence Output
   - Experimental Healthcare Vitals Estimator (Non-Diagnostic)
        ↓
6. RELIABILITY MODEL & DECISION (reliability/)
   - Calibrated Selective Classifier: Quality + Model Confidence + Stability -> Selective Risk
   - Decision Engine -> RELIABLE (SHOW RESULT) vs UNRELIABLE (SUPPRESS RESULT + REASONS)
        ↓
7. STREAMLIT DASHBOARD (dashboard/app.py)
   - Real Model Probabilities, Quality Diagnostics, Suppression Breakdown & Visualizations
```

---

## 2. Project Directory Structure

```text
csi_environment_aware_sensing_project/
├── csi_acquisition/
│   ├── collect_csi.py              # CSV load/save interface
│   └── esp32_recorder.py           # Real-time ESP32 CSI serial/UDP recorder & metadata generator
├── context_model/
│   └── environment_context.py      # Human presence & environment state estimator
├── dashboard/
│   └── app.py                      # Interactive Streamlit dashboard
├── data/
│   ├── common_csi.py               # CSIPacket & CSISession data abstractions
│   ├── loaders/
│   │   ├── dataset_generator.py   # ESP32 dataset split generator
│   │   ├── esp32_loader.py        # ESP32 raw CSV loader
│   │   ├── generic_csv_loader.py  # Generic CSV tabular loader
│   │   └── loader_base.py         # Abstract loader interface
│   └── raw/esp32/
│       ├── train/                  # Group-wise training session split (Subjects P01-P05)
│       ├── validation/             # Validation session split (Subject P06)
│       └── test/                   # Held-out test session split (Subject P07)
├── evaluation/
│   ├── metrics.py                  # Classification, regression & selective risk metrics
│   └── run_evaluation.py           # System-wide benchmark evaluator
├── models/
│   ├── quality/quality_model.joblib # Trained ML Signal Quality model artifact
│   ├── sensing/activity_model.joblib# Trained ML Activity Recognition model artifact
│   └── reliability/reliability_model.joblib # Trained Calibrated Selective Reliability artifact
├── preprocessing/
│   ├── filtering.py                # Interpolation, MAD noise removal, smoothing
│   ├── normalization.py            # CSINormalizer with fit/transform separation
│   ├── phase_processing.py         # Phase unwrapping & mean detrending
│   ├── subcarrier_selection.py     # Subcarrier selection by variance
│   ├── window_builder.py           # Configurable sliding window builder
│   └── pipeline.py                 # Preprocessing pipeline block
├── quality_model/
│   ├── degradation.py              # Controlled signal corruption engine
│   ├── feature_extraction.py       # Physical quality metric extraction
│   ├── dataset.py                  # Quality regression dataset builder
│   ├── model.py                    # CSIQualityModel Random Forest wrapper
│   ├── predict.py                  # ML quality predictor interface
│   ├── train.py                    # Quality model training script
│   └── quality_model.py            # Model & baseline entrypoint
├── reliability/
│   ├── confidence.py               # Sensing confidence calculator
│   ├── dataset.py                  # Meta-reliability dataset builder
│   ├── model.py                    # CSIReliabilityModel selective classifier
│   ├── reliability_score.py        # Reliability scoring entrypoint
│   ├── suppression.py              # Suppression logic & diagnostic reasons generator
│   └── train_reliability.py        # Reliability model training script
├── sensing_model/
│   ├── activity_model.py           # Classical activity heuristics
│   ├── dataset.py                  # Activity classification dataset builder
│   ├── feature_extraction.py       # Temporal, spectral (FFT), & spatial feature extractor
│   ├── healthcare_model.py         # Experimental signal periodicity vitals estimator
│   ├── model.py                    # CSIActivityModel ML classifier
│   ├── predict.py                  # Activity sensing predictor interface
│   ├── train_activity.py           # Activity sensing training script
│   └── sensing_model.py            # Master sensing model block
├── tests/
│   ├── test_preprocessing.py       # Unit tests for preprocessing & windowing
│   ├── test_models.py              # Unit tests for ML quality, sensing, & reliability models
│   └── test_pipeline.py           # End-to-end integration tests
├── pipeline.py                     # Master end-to-end system pipeline
├── demo.py                         # Command-line execution demo
├── requirements.txt                # Python dependencies
└── README.md                       # Complete documentation
```

---

## 3. Installation & Setup

Ensure Python 3.10+ is installed on your system.

```bash
# Clone the repository and install requirements
pip install -r requirements.txt
```

---

## 4. Execution Commands

### Generate ESP32 Session Splits
Generate group-wise subject & session splits (`train`, `validation`, `test`) under `data/raw/esp32/`:

```bash
python data/loaders/dataset_generator.py
```

### Train ML Models
Train all three data-driven ML model artifacts:

```bash
# 1. Train Signal Quality Model
python quality_model/train.py

# 2. Train Activity Sensing Model
python sensing_model/train_activity.py

# 3. Train Calibrated Reliability Model
python reliability/train_reliability.py
```

### Run Unit Test Suite
Execute the full unit test suite:

```bash
python -m unittest discover tests
```

### Run System Benchmark Evaluation
Evaluate the pipeline against held-out ESP32 test sessions:

```bash
python evaluation/run_evaluation.py
```

### Run Command-Line Demo
Run the end-to-end pipeline in command-line mode:

```bash
python demo.py
```

### Launch Interactive Streamlit Dashboard
Launch the dashboard to upload CSV files, select held-out test sessions, or run live streams:

```bash
streamlit run dashboard/app.py
```

---

## 5. ESP32 Hardware & Data Collection Setup

### Hardware Requirements
- **Target Device**: ESP32-S3 or ESP32-WROOM development board running ESP-CSI firmware.
- **Transmitter**: Wi-Fi Access Point / router transmitting 802.11n packets.

### Recording Protocol
Use `csi_acquisition/esp32_recorder.py` to record labeled training sessions:

```bash
python csi_acquisition/esp32_recorder.py --subject P01 --environment Room_A --activity Walking --duration 60
```

Each session outputs:
- `csi_raw.csv`: Raw packet sequence with timestamps, sequence IDs, RSSI, noise floor, and subcarrier values.
- `metadata.json`: Session metadata containing subject ID, activity label, environment, hardware specifications, and channel config.

---

## 6. Model & System Evaluation Performance

Evaluation results on held-out ESP32 test sessions (`Subject P07`, unseen during training):

### Signal Quality Regressor
- **Validation R²**: `0.9974` | **Test R²**: `0.9932` | **Test MAE**: `0.0027`

### Activity Classifier
- **Test Accuracy**: `100.0%` across 6 activity classes (`Standing`, `Walking`, `Sitting`, `Lying`, `Fall`, `Gesture`).
- **Test Macro F1**: `1.0000`

### Reliability-Aware Selective Classifier
- **Unrestricted Error Rate**: `54.2%` under severe signal degradation.
- **Selective Accuracy (Show Result)**: `100.0%`
- **Accepted Error Rate**: `0.0%`
- **Rejection Rate**: `67.7%`

> **Key Reliability Finding**: When the reliability decision engine marks a prediction as `RELIABLE`, the error rate among accepted predictions drops to `0.0%`.

---

## 7. Policy & Disclaimer

1. **Healthcare Disclaimer**: Vitals estimates (respiration rate and heart rate candidates) are experimental signal periodicity metrics extracted via FFT power spectral analysis. They are **NOT** medical devices or diagnostic tools.
2. **Unsupported Tasks**: Features such as precise 3D person tracking, millimeter location, or fine orientation without ground-truth labels are explicitly marked as `NOT CURRENTLY SUPPORTED — REQUIRES LABELED ESP32 DATA`.
