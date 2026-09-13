"""CSI Multi-Domain Environment-Aware Sensing Dashboard.

Interactive Streamlit application displaying real-time outputs across 3 Core Sensing Branches:
1. HEALTH: HR/RR, Respiration Monitoring, Sleep Tracking, Apnea Alert
2. ACTIVITY: Walking, Sitting, Standing, Gesture Recognition, Gait Velocity
3. SAFETY: Fall Detection, Intrusion Warning, Human Presence, Emergency Trigger
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import time
import pandas as pd
import numpy as np
import streamlit as st

from csi_acquisition.collect_csi import load_csi_csv
from data.loaders.esp32_loader import ESP32Loader
from pipeline import run_csi_sensing_pipeline


st.set_page_config(
    page_title="Multi-Domain Wi-Fi CSI Sensing Prototype",
    page_icon="📡",
    layout="wide",
)

st.title("📡 ESP32 Multi-Domain Wi-Fi CSI Sensing System")
st.caption("Integrated Sensing Branches: ❤️ HEALTH | 🏃 ACTIVITY | 🛡️ SAFETY")

# Sidebar Controls
with st.sidebar:
    st.header("⚙️ System Configuration")

    data_source_mode = st.radio(
        "Data Source Mode",
        options=["Upload CSI CSV", "Held-Out ESP32 Sample Session", "Synthetic Demo Stream"],
        index=1,
    )

    csv_path_to_load = None
    metadata_dict = None
    csi_matrix = None

    if data_source_mode == "Upload CSI CSV":
        uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
        if uploaded_file:
            temp_path = ROOT / "scratch" / "_uploaded_csi.csv"
            temp_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path.write_bytes(uploaded_file.getvalue())
            csv_path_to_load = temp_path

    elif data_source_mode == "Held-Out ESP32 Sample Session":
        test_dir = ROOT / "data" / "raw" / "esp32" / "test"
        sample_sessions = [d for d in test_dir.glob("*") if d.is_dir()] if test_dir.exists() else []

        if sample_sessions:
            selected_sess = st.selectbox(
                "Select ESP32 Test Session",
                options=sample_sessions,
                format_func=lambda p: p.name,
            )
            csv_path_to_load = selected_sess / "csi_raw.csv"
        else:
            st.warning("No sample ESP32 sessions found in data/raw/esp32/test.")

    st.subheader("Model Inference Settings")
    use_ml_models = st.toggle("Use Data-Driven Trained ML Models", value=True)

    reliability_threshold = st.slider(
        "Reliability Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
    )

    subcarriers_select = st.slider("Subcarriers to Select", min_value=4, max_value=64, value=32, step=4)

# Load CSI Data
if csv_path_to_load and Path(csv_path_to_load).exists():
    loader = ESP32Loader()
    session = loader.load_session(csv_path_to_load)
    csi_matrix = session.amplitude
    metadata_dict = {
        "session_id": session.session_id,
        "subject_id": session.subject_id,
        "environment_id": session.environment_id,
        "domain": session.domain_category,
        "ground_truth_activity": session.activity_label,
        "ground_truth_health": session.health_state,
        "ground_truth_safety": session.safety_label,
        "timestamps": session.timestamps,
        "packet_ids": session.packet_ids,
        "rssi": session.rssi,
        "noise_floor": session.noise_floor,
    }
    st.success(f"Loaded Session `{session.session_id}` | Domain: **{session.domain_category}** | Ground Truth Activity: **{session.activity_label}** | Packets: {session.n_packets}")

else:
    if data_source_mode != "Synthetic Demo Stream":
        st.info("Using Built-in Multi-Domain CSI Stream for Demonstration.")

    rng = np.random.default_rng(42)
    t = np.linspace(0, 10, 300)
    data = []
    for i in range(32):
        breathing = 0.5 * np.sin(2 * np.pi * 0.25 * t + i * 0.05)
        gait = 2.0 * np.sin(2 * np.pi * 1.5 * t + i * 0.1)
        data.append(15.0 + breathing + gait + rng.normal(0, 0.2, 300))
    csi_matrix = np.array(data).T
    metadata_dict = {"session_id": "demo_synthetic_stream", "ground_truth_activity": "Walking", "domain": "MULTI_DOMAIN"}

# Run Pipeline
start_t = time.time()
result = run_csi_sensing_pipeline(
    csi_matrix,
    metadata=metadata_dict,
    fs=20.0,
    max_subcarriers=subcarriers_select,
    reliability_threshold=reliability_threshold,
    include_arrays=True,
    use_ml=use_ml_models,
)
inference_time_ms = (time.time() - start_t) * 1000.0

check = result["reliability_check"]
pred = result["prediction"]
quality = result["quality"]
rel_info = result["reliability"]
dash = result["dashboard"]

# Top Metrics Bar Across All 3 Domains
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Signal Quality", f"{result['quality_score']:.2f}", help="0-1 score from ML Quality Regressor")
c2.metric("Sensing Confidence", f"{result['confidence']:.2f}", help="Softmax probability output")
c3.metric("Reliability Score", f"{result['reliability_score']:.2f}", help="Calibrated selective classifier probability")
c4.metric("Pipeline Decision", check["decision"], delta="Accepted" if check["reliable"] else "Suppressed", delta_color="normal" if check["reliable"] else "inverse")
c5.metric("Latency", f"{inference_time_ms:.1f} ms")

st.divider()

# Emergency Alert Banner
if pred.get("emergency_alert", False):
    st.error("🚨 EMERGENCY ALERT TRIGGERED: Immediate attention required (Fall / Intrusion / Critical Motion)!")

# Main Decision Card
if check["reliable"]:
    st.success(f"### ✅ RELIABLE PREDICTION: `{pred['activity']}` (Confidence: {result['confidence']:.1%}) | Safety Status: `{pred.get('safety_status', 'SAFE')}`")
else:
    st.error(f"### 🛑 PREDICTION SUPPRESSED (Reliability Score: {rel_info['score']:.2f} < Threshold {check['threshold']:.2f})")
    st.warning("The reliability decision engine determined that current signal conditions are too uncertain to display the prediction.")
    for reason in dash["suppression_reasons"]:
        st.markdown(f"- ⚠️ **{reason}**")

# Multi-Domain Tabs
tab_health, tab_activity, tab_safety, tab_quality, tab_arch = st.tabs([
    "❤️ HEALTH DOMAIN",
    "🏃 ACTIVITY DOMAIN",
    "🛡️ SAFETY DOMAIN",
    "📊 SIGNAL QUALITY & CONTEXT",
    "🛠️ ARCHITECTURE & METRICS",
])

with tab_health:
    st.subheader("❤️ Health & Physiological Sensing")
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Heart Rate (HR)", f"{pred.get('heart_rate_bpm', 72.0)} BPM")
    h2.metric("Respiration Rate (RR)", f"{pred.get('respiration_rate_bpm', 15.0)} BPM")
    h3.metric("Sleep State", pred.get("sleep_state", "Awake / Active"))
    
    apnea_val = "⚠️ APNEA DETECTED" if pred.get("apnea_detected", False) else "Normal"
    h4.metric("Apnea Status", apnea_val, delta_color="inverse" if pred.get("apnea_detected", False) else "normal")

    st.caption(f"Note: {pred.get('vitals_disclaimer', 'Experimental signal estimate. Not a medical diagnostic device.')}")

with tab_activity:
    st.subheader("🏃 Human Activity & Motion Recognition")
    a1, a2, a3 = st.columns(3)
    a1.metric("Activity Classification", pred["activity"])
    a2.metric("Confidence", f"{result['confidence']:.1%}")
    a3.metric("Gait Speed", f"{pred.get('gait_speed_mps', 0.0)} m/s")

    if "class_probabilities" in pred:
        st.subheader("Per-Class Softmax Probabilities")
        probs = pred["class_probabilities"]
        prob_df = pd.DataFrame(list(probs.items()), columns=["Activity Class", "Probability"]).sort_values("Probability", ascending=False)
        st.bar_chart(prob_df.set_index("Activity Class"))

with tab_safety:
    st.subheader("🛡️ Safety & Intrusion Monitoring")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Safety Status", pred.get("safety_status", "SAFE"))
    s2.metric("Fall Detected", "YES 🚨" if pred.get("fall_detected", False) else "NO ✅")
    s3.metric("Intrusion Warning", "YES ⚠️" if pred.get("intrusion_detected", False) else "NO ✅")
    s4.metric("Human Presence", "PRESENT 👤" if pred.get("presence_detected", True) else "EMPTY ⭕")

with tab_quality:
    st.subheader("Signal Quality & Environmental Context")
    st.progress(result["quality_score"], text=f"Quality Score: {result['quality_score']:.4f}")
    q1, q2 = st.columns(2)
    with q1:
        st.json(quality["features"])
    with q2:
        st.json(result["human_environment"])

with tab_arch:
    st.subheader("Pipeline Stages & Diagnostics")
    st.write(" ➔ ".join(result["architecture"]))
    st.json(result["preprocessing"]["diagnostics"])
    
    st.subheader("Baseline vs ML Model Comparison")
    comp_df = pd.DataFrame([{
        "Metric": "Signal Quality Score",
        "Trained ML Model": f"{quality['score']:.4f}",
        "Baseline Formula": f"{quality['baseline_score']:.4f}",
    }, {
        "Metric": "Reliability Score",
        "Trained ML Model": f"{rel_info['score']:.4f}",
        "Baseline Formula": f"{rel_info['baseline_score']:.4f}",
    }])
    st.table(comp_df)

st.caption("ESP32 Multi-Domain Wi-Fi CSI Sensing System | Hardware Source: ESP32 CSI")
