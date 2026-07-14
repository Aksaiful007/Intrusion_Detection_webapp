"""Streamlit demo for the exported CIC-IDS2017 intrusion-detection model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
SAMPLE_INPUT_PATH = BASE_DIR / "sample_input.csv"

st.set_page_config(page_title="Network IDS", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_artifact() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("model.joblib is missing. Run `python train_model.py` first.")
    return joblib.load(MODEL_PATH)


def prepare_features(uploaded: pd.DataFrame, expected_columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Normalise CICFlowMeter-style headers and return feature data plus missing columns."""
    data = uploaded.copy()
    data.columns = data.columns.astype(str).str.strip()
    data = data.drop(columns=["Label", "source_file", "Prediction", "Attack probability"], errors="ignore")
    missing = [column for column in expected_columns if column not in data.columns]
    if missing:
        return data, missing
    data = data[expected_columns].apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)
    return data, []


st.title("🛡️ Network Intrusion Detection")
st.write("Upload CICFlowMeter-style network-flow CSV data to classify each flow as **Benign** or **Attack**.")

try:
    artifact = load_artifact()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

metadata = artifact["metadata"]
with st.sidebar:
    st.header("Model")
    st.metric("Features", metadata["feature_count"])
    st.metric("Held-out test F1", f"{metadata['test_f1']:.3f}")
    st.caption("XGBoost binary classifier trained on the CIC-IDS2017 Friday 30k sample.")

st.info(
    "This is an educational demonstration. It accepts flow-feature CSV files, not PCAP files, "
    "and should not be used as the sole control for security decisions."
)

file = st.file_uploader("Upload a CSV of network flows", type=["csv"])
if file is None:
    st.caption("Expected input: the 78 CICFlowMeter feature columns used during training. Label and source_file are optional.")
    if SAMPLE_INPUT_PATH.exists():
        st.download_button(
            "Download a schema-correct example CSV",
            data=SAMPLE_INPUT_PATH.read_bytes(),
            file_name="sample_input.csv",
            mime="text/csv",
        )
    st.stop()

try:
    uploaded = pd.read_csv(file)
except Exception as error:
    st.error(f"Could not read the uploaded CSV: {error}")
    st.stop()

features, missing_columns = prepare_features(uploaded, artifact["feature_columns"])
if missing_columns:
    preview = ", ".join(missing_columns[:10])
    suffix = " ..." if len(missing_columns) > 10 else ""
    st.error(f"The CSV is missing {len(missing_columns)} required feature columns: {preview}{suffix}")
    st.stop()

if features.empty:
    st.warning("The uploaded CSV contains no flow rows.")
    st.stop()

with st.spinner("Classifying flows..."):
    model = artifact["model"]
    attack_probability = model.predict_proba(features)[:, 1]
    prediction = (attack_probability >= 0.5).astype(int)

result = uploaded.copy()
result["Prediction"] = np.where(prediction == 1, "Attack", "Benign")
result["Attack probability"] = np.round(attack_probability, 4)

attacks = int(prediction.sum())
benign = int(len(prediction) - attacks)
left, middle, right = st.columns(3)
left.metric("Flows processed", len(result))
middle.metric("Potential attacks", attacks)
right.metric("Benign flows", benign)

st.subheader("Prediction results")
st.dataframe(result, use_container_width=True, height=420)
st.download_button(
    "Download predictions as CSV",
    data=result.to_csv(index=False).encode("utf-8"),
    file_name="ids_predictions.csv",
    mime="text/csv",
)
