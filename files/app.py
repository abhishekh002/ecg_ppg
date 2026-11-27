"""Streamlit dashboard and CSV-to-FastAPI telemetry sender."""
from __future__ import annotations

from pathlib import Path
import os
import json

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="ECG + PPG Dashboard", page_icon="💓", layout="wide")
st.markdown("""
<style>
.stApp { background: #001710; color: #b9e9d1; }
[data-testid="stHeader"] { background: rgba(0,0,0,0); }
[data-testid="stMetric"] { background: #00251b; border: 1px solid #087747; padding: 10px 14px; border-radius: 3px; }
[data-testid="stMetricLabel"] p { color: #54c987; }
[data-testid="stMetricValue"] { color: #39ff67; }
div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stMetric"]) { gap: .4rem; }
</style>
""", unsafe_allow_html=True)
st.title("LIVE PATIENT MONITOR")
st.caption("ECG · PPG · VITALS   /   LIVE TELEMETRY")


def render_hospital_oscilloscope_monitor(api_base_url: str) -> None:
    """Embed the continuous 60 FPS CRT medical oscilloscope monitor from dashboard.html."""
    dashboard_path = Path(__file__).resolve().parent / "dashboard.html"
    if not dashboard_path.exists():
        st.warning("dashboard.html not found; falling back to basic scope.")
        return
    html_content = dashboard_path.read_text(encoding="utf-8")
    api_inject = f"<script>const CUSTOM_API_URL = {json.dumps(api_base_url)};</script>\n<script>"
    html_content = html_content.replace("<script>", api_inject, 1)
    if hasattr(st, "iframe"):  # newer Streamlit; components.html is being removed
        st.iframe(html_content, height=700)
    else:
        components.html(html_content, height=700, scrolling=False)


with st.sidebar:
    st.header("API connection")
    api_base = st.text_input("FastAPI address", value=os.environ.get("ECG_PPG_API", "http://127.0.0.1:8000")).rstrip("/")
    limit = st.slider("Trend history (readings)", min_value=100, max_value=5000, value=1000, step=100)
    live_enabled = st.toggle("Live monitoring", value=True)
    refresh_seconds = st.selectbox("Refresh interval", [1, 2, 5, 10], index=1, format_func=lambda n: f"Every {n} seconds", disabled=not live_enabled)


@st.fragment(run_every=refresh_seconds if live_enabled else None)
def render_live_dashboard():
    try:
        health_response = requests.get(f"{api_base}/api/health", timeout=3)
        health_response.raise_for_status()
        api_health = health_response.json()
        records_response = requests.get(f"{api_base}/api/telemetry", params={"limit": limit}, timeout=5)
        records_response.raise_for_status()
        records = records_response.json()
        latest_response = requests.get(f"{api_base}/api/telemetry/latest", timeout=5)
        latest_response.raise_for_status()
        latest_batch = latest_response.json()
        st.caption("FastAPI connected · " + ("model loaded" if api_health.get("model_loaded") else "no trained model"))
    except requests.RequestException as exc:
        st.error("Cannot reach FastAPI. Start it in another terminal with `python -m uvicorn api:app --host 0.0.0.0 --port 8000`.")
        st.caption(f"Connection detail: {exc}")
        return

    frame = pd.DataFrame(records)
    if frame.empty or latest_batch is None:
        st.info("Waiting for the first ECG/PPG batch. This panel refreshes automatically while live monitoring is on.")
        return

    frame["recorded_at"] = pd.to_datetime(frame["recorded_at"], errors="coerce", utc=True)
    frame["received_at"] = pd.to_datetime(frame["received_at"], errors="coerce", utc=True)
    frame = frame.sort_values("recorded_at")
    latest = latest_batch
    received_at = pd.to_datetime(latest.get("received_at"), errors="coerce", utc=True)
    age_seconds = max(0, (pd.Timestamp.now(tz="UTC") - received_at).total_seconds()) if pd.notna(received_at) else None
    live_window = max(15, refresh_seconds * 3)
    device_status = "LIVE" if age_seconds is not None and age_seconds <= live_window else "STALE"

    metric_cols = st.columns(7)
    metric_cols[0].metric("Device", device_status, "Waiting for updates" if device_status == "STALE" else f"Received {age_seconds:.0f}s ago")
    metric_cols[1].metric("Heart rate", "—" if pd.isna(latest["bpm"]) else f"{latest['bpm']:.0f} bpm")
    metric_cols[2].metric("SpO₂", "—" if pd.isna(latest["spo2"]) else f"{latest['spo2']:.0f}%")
    metric_cols[3].metric("Body temp", "—" if pd.isna(latest["body_temp_c"]) else f"{latest['body_temp_c']:.1f} °C")
    metric_cols[4].metric("Room temp", "—" if pd.isna(latest.get("room_temp_c")) else f"{latest['room_temp_c']:.1f} °C")
    metric_cols[5].metric("Humidity", "—" if pd.isna(latest.get("humidity")) else f"{latest['humidity']:.0f}%")
    prediction = latest.get("predicted_label") or "Not available"
    score = latest.get("positive_score")
    positive_class = str(latest.get("positive_class") or "").strip().lower()
    is_af_model = positive_class == "af"
    prediction_key = str(prediction).strip().lower()
    if prediction_key in {"af", "arrhythmia"}:
        rhythm_result = "AF pattern" if is_af_model else "Abnormal rhythm"
    elif prediction_key in {"non-af", "normal"}:
        rhythm_result = "No AF pattern" if is_af_model else "Normal rhythm"
    else:
        rhythm_result = "Unavailable"
    model_name = "AF rhythm model" if is_af_model else "Rhythm model"
    metric_cols[6].metric(model_name, rhythm_result,
                          None if pd.isna(score) else f"Model score {score:.1%}")
    if not latest.get("predicted_label"):
        st.caption("No trained rhythm model is available for this reading. Showing the incoming sensor measurements only.")
    elif is_af_model:
        st.caption("Model estimate: AF vs non-AF pattern only. This is not a diagnosis and has not been validated on ESP32 sensor recordings.")
        if prediction_key == "af":
            st.error("RHYTHM MODEL FLAG: AF pattern predicted in this batch. This research estimate is not a diagnosis.")
        else:
            st.info("No AF pattern predicted in this batch. This result does not rule out a heart condition.")
    else:
        st.caption("Model estimate: normal vs abnormal rhythm pattern. This is not a diagnosis and has not been validated on ESP32 sensor recordings.")

    st.subheader("Vital trends")
    st.caption("Live ECG and PPG waveforms are drawn in real time by the monitor above; these are the scored readings over time.")
    chart_frame = frame.set_index("recorded_at")
    trend_specs = [
        ("Heart rate (bpm)", "bpm"),
        ("SpO₂ (%)", "spo2"),
        ("Body temperature (°C)", "body_temp_c"),
        ("Room temperature (°C)", "room_temp_c"),
        ("Humidity (%)", "humidity"),
        ("Model score", "positive_score"),
    ]
    for offset in range(0, len(trend_specs), 3):
        trend_cols = st.columns(3)
        for col, (label, field) in zip(trend_cols, trend_specs[offset:offset + 3]):
            with col:
                st.caption(label)
                series = chart_frame[field].dropna().tail(300)
                if series.empty:
                    st.caption("No readings yet")
                else:
                    st.line_chart(series, height=160, color="#39ff00")

    st.subheader("Recent telemetry")
    display_columns = ["recorded_at", "device_id", "bpm", "spo2", "body_temp_c", "room_temp_c", "humidity", "predicted_label", "positive_score", "sample_count"]
    table = frame.sort_values("recorded_at", ascending=False)[display_columns]
    try:
        st.dataframe(table, width="stretch", hide_index=True)
    except Exception:  # older Streamlit without width="stretch"
        st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption("Model evaluation snapshot: 85.7% accuracy (6/7 held-out patients), 83.3% balanced accuracy. AF vs non-AF only; scores are not calibrated probabilities. Research prototype, not a medical device or diagnosis.")


render_hospital_oscilloscope_monitor(api_base)
render_live_dashboard()

st.divider()
st.subheader("Send a paired ECG/PPG batch")
st.write("Upload CSV signals here for a first reading, or have the ESP32 POST batches to the FastAPI endpoint.")
ecg_upload, ppg_upload = st.columns(2)
with ecg_upload:
    ecg_file = st.file_uploader("ECG CSV", type=["csv"], key="upload_ecg")
with ppg_upload:
    ppg_file = st.file_uploader("PPG CSV", type=["csv"], key="upload_ppg")


def signal_options(upload, prefix):
    if upload is None:
        return None, None
    try:
        data = pd.read_csv(upload)
    except Exception as exc:
        st.error(f"Could not read {upload.name}: {exc}")
        return None, None
    numeric = data.select_dtypes(include=[np.number])
    if numeric.empty:
        st.error(f"{upload.name} has no numeric columns.")
        return None, None
    name = st.selectbox(f"Signal column in {upload.name}", list(numeric.columns), key=f"column_{prefix}")
    return numeric[name].to_numpy(dtype=float), name


ecg_values, _ = signal_options(ecg_file, "ecg")
ppg_values, _ = signal_options(ppg_file, "ppg")
with st.form("telemetry_form"):
    device_id = st.text_input("Device ID", value="esp32")
    fs = st.number_input("Sampling rate (Hz)", min_value=20, max_value=2000, value=125, step=1)
    use_bpm = st.checkbox("Include device heart rate")
    bpm = st.number_input("Heart rate (bpm)", min_value=0.0, max_value=300.0, value=75.0, disabled=not use_bpm)
    use_spo2 = st.checkbox("Include device SpO₂")
    spo2_value = st.number_input("SpO₂ (%)", min_value=0.0, max_value=100.0, value=98.0, disabled=not use_spo2)
    use_body_temp = st.checkbox("Include body temperature")
    body_temp_c = st.number_input("Body temperature (°C)", min_value=20.0, max_value=50.0, value=36.8, disabled=not use_body_temp)
    use_room_temp = st.checkbox("Include room temperature")
    room_temp_c = st.number_input("Room temperature (°C)", min_value=-20.0, max_value=80.0, value=24.0, disabled=not use_room_temp)
    use_humidity = st.checkbox("Include humidity")
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0, disabled=not use_humidity)
    submitted = st.form_submit_button("Send batch to API", type="primary")

if submitted:
    if ecg_values is None or ppg_values is None:
        st.error("Upload both ECG and PPG CSV files first.")
    elif len(ecg_values) != len(ppg_values):
        st.error("ECG and PPG CSV columns must have the same number of samples.")
    elif not np.isfinite(ecg_values).all() or not np.isfinite(ppg_values).all():
        st.error("ECG and PPG columns must contain only finite numeric samples.")
    else:
        # API caps batches at 60,000 samples. Use the most recent samples.
        ecg_batch = ecg_values[-60000:]
        ppg_batch = ppg_values[-60000:]
        payload = {
            "device_id": device_id.strip() or "esp32",
            "fs": fs,
            "ecg": ecg_batch.tolist(),
            "ppg": ppg_batch.tolist(),
        }
        if use_bpm:
            payload["bpm"] = bpm
        if use_spo2:
            payload["spo2"] = spo2_value
        if use_body_temp:
            payload["body_temp_c"] = body_temp_c
        if use_room_temp:
            payload["room_temp_c"] = room_temp_c
        if use_humidity:
            payload["humidity"] = humidity
        try:
            result = requests.post(f"{api_base}/api/telemetry", json=payload, timeout=30)
            result.raise_for_status()
            output = result.json()
            st.success(f"Saved batch #{output['id']}: {output['prediction'] or 'stored; model unavailable'}")
            if output.get("positive_class_model_score") is not None:
                st.caption(f"{output['positive_class']} model score: {output['positive_class_model_score']:.1%}. Research use only; not validated on this sensor.")
            st.rerun()
        except requests.RequestException as exc:
            detail = exc.response.text if exc.response is not None else str(exc)
            st.error(f"API request failed: {detail}")
