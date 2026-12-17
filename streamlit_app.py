import json
import os
import time
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Quantum YOLO Comparison", layout="wide")

st.title("Quantum YOLO Model Comparison Dashboard")
st.caption("Compare YOLOv8, YOLO11, and YOLO12 on Aquarium & Underwater datasets with metrics and graphs.")

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)
    st.divider()
    st.subheader("Models")
    model_options = {
        "YOLOv8 Aquarium": "backend/models/yolo8_aquarium.pt",
        "YOLOv8 Underwater": "backend/models/yolo8_underwater.pt",
        "YOLO11 Aquarium": "backend/models/yolo11_aquarium.pt",
        "YOLO11 Underwater": "backend/models/yolo11_underwater.pt",
        "YOLO12 Aquarium": "backend/models/yolo12_aquarium.pt",
        "YOLOv12 Underwater": "backend/models/yolov12_underwater.pt",
    }
    selected_models = st.multiselect(
        "Select models to compare",
        list(model_options.keys()),
        default=list(model_options.keys()),
    )

@st.cache_resource
def load_model(path: str):
    return YOLO(path)

def load_metrics():
    metrics_path = "backend/metrics/metrics_data.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

tab_compare, tab_metrics = st.tabs(["Image Comparison", "Model Metrics & Graphs"])

with tab_compare:
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        col_orig, col_info = st.columns([1, 2])
        with col_orig:
            st.image(image, caption="Uploaded Image", use_container_width=True)
        with col_info:
            st.write(f"**Image size:** {image.width} x {image.height} px")
            st.write(f"**Selected models:** {len(selected_models)}")
            run_btn = st.button("Compare All", type="primary", use_container_width=True)

        if run_btn and selected_models:
            live_rows = []
            st.subheader("Detection Results")
            cols = st.columns(3)
            for idx, name in enumerate(selected_models):
                path = model_options[name]
                with cols[idx % 3]:
                    if not os.path.exists(path):
                        st.warning(f"Missing model: {path}")
                        continue
                    model = load_model(path)
                    t0 = time.time()
                    results = model.predict(image, conf=conf, verbose=False)
                    dt_ms = (time.time() - t0) * 1000.0
                    boxes = results[0].boxes
                    num_det = len(boxes) if boxes is not None else 0
                    avg_conf = float(boxes.conf.mean()) if (boxes is not None and len(boxes) > 0) else 0.0
                    plotted = results[0].plot()[:, :, ::-1]
                    st.image(plotted, caption=f"{name} ({num_det} dets, {dt_ms:.0f} ms)", use_container_width=True)
                    live_rows.append({
                        "Model": name,
                        "Detections": num_det,
                        "Avg Confidence": round(avg_conf, 3),
                        "Inference Time (ms)": round(dt_ms, 1),
                    })

            if live_rows:
                st.subheader("Live Inference Comparison Table")
                live_df = pd.DataFrame(live_rows)
                st.dataframe(live_df, use_container_width=True, hide_index=True)

                g1, g2 = st.columns(2)
                with g1:
                    st.markdown("**Detections per Model**")
                    st.bar_chart(live_df.set_index("Model")["Detections"])
                with g2:
                    st.markdown("**Inference Time (ms)**")
                    st.bar_chart(live_df.set_index("Model")["Inference Time (ms)"])

with tab_metrics:
    st.subheader("Training / Evaluation Metrics")
    raw_metrics = load_metrics()
    if raw_metrics is None:
        st.info("backend/metrics/metrics_data.json not found in repo.")
    else:
        rows = []
        if isinstance(raw_metrics, dict):
            for k, v in raw_metrics.items():
                if isinstance(v, dict):
                    row = {"Model": k}
                    row.update(v)
                    rows.append(row)
        elif isinstance(raw_metrics, list):
            rows = raw_metrics

        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            numeric_cols = [c for c in df.columns if c != "Model" and pd.api.types.is_numeric_dtype(df[c])]
            if numeric_cols:
                metric_choice = st.selectbox("Select metric to plot", numeric_cols)
                st.bar_chart(df.set_index("Model")[metric_choice])
            else:
                st.json(raw_metrics)
        else:
            st.json(raw_metrics)
