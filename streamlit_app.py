import json
import os
import time
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Quantum YOLO Comparison", layout="wide")

st.title("Quantum YOLO Model Comparison Dashboard")
st.caption("Compare all 8 YOLO models with image detections, metrics table, bar graphs, and accuracy curves.")

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)
    st.divider()
    st.subheader("Models (8)")
    model_options = {
        "YOLOv8 Aquarium": "backend/models/yolo8_aquarium.pt",
        "YOLOv8 Underwater": "backend/models/yolo8_underwater.pt",
        "YOLO11 Aquarium": "backend/models/yolo11_aquarium.pt",
        "YOLO11 Underwater": "backend/models/yolo11_underwater.pt",
        "YOLO12 Aquarium": "backend/models/yolo12_aquarium.pt",
        "YOLOv12 Underwater": "backend/models/yolov12_underwater.pt",
        "Quantum Hybrid Aquarium": "backend/models/best.pt",
        "Quantum Hybrid Underwater": "backend/models/best (1).pt",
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
            cols = st.columns(4)
            for idx, name in enumerate(selected_models):
                path = model_options[name]
                with cols[idx % 4]:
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
    raw_metrics = load_metrics()
    if not raw_metrics:
        st.info("backend/metrics/metrics_data.json not found.")
    else:
        rows = []
        curves = {}

        for ds_key, ds_val in raw_metrics.items():
            if not isinstance(ds_val, dict):
                continue
            ds_label = ds_val.get("label", ds_key)
            for m in ds_val.get("models", []):
                m_name = m.get("name", m.get("id", "Model"))
                label_full = f"{m_name} ({ds_label})"
                rows.append({
                    "Dataset": ds_label,
                    "Model": m_name,
                    "Label": label_full,
                    "Precision": m.get("precision"),
                    "Recall": m.get("recall"),
                    "F1": m.get("f1"),
                    "mAP@50": m.get("map50"),
                    "mAP@50-95": m.get("map50_95"),
                })
                if isinstance(m.get("accuracy_curve"), list) and len(m["accuracy_curve"]) > 0:
                    curves[label_full] = m["accuracy_curve"]

        if rows:
            df = pd.DataFrame(rows)
            st.subheader("Comparison Table")
            st.dataframe(df.drop(columns=["Label"]), use_container_width=True, hide_index=True)

            metric_cols = ["Precision", "Recall", "F1", "mAP@50", "mAP@50-95"]
            avail_metrics = [c for c in metric_cols if c in df.columns and df[c].notna().any()]
            if avail_metrics:
                st.subheader("Metric Comparison Graph")
                selected_metric = st.selectbox("Select metric", avail_metrics)
                chart_df = df.pivot(index="Model", columns="Dataset", values=selected_metric)
                st.bar_chart(chart_df)

            if curves:
                st.subheader("Accuracy Curve Graph")
                max_len = max(len(v) for v in curves.values())
                curve_data = {}
                for k, v in curves.items():
                    padded = list(v) + [None] * (max_len - len(v))
                    curve_data[k] = padded
                curve_df = pd.DataFrame(curve_data)
                curve_df.index = [f"Step {i}" for i in range(max_len)]
                st.line_chart(curve_df)
        else:
            st.json(raw_metrics)
