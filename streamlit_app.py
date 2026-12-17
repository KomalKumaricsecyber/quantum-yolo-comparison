import os
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Quantum YOLO Comparison", layout="wide")
st.title("Quantum YOLO Model Comparison")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
conf = st.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)

model_options = {
    "YOLOv8 Aquarium": "backend/models/yolo8_aquarium.pt",
    "YOLOv8 Underwater": "backend/models/yolo8_underwater.pt",
    "YOLO11 Aquarium": "backend/models/yolo11_aquarium.pt",
    "YOLO11 Underwater": "backend/models/yolo11_underwater.pt",
    "YOLO12 Aquarium": "backend/models/yolo12_aquarium.pt",
    "YOLOv12 Underwater": "backend/models/yolov12_underwater.pt",
}

@st.cache_resource
def load_model(path: str):
    return YOLO(path)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=400)

    if st.button("Compare All"):
        cols = st.columns(3)
        for idx, (name, path) in enumerate(model_options.items()):
            with cols[idx % 3]:
                if not os.path.exists(path):
                    st.warning(f"Missing: {path}")
                    continue
                model = load_model(path)
                results = model.predict(image, conf=conf, verbose=False)
                plotted = results[0].plot()
                st.image(plotted, caption=name, use_container_width=True)
