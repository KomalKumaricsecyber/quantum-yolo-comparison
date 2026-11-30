import json
import os
import time
from flask import Flask, jsonify, request
from flask_cors import CORS
from ultralytics import YOLO

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
METRICS_FILE = os.path.join(BASE_DIR, "metrics", "metrics_data.json")

MODEL_GROUPS = {
    "dataset1": {
        "hybrid": "hybrid_dataset1",
        "yolov8": "yolov8_dataset1",
        "yolo11": "yolo11_dataset1",
        "yolo12": "yolo12_dataset1",
    },
    "dataset2": {
        "hybrid": "hybrid_dataset2",
        "yolov8": "yolov8_dataset2",
        "yolo11": "yolo11_dataset2",
        "yolo12": "yolo12_dataset2",
    },
}

model_paths = {
    "yolov8_dataset1": os.path.join(MODELS_DIR, "yolo8_aquarium.pt"),
    "yolo11_dataset1": os.path.join(MODELS_DIR, "yolo11_aquarium.pt"),
    "yolo12_dataset1": os.path.join(MODELS_DIR, "yolo12_aquarium.pt"),
    "hybrid_dataset1": os.path.join(MODELS_DIR, "best.pt"),
    "hybrid_dataset2": os.path.join(MODELS_DIR, "best (1).pt"),
    "yolov8_dataset2": os.path.join(MODELS_DIR, "yolo8_underwater.pt"),
    "yolo11_dataset2": os.path.join(MODELS_DIR, "yolo11_underwater.pt"),
    "yolo12_dataset2": os.path.join(MODELS_DIR, "yolov12_underwater.pt"),
}

models = {}
for model_id, path in model_paths.items():
    if os.path.exists(path):
        models[model_id] = YOLO(path)
        print(f"Loaded: {model_id}")
    else:
        print(f"Skipped (not found): {model_id} -> {path}")


def run_single_inference(model_id, temp_path, conf=0.2):
    active_model = models[model_id]
    start = time.perf_counter()
    results = active_model(temp_path, conf=conf)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)

    predictions = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            predictions.append({
                "class": active_model.names[int(box.cls)],
                "confidence": float(box.conf),
                "coordinates": box.xyxy[0].tolist(),
            })

    return {
        "model_id": model_id,
        "inference_ms": elapsed_ms,
        "detections": predictions,
    }


@app.route("/api/models", methods=["GET"])
def get_models():
    pending = [m for m in model_paths.keys() if m not in models]
    return jsonify({
        "available_models": list(models.keys()),
        "pending_models": pending,
    })


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    if not os.path.exists(METRICS_FILE):
        return jsonify({"error": "metrics_data.json not found"}), 404
    with open(METRICS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return jsonify(data)


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files or "model_id" not in request.form:
        return jsonify({"error": "Missing image or model_id"}), 400

    file = request.files["image"]
    model_id = request.form["model_id"]
    conf = float(request.form.get("conf", 0.2))

    if model_id not in models:
        return jsonify({"error": f"Model '{model_id}' not available"}), 400

    temp_path = os.path.join(BASE_DIR, f"temp_{file.filename}")
    file.save(temp_path)

    try:
        out = run_single_inference(model_id, temp_path, conf=conf)
        return jsonify({
            "status": "success",
            "active_model": model_id,
            "inference_ms": out["inference_ms"],
            "detections": out["detections"],
        })
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.route("/api/compare", methods=["POST"])
def compare_all():
    if "image" not in request.files:
        return jsonify({"error": "Missing image"}), 400

    dataset = request.form.get("dataset", "dataset1")
    conf = float(request.form.get("conf", 0.2))
    if dataset not in MODEL_GROUPS:
        return jsonify({"error": f"Invalid dataset '{dataset}'"}), 400

    file = request.files["image"]
    temp_path = os.path.join(BASE_DIR, f"temp_cmp_{file.filename}")
    file.save(temp_path)

    try:
        group = MODEL_GROUPS[dataset]
        comparison = {}
        for arch_key, model_id in group.items():
            if model_id in models:
                comparison[arch_key] = run_single_inference(model_id, temp_path, conf=conf)
            else:
                comparison[arch_key] = {
                    "model_id": model_id,
                    "inference_ms": None,
                    "detections": [],
                    "error": "Model not loaded",
                }

        return jsonify({
            "status": "success",
            "dataset": dataset,
            "results": comparison,
        })
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=5000)