"""
Student Self-Check Benchmark
============================

A slimmed-down copy of the Moderator benchmark. Use it to confirm that your
trained model:
  1. loads correctly,
  2. accepts (N, 416, 416, 3) inputs and outputs (N, 4) bounding boxes,
  3. runs through the full evaluation pipeline without errors.

It evaluates against the local Student_Data subset, so the absolute scores are
only indicative - the Moderator runs the real benchmark on held-out data. The
goal here is simply: "does my model work with the benchmark?".

Run from anywhere with:
    streamlit run Students/testbenchmark/benchmark_app.py
"""

import os
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
import streamlit as st

# ============================================================================
# PATHS  (resolved relative to this file, so the app works from any directory)
# ============================================================================
# this file lives in  Students/testbenchmark/  ->  parent.parent is  Students/
STUDENT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PEDDET_DATA_DIR", STUDENT_DIR / "Student_Data"))
MODELS_DIR = STUDENT_DIR / "Models"

# ============================================================================
# CONSTANTS
# ============================================================================
RANDOM_SEED = 42
IMAGE_SIZE = (416, 416)
BENCHMARK_EVAL_SIZE = 300          # smaller than the moderator benchmark (self-check)
DETECTION_THRESHOLD_HIGH = 0.95
PEDESTRIAN_CATEGORIES = {"person", "pedestrian", "rider"}

# BDD100K images are 1280x720; box coordinates are in pixels.
BDD_WIDTH, BDD_HEIGHT = 1280, 720


# ============================================================================
# DATASET
# ============================================================================
class BenchmarkDataset:
    """Load a deterministic sample of the local Student_Data subset."""

    def __init__(self, seed: int = RANDOM_SEED, pedestrians_only: bool = False):
        self.seed = seed
        self.pedestrians_only = pedestrians_only
        self.images = []
        self.annotations = []

    def load(self, num_samples: int = BENCHMARK_EVAL_SIZE, log=print) -> int:
        """Load up to ``num_samples`` images with their ground-truth boxes."""
        annotations_path = DATA_DIR / "annotations.json"
        images_dir = DATA_DIR / "images"

        if not annotations_path.exists() or not images_dir.exists():
            log(f"Dataset not found at {DATA_DIR}")
            return 0

        with open(annotations_path, "r") as f:
            data = json.load(f)

        # annotations.json format:  {"info": {...}, "images": [ {filename, objects}, ... ]}
        entries = list(data.get("images", []))
        rng = np.random.default_rng(self.seed)
        rng.shuffle(entries)

        loaded = 0
        for entry in entries:
            if loaded >= num_samples:
                break

            img_path = images_dir / entry.get("filename", "")
            if not img_path.exists():
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMAGE_SIZE).astype(np.float32) / 255.0

            self.images.append(img)
            self.annotations.append(self._annotation_from_entry(entry))
            loaded += 1

            if loaded % 50 == 0:
                log(f"  loaded {loaded}/{num_samples} images...")

        log(f"Loaded {loaded} images from Student_Data")
        return loaded

    def _annotation_from_entry(self, entry: dict) -> dict:
        """Turn one annotation entry into {class, bbox} using the largest object."""
        objects = [o for o in entry.get("objects", []) if o.get("box2d")]

        if self.pedestrians_only:
            objects = [o for o in objects if o.get("category") in PEDESTRIAN_CATEGORIES]

        if not objects:
            return {"class": "none", "bbox": [0, 0, 0, 0]}

        obj = max(
            objects,
            key=lambda o: (o["box2d"]["x2"] - o["box2d"]["x1"])
            * (o["box2d"]["y2"] - o["box2d"]["y1"]),
        )
        b = obj["box2d"]
        bbox = [
            (b["x1"] + b["x2"]) / 2 / BDD_WIDTH,   # x center
            (b["y1"] + b["y2"]) / 2 / BDD_HEIGHT,  # y center
            (b["x2"] - b["x1"]) / BDD_WIDTH,       # width
            (b["y2"] - b["y1"]) / BDD_HEIGHT,      # height
        ]
        return {"class": obj.get("category", "unknown"), "bbox": bbox}

    def get_data(self):
        return np.array(self.images), self.annotations

    def class_distribution(self) -> dict:
        counts = {}
        for ann in self.annotations:
            counts[ann["class"]] = counts.get(ann["class"], 0) + 1
        return counts


# ============================================================================
# EVALUATION  (identical metric logic to the Moderator benchmark)
# ============================================================================
def evaluate_model(model, images: np.ndarray, annotations: list) -> dict:
    """Run inference and compute summary + per-class metrics."""
    predictions = model.predict(images, verbose=0)

    bbox_errors, confidences = [], []
    detections_above_95 = 0
    class_metrics = {}

    for pred, gt in zip(predictions, annotations):
        if gt["class"] == "none":
            continue

        error = float(np.sum((pred - np.array(gt["bbox"])) ** 2))
        confidence = max(0.0, 1.0 - error)   # proxy confidence from box error

        bbox_errors.append(error)
        confidences.append(confidence)
        if confidence > DETECTION_THRESHOLD_HIGH:
            detections_above_95 += 1

        cm = class_metrics.setdefault(
            gt["class"], {"total": 0, "detected_95": 0, "errors": [], "confidences": []}
        )
        cm["total"] += 1
        cm["errors"].append(error)
        cm["confidences"].append(confidence)
        if confidence > DETECTION_THRESHOLD_HIGH:
            cm["detected_95"] += 1

    n_objects = len(bbox_errors)
    per_class = {}
    classes_above_95 = 0
    for name, cm in class_metrics.items():
        completeness = cm["detected_95"] / cm["total"]
        per_class[name] = {
            "completeness_accuracy": completeness,
            "mean_confidence": float(np.mean(cm["confidences"])),
            "detections_above_95": cm["detected_95"],
            "total_instances": cm["total"],
            "mean_bbox_error": float(np.mean(cm["errors"])),
        }
        if completeness > 0.95:
            classes_above_95 += 1

    return {
        "overall_accuracy": 1.0 - (np.mean(bbox_errors) if bbox_errors else 0),
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "detection_rate_above_95": (detections_above_95 / n_objects) if n_objects else 0.0,
        "classes_with_95_plus_accuracy": classes_above_95,
        "total_classes": len(class_metrics),
        "per_class_metrics": per_class,
        "total_samples_evaluated": len(annotations),
        "timestamp": datetime.now().isoformat(),
    }


def calculate_scores(results: dict, model) -> dict:
    """Combine metrics into Accuracy / Robustness / Efficiency scores (0-100)."""
    # Accuracy: prediction precision and confidence.
    accuracy = (results["mean_confidence"] + results["overall_accuracy"]) * 100 / 2

    # Robustness: high-confidence detection rate and consistency across classes.
    per_class = results["per_class_metrics"]
    if per_class:
        consistency = 1.0 - np.std([m["completeness_accuracy"] for m in per_class.values()])
    else:
        consistency = 0.5
    robustness = (results["detection_rate_above_95"] + min(1.0, consistency)) * 100 / 2

    # Efficiency: smaller models score higher.
    try:
        size_mb = model.count_params() * 4 / (1024 * 1024)
        if size_mb < 10:
            efficiency = 100
        elif size_mb < 50:
            efficiency = 100 - (size_mb - 10) * 1.5
        else:
            efficiency = max(20, 100 - (size_mb - 10))
    except Exception:
        efficiency = 50

    clip = lambda v: round(min(100, max(0, v)), 1)
    accuracy, robustness, efficiency = clip(accuracy), clip(robustness), clip(efficiency)
    return {
        "accuracy": accuracy,
        "robustness": robustness,
        "efficiency": efficiency,
        "overall": round((accuracy + robustness + efficiency) / 3, 1),
    }


# ============================================================================
# MODEL DISCOVERY + LOADING
# ============================================================================
def find_models(base_dir: Path) -> dict:
    """Find .keras / .h5 / SavedModel / config+weights models under ``base_dir``."""
    models = {}
    if not base_dir.exists():
        return models

    for root, _dirs, files in os.walk(base_dir):
        root_path = Path(root)
        rel = os.path.relpath(root, base_dir)
        if "saved_model.pb" in files:
            models[f"{rel} (SavedModel)"] = str(root_path)
        if "model_config.json" in files and "model.weights.h5" in files:
            models.setdefault(f"{rel} (Config+Weights)", str(root_path))
        for f in files:
            # skip the weights-only file - it is only loadable paired with its config
            if f.endswith((".keras", ".h5")) and f != "model.weights.h5":
                models[os.path.relpath(root_path / f, base_dir)] = str(root_path / f)
    return models


def load_model(model_path: str):
    """Load a model saved as .keras, .h5, SavedModel, or config+weights."""
    model_path = os.path.normpath(model_path)

    # 1) Native Keras / H5 / SavedModel
    try:
        return tf.keras.models.load_model(model_path)
    except Exception:
        pass
    try:
        return tf.keras.models.load_model(model_path, safe_mode=False)
    except Exception:
        pass

    # 2) Separate config + weights (the format the training scripts fall back to)
    config_path = os.path.join(model_path, "model_config.json")
    weights_path = os.path.join(model_path, "model.weights.h5")
    if os.path.exists(config_path) and os.path.exists(weights_path):
        with open(config_path, "r") as f:
            config = json.load(f)
        model = tf.keras.Model.from_config(config)
        model.load_weights(weights_path)
        return model

    return None


# ============================================================================
# STREAMLIT APP
# ============================================================================
def main():
    st.set_page_config(page_title="Student Self-Check Benchmark", layout="wide")
    st.title("Pedestrian Detection - Student Self-Check")
    st.caption(
        "Confirms your model loads and runs through the benchmark pipeline. "
        "Scores here are indicative only; the Moderator runs the official benchmark."
    )

    # ---- Sidebar ----------------------------------------------------------
    st.sidebar.header("Configuration")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    all_models = find_models(MODELS_DIR)

    st.sidebar.subheader("1. Select your model")
    if all_models:
        selected = st.sidebar.selectbox("Models found in Students/Models", sorted(all_models))
        model_path = all_models[selected]
    else:
        st.sidebar.warning(f"No models found in {MODELS_DIR}")
        st.sidebar.info("Train a model first (python Students/train_model.py) "
                        "or enter a path below.")
        model_path = st.sidebar.text_input("Model path")

    uploaded = st.sidebar.file_uploader("Or upload a model", type=["keras", "h5"])
    if uploaded:
        model_path = str(MODELS_DIR / uploaded.name)
        with open(model_path, "wb") as f:
            f.write(uploaded.getbuffer())
        st.sidebar.success(f"Saved {uploaded.name}")

    st.sidebar.subheader("2. Settings")
    pedestrians_only = st.sidebar.checkbox("Evaluate pedestrians only", value=False)

    run = st.sidebar.button("Run benchmark", use_container_width=True)

    if not run:
        st.info("Select a model in the sidebar and click **Run benchmark**.")
        _show_help()
        return

    if not model_path or not os.path.exists(model_path):
        st.error(f"Model not found: {model_path or '(no path given)'}")
        return

    # ---- Run --------------------------------------------------------------
    # st.status streams progress so the app never looks "stuck".
    with st.status("Running benchmark...", expanded=True) as status:
        status.update(label="Loading model...")
        st.write(f"Loading model from `{model_path}`")
        model = load_model(model_path)
        if model is None:
            status.update(label="Failed", state="error")
            st.error("Could not load the model in any supported format "
                     "(.keras / .h5 / SavedModel / config+weights).")
            return
        st.write(f"Model loaded - input {model.input_shape}, output {model.output_shape}")

        if tuple(model.output_shape[1:]) != (4,):
            st.warning(f"Model output is {model.output_shape[1:]}, expected (4,). "
                       "The benchmark expects 4 bbox values [x, y, w, h].")

        status.update(label="Loading dataset...")
        dataset = BenchmarkDataset(seed=RANDOM_SEED, pedestrians_only=pedestrians_only)
        n_loaded = dataset.load(log=st.write)
        if n_loaded == 0:
            status.update(label="Failed", state="error")
            st.error(f"No images loaded. Make sure Student_Data is at:\n{DATA_DIR}")
            return
        images, annotations = dataset.get_data()

        status.update(label="Running inference...")
        results = evaluate_model(model, images, annotations)
        scores = calculate_scores(results, model)
        status.update(label="Benchmark complete", state="complete")

    st.success("Benchmark complete - your model is compatible with the pipeline.")

    # ---- Results ----------------------------------------------------------
    st.header("Performance metrics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Accuracy", f"{results['overall_accuracy'] * 100:.2f}%")
    c2.metric("Mean Confidence", f"{results['mean_confidence'] * 100:.2f}%")
    c3.metric("Detection Rate (>95%)", f"{results['detection_rate_above_95'] * 100:.2f}%")
    c4.metric("Classes Detected (>95%)",
              f"{results['classes_with_95_plus_accuracy']}/{results['total_classes']}")

    st.header("Scores")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Accuracy", f"{scores['accuracy']:.1f}/100")
    s2.metric("Robustness", f"{scores['robustness']:.1f}/100")
    s3.metric("Efficiency", f"{scores['efficiency']:.1f}/100")
    s4.metric("Overall", f"{scores['overall']:.1f}/100")

    st.header("Per-class results")
    rows = [
        {
            "Class": name,
            "Completeness": f"{m['completeness_accuracy'] * 100:.2f}%",
            "Mean Confidence": f"{m['mean_confidence'] * 100:.2f}%",
            "Detections >95%": m["detections_above_95"],
            "Instances": m["total_instances"],
            "Mean BBox Error": f"{m['mean_bbox_error']:.4f}",
        }
        for name, m in results["per_class_metrics"].items()
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No labelled objects in the sampled data.")

    st.header("Dataset")
    st.write(f"Evaluated **{results['total_samples_evaluated']}** images from `{DATA_DIR}`")
    st.json(dataset.class_distribution())

    st.download_button(
        "Download results (JSON)",
        data=json.dumps(results, indent=2),
        file_name=f"benchmark_results_{datetime.now():%Y%m%d_%H%M%S}.json",
        mime="application/json",
    )


def _show_help():
    with st.expander("Model requirements"):
        st.markdown(
            """
            - **Input:** `(N, 416, 416, 3)` RGB images normalised to `[0, 1]`
            - **Output:** `(N, 4)` normalised bounding boxes `[x_center, y_center, width, height]`, all in `[0, 1]`
            - **Format:** `.keras` (recommended), `.h5`, SavedModel, or config + weights

            Place your trained model in `Students/Models/` (the training script does this for you).

            **Object classes in the data (BDD100K):** car, traffic sign, traffic light,
            person, truck, bus, bike, motor, rider, train.
            """
        )


if __name__ == "__main__":
    main()
