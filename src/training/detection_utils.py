"""
Shared detection utilities (PyTorch)
====================================

Common pieces used by both the training script and the self-check benchmark:
  - the BDD100K class list and the pedestrian sub-set,
  - the model builder (a fine-tunable Faster R-CNN / MobileNetV3 detector),
  - model loading,
  - real object-detection metrics (per-class AP, mAP@0.5, precision/recall),
  - the 0-100 Accuracy / Robustness / Efficiency scoring.

The model is a proper multi-object, multi-class detector. For one image it
returns a variable number of detections, each with a box, a class label and a
confidence score - not a single fixed box.
"""

from pathlib import Path

import numpy as np
import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, ssdlite320_mobilenet_v3_large
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.ops import box_iou

# ============================================================================
# CLASSES
# ============================================================================
# BDD100K object classes. Label 0 is reserved for the detector's "background",
# so each class maps to index+1.
CLASSES = [
    "car", "traffic sign", "traffic light", "person", "truck",
    "bus", "bike", "motor", "rider", "train",
]
NUM_CLASSES = len(CLASSES) + 1  # + background

CAT_TO_LABEL = {c: i + 1 for i, c in enumerate(CLASSES)}
LABEL_TO_CAT = {i + 1: c for i, c in enumerate(CLASSES)}

# "Pedestrian" classes for the pedestrians-only evaluation toggle.
PEDESTRIAN_CATEGORIES = {"person", "rider", "pedestrian"}
PEDESTRIAN_LABELS = {CAT_TO_LABEL[c] for c in ("person", "rider")}

# Different BDD100K label releases use different category names. The det_v2
# detection format calls these classes "pedestrian"/"bicycle"/"motorcycle";
# map them onto our canonical names so any release works.
CATEGORY_ALIASES = {
    "pedestrian": "person",
    "bicycle": "bike",
    "motorcycle": "motor",
}


def category_to_label(category):
    """Integer label for a category name (resolving aliases), or None if unknown."""
    return CAT_TO_LABEL.get(CATEGORY_ALIASES.get(category, category))


# Default thresholds for the reported precision/recall.
IOU_THRESHOLD = 0.5
SCORE_THRESHOLD = 0.5


# ============================================================================
# MODEL
# ============================================================================
def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """Faster R-CNN with a MobileNetV3-Large FPN backbone, retargeted to
    ``num_classes`` (COCO-pretrained backbone, fresh detection head).

    Small ``min_size``/``max_size`` keep it light enough to train on CPU.
    """
    weights = "DEFAULT" if pretrained else None
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=weights, min_size=320, max_size=640
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def build_ssdlite_model(num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """SSDLite320 with a MobileNetV3-Large backbone, retargeted to
    ``num_classes``. The backbone is initialised from pretrained ImageNet
    weights; the SSD head is built from scratch for the target class count.

    ~3.4 M parameters — roughly 5× smaller than the Faster R-CNN variant,
    which directly boosts the Efficiency score in ``calculate_scores``.
    """
    backbone_weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=backbone_weights,
        num_classes=num_classes,
    )
    return model


def load_detection_model(path):
    """Load a detector saved as a full model (recommended) or a state dict."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj:
        model = build_model(obj.get("num_classes", NUM_CLASSES), pretrained=False)
        model.load_state_dict(obj["state_dict"])
    elif isinstance(obj, dict):
        model = build_model(NUM_CLASSES, pretrained=False)
        model.load_state_dict(obj)
    else:
        model = obj
    model.eval()
    return model


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# ============================================================================
# METRICS  (standard IoU-matched detection metrics)
# ============================================================================
def _average_precision(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> float:
    """VOC-style all-point-interpolation AP from per-prediction TP/FP flags."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores)
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-9)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(predictions, targets, class_filter=None,
                        iou_threshold: float = IOU_THRESHOLD,
                        score_threshold: float = SCORE_THRESHOLD) -> dict:
    """Compute per-class AP, mAP@0.5 and precision/recall over a dataset.

    ``predictions`` / ``targets`` are lists (one entry per image) of dicts with
    numpy/torch arrays:
      pred = {"boxes": [P,4] xyxy, "scores": [P], "labels": [P]}
      gt   = {"boxes": [G,4] xyxy, "labels": [G]}
    Boxes must share the same (pixel) coordinate space.

    ``class_filter`` (a set of label ids, e.g. the pedestrian labels) restricts
    the evaluation to those classes only.
    """
    labels = sorted(class_filter) if class_filter else list(range(1, NUM_CLASSES))

    per_class = {}
    for label in labels:
        scores, is_tp, n_gt = [], [], 0
        tp_at_thr = fp_at_thr = 0

        for pred, gt in zip(predictions, targets):
            p_boxes = np.asarray(pred["boxes"], dtype=np.float32).reshape(-1, 4)
            p_scores = np.asarray(pred["scores"], dtype=np.float32).reshape(-1)
            p_labels = np.asarray(pred["labels"]).reshape(-1)
            g_boxes = np.asarray(gt["boxes"], dtype=np.float32).reshape(-1, 4)
            g_labels = np.asarray(gt["labels"]).reshape(-1)

            pmask = p_labels == label
            gmask = g_labels == label
            pb, ps = p_boxes[pmask], p_scores[pmask]
            gb = g_boxes[gmask]
            n_gt += len(gb)

            if len(pb) == 0:
                continue

            order = np.argsort(-ps)
            pb, ps = pb[order], ps[order]

            if len(gb) == 0:
                ious = np.zeros((len(pb), 0), dtype=np.float32)
            else:
                ious = box_iou(torch.from_numpy(pb), torch.from_numpy(gb)).numpy()

            matched = np.zeros(len(gb), dtype=bool)
            for i in range(len(pb)):
                tp = False
                if ious.shape[1] > 0:
                    j = int(np.argmax(ious[i]))
                    if ious[i, j] >= iou_threshold and not matched[j]:
                        matched[j] = True
                        tp = True
                scores.append(ps[i])
                is_tp.append(tp)
                if ps[i] >= score_threshold:
                    tp_at_thr += int(tp)
                    fp_at_thr += int(not tp)

        ap = _average_precision(np.asarray(scores), np.asarray(is_tp, dtype=bool), n_gt)
        recall = tp_at_thr / n_gt if n_gt else float("nan")
        precision = tp_at_thr / (tp_at_thr + fp_at_thr) if (tp_at_thr + fp_at_thr) else 0.0
        per_class[LABEL_TO_CAT[label]] = {
            "ap": ap,
            "precision": precision,
            "recall": recall,
            "n_gt": int(n_gt),
            "tp": int(tp_at_thr),
            "fp": int(fp_at_thr),
        }

    valid_aps = [m["ap"] for m in per_class.values() if not np.isnan(m["ap"])]
    present = {c: m for c, m in per_class.items() if m["n_gt"] > 0}
    tp_sum = sum(m["tp"] for m in per_class.values())
    fp_sum = sum(m["fp"] for m in per_class.values())
    gt_sum = sum(m["n_gt"] for m in per_class.values())

    return {
        "map50": float(np.mean(valid_aps)) if valid_aps else 0.0,
        "precision": tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) else 0.0,
        "recall": tp_sum / gt_sum if gt_sum else 0.0,
        "per_class": per_class,
        "classes_present": len(present),
        "total_gt": int(gt_sum),
        "iou_threshold": iou_threshold,
        "score_threshold": score_threshold,
    }


def calculate_scores(results: dict, model) -> dict:
    """Combine detection metrics into Accuracy / Robustness / Efficiency (0-100)."""
    # Accuracy: localisation + classification quality (mAP@0.5).
    accuracy = results["map50"] * 100

    # Robustness: recall at the reporting threshold, tempered by how evenly the
    # model performs across classes (consistency of per-class AP).
    aps = [m["ap"] for m in results["per_class"].values()
           if m["n_gt"] > 0 and not np.isnan(m["ap"])]
    consistency = 1.0 - float(np.std(aps)) if aps else 0.5
    robustness = (results["recall"] + min(1.0, max(0.0, consistency))) * 100 / 2

    # Efficiency: smaller models score higher.
    try:
        size_mb = count_params(model) * 4 / (1024 * 1024)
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


from pathlib import Path
import matplotlib.pyplot as plt
import mlflow


def plot_and_log_loss_curve(
    train_losses,
    val_losses,
    output_dir,
    artifact_name="loss_curve.png",
    title="Training vs Validation Loss",
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, train_losses, marker="o", linewidth=2, label="Train Loss")
    ax.plot(epochs, val_losses, marker="s", linewidth=2, label="Validation Loss")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    fig_path = output_dir / artifact_name
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")

    mlflow.log_figure(fig, artifact_file=artifact_name)

    plt.close(fig)
    return fig_path

import torch


