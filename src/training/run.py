#!/usr/bin/env python
"""
Pipeline step: training

Train and evaluate pedestrian detection model

"""
import argparse
import logging
import sys
from pathlib import Path

import mlflow

from shared.detection_utils import load_detection_model


def _bootstrap_project_root() -> None:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_bootstrap_project_root()

from shared.mlflow_utils import configure_project_mlflow

from shared.helpers import parse_bool, setup_logger, clean_optional_filename

import train_model as training


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()

from pathlib import Path
import json
import tempfile

def normalize_checkpoint_results(checkpoint_results):
    to01 = lambda x: None if x is None else max(0.0, min(1.0, float(x) / 100 if float(x) > 1 else float(x)))
    to100 = lambda x: None if x is None else max(0.0, min(100.0, float(x) * 100 if 0 <= float(x) <= 1 else float(x)))
    toint = lambda x: None if x is None else int(x)

    out = {}
    for k, v in checkpoint_results.items():
        m = v.get("metrics", {})
        s = v.get("scores", {})

        out[str(k)] = {
            **v,
            "metrics": {
                **m,
                "map50": to01(m.get("map50")),
                "precision": to01(m.get("precision")),
                "recall": to01(m.get("recall")),
                "classes_present": toint(m.get("classes_present")),
                "total_gt": toint(m.get("total_gt")),
                "per_class": {
                    cls: {
                        **cm,
                        "ap": to01(cm.get("ap")),
                        "precision": to01(cm.get("precision")),
                        "recall": to01(cm.get("recall")),
                        "n_gt": toint(cm.get("n_gt")),
                        "tp": toint(cm.get("tp")),
                        "fp": toint(cm.get("fp")),
                    }
                    for cls, cm in m.get("per_class", {}).items()
                },
            },
            "scores": {
                **s,
                "accuracy": to100(s.get("accuracy")),
                "robustness": to100(s.get("robustness")),
                "efficiency": to100(s.get("efficiency")),
                "overall": to100(s.get("overall")),
            },
        }
    return out

def log_checkpoints_results(training_results: dict) -> None:
    """
    Logs checkpoint .pt files and their corresponding results JSON to MLflow.

    Rules:
    - best.pt  -> training/checkpoints/best/
    - last.pt  -> training/checkpoints/last/
    - epoch*.pt or other backup checkpoints -> training/checkpoints/backup/
    """

    for checkpoint_path, result in training_results.items():
        ckpt_path = Path(checkpoint_path)

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        if ckpt_path.suffix != ".pt":
            continue

        ckpt_name = ckpt_path.name.lower()

        if ckpt_name.endswith("best.pt"):
            artifact_dir = "training/checkpoints/best"
        elif ckpt_name.endswith("last.pt"):
            artifact_dir = "training/checkpoints/last"
        else:
            artifact_dir = "training/checkpoints/backup"

        # Log checkpoint file
        mlflow.log_artifact(
            local_path=str(ckpt_path),
            artifact_path=artifact_dir,
        )

        # Dump corresponding result to JSON and log it beside the checkpoint
        result_payload = {
            "checkpoint_path": str(ckpt_path),
            "checkpoint_name": ckpt_path.name,
            "artifact_path": artifact_dir,
            "result": result,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / f"{ckpt_path.stem}_results.json"
            with json_path.open("w", encoding="utf-8") as f:
                json.dump(result_payload, f, indent=2, ensure_ascii=False)

            mlflow.log_artifact(
                local_path=str(json_path),
                artifact_path=artifact_dir,
            )


def log_best_pt(best_pt_path: Path, training_results) -> None:

    best_score = training_results[str(best_pt_path)]["scores"]
    best_metrics = training_results[str(best_pt_path)]["metrics"]
    ped_only_metrics = training_results[str(best_pt_path)]["ped_results"]
    artifact_dir = "training/checkpoints/best"
    # --- Log important model metrics ---
    metrics_to_log = {
        #"best_accuracy": best_score.get("accuracy"),
        "best_robustness": best_score.get("robustness"),
        "best_efficiency": best_score.get("efficiency"),
        "best_overall": best_score.get("overall"),
        "best_map50": best_metrics.get("map50"),
        "best_precision": best_metrics.get("precision"),
        "best_recall": best_metrics.get("recall"),
        "best_classes_present": best_metrics.get("classes_present"),
        "best_total_gt": best_metrics.get("total_gt"),
        "best_ped_map50": ped_only_metrics.get("map50"),
    }

    for name, value in metrics_to_log.items():
        if value is not None:
            mlflow.log_metric(name, float(value))

    # --- Log useful params / tags for traceability ---
    mlflow.log_param("best_checkpoint_path", str(best_pt_path))
    if best_metrics.get("iou_threshold") is not None:
        mlflow.log_param("eval_iou_threshold", best_metrics["iou_threshold"])
    if best_metrics.get("score_threshold") is not None:
        mlflow.log_param("eval_score_threshold", best_metrics["score_threshold"])

    mlflow.set_tag("selected_checkpoint", str(best_pt_path))
    mlflow.set_tag("model_type", "pytorch")
    mlflow.set_tag("artifact_path", "pedestrian_detection_model")

    # Log best.pt file
    mlflow.log_artifact(
        local_path=str(best_pt_path),
        artifact_path=artifact_dir,
    )

def go(args):
    # No multiplicity handling; all arguments are single set
    configure_project_mlflow(PROJECT_ROOT)

    with mlflow.start_run(run_name=args.run_name or None):
        mlflow.set_tag("component_name", "training")
        mlflow.set_tag("pipeline_group_id", args.run_name or "")

        log_path = setup_logger(args.run_name + "_training",log_dir=str(PROJECT_ROOT / "logs"))
        # --- Pull input artifact (DVC) ---
        # input_artifact_path = "<input_path>"
        # subprocess.run(["dvc", "pull", "<input_path>.dvc"], check=True)
        # mlflow.set_tag("input_artifact", input_artifact_path)
        args.train_annotations = clean_optional_filename(args.train_annotations)
        args.val_annotations = clean_optional_filename(args.val_annotations)

        best_pt_path,training_results = training.go(args)

        training_results = normalize_checkpoint_results(training_results)

        log_best_pt(best_pt_path, training_results)

        best_model =  load_detection_model(best_pt_path)

        mlflow.pytorch.log_model(
            pytorch_model=best_model,
            artifact_path="pedestrian_detection_model",
            registered_model_name=args.model_name,
        )

        #log_checkpoints_results(training_results)

        image =Path(args.output_model_path) / "loss_curve.png"
        mlflow.log_artifact(str(image), artifact_path="metrics")

        # --- Track and push output artifact (DVC) ---
        # subprocess.run(["dvc", "add", output_artifact_path], check=True)
        # subprocess.run(["dvc", "push"], check=True)
        # mlflow.set_tag("output_artifact", output_artifact_path)
        logger.info("Logs saved to {}".format(str(log_path)))
        mlflow.log_artifact(str(log_path), artifact_path="logs")

        pass




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step: training")
    parser.add_argument(
        "--run_name", type=str,
        required=False,
        default="",
        help="Pipeline group id propagated from the root orchestrator"
    )

    
    parser.add_argument(
        "--random_seed", type=int,
        required=False,
        default=42,
        help="Random seed for reproducibility"
    )
    

    
    parser.add_argument(
        "--batch_size", type=int,
        required=False,
        default=4,
        help="Batch size"
    )
    

    
    parser.add_argument(
        "--epochs", type=int,
        required=False,
        default=15,
        help="Number of training epochs"
    )
    

    
    parser.add_argument(
        "--learning_rate", type=float,
        required=False,
        default=0.005,
        help="Optimizer learning rate"
    )
    

    
    parser.add_argument(
        "--max_images", type=int,
        required=False,
        default=0,
        help="Maximum number of images to use, 0 means all images"
    )
    

    
    parser.add_argument(
        "--model_name", type=str,
        required=False,
        default='frcnn_mobilenet',
        help="Detection model name: frcnn_mobilenet or ssdlite320"
    )

    
    parser.add_argument(
        "--oversample_peds", type=parse_bool,
        required=False,
        default=False,
        help="Enable pedestrian oversampling to reduce class imbalance (true/false)"
    )
    

    
    parser.add_argument(
        "--small_object_aug", type=parse_bool,
        required=False,
        default=False,
        help="Enable augmentation targeted at small pedestrian objects (true/false)"
    )
    

    
    parser.add_argument(
        "--unfreeze_backbone", type=parse_bool,
        required=False,
        default=False,
        help="Whether to unfreeze the model backbone during training (true/false)"
    )
    

    
    parser.add_argument(
        "--unfreeze_epoch", type=int,
        required=False,
        default=3,
        help="1-based epoch at which the backbone is unfrozen"
    )
    

    
    parser.add_argument(
        "--validation_split", type=float,
        required=False,
        default=0.2,
        help="Validation split used when the dataset is not pre-split"
    )
    

    
    parser.add_argument(
        "--data_dir", type=str,
        required=True,
        help="Dataset root directory"
    )
    

    
    parser.add_argument(
        "--train_annotations", type=str,
        required=False,
        default='',
        help="Training annotation filename inside data_dir; when set with val_annotations, pre-split mode is used"
    )
    

    
    parser.add_argument(
        "--val_annotations", type=str,
        required=False,
        default='',
        help="Validation annotation filename inside data_dir; when set with train_annotations, pre-split mode is used"
    )
    

    
    parser.add_argument(
        "--images_dir", type=str,
        required=False,
        default='data_dir/images',
        help="Optional override for the images directory; defaults to data_dir/images"
    )
    

    
    parser.add_argument(
        "--output_model_path", type=str,
        required=False,
        default='Models',
        help="Directory where trained model checkpoints are saved"
    )
    

    
    parser.add_argument(
        "--device", type=str,
        required=False,
        default='auto',
        help="Device selection: auto, cpu, cuda, or specific cuda device such as cuda:0"
    )
    

    args = parser.parse_args()
    sys.exit(go(args))
