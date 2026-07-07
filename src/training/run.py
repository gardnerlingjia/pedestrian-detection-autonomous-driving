#!/usr/bin/env python
"""
Pipeline step: training

Train and evaluate pedestrian detection model

"""
import argparse
import logging
import subprocess
import sys
from pathlib import Path

import mlflow

def _bootstrap_project_root() -> None:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_bootstrap_project_root()

from shared.mlflow_utils import configure_project_mlflow

from shared.helpers import parse_bool

import train_model as training


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()

def go(args):
    # No multiplicity handling; all arguments are single set
    configure_project_mlflow(PROJECT_ROOT)



    with mlflow.start_run(run_name=args.run_name or None):
        mlflow.set_tag("component_name", "training")
        mlflow.set_tag("pipeline_group_id", args.run_name or "")
        # --- Pull input artifact (DVC) ---
        # input_artifact_path = "<input_path>"
        # subprocess.run(["dvc", "pull", "<input_path>.dvc"], check=True)
        # mlflow.set_tag("input_artifact", input_artifact_path)

        model, weights = training.go(args)

        # --- Log metrics / params (MLflow tracking) ---
        # mlflow.log_param("key", value)
        # mlflow.log_metric("metric", value)

        # --- Track and push output artifact (DVC) ---
        # subprocess.run(["dvc", "add", output_artifact_path], check=True)
        # subprocess.run(["dvc", "push"], check=True)
        # mlflow.set_tag("output_artifact", output_artifact_path)
        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path="pedestrian_detection_model",
            registered_model_name=args.model_name,
        )
        mlflow.log_artifact(weights, artifact_path="trained_model/checkpoints")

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
        default='',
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
