#!/usr/bin/env python
"""
Pipeline step: split

Split  dataset into train/val/test annotations file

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

from shared.helpers import parse_bool, abs_path


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()

def go(args):
    # No multiplicity handling; all arguments are single set
    configure_project_mlflow(PROJECT_ROOT)



    with mlflow.start_run(run_name=args.run_name or None):
        mlflow.set_tag("step_name", "split")
        mlflow.set_tag("pipeline_group_id", args.run_name or "")
        # --- Pull input artifact (DVC) ---
        # input_artifact_path = "<input_path>"
        # subprocess.run(["dvc", "pull", "<input_path>.dvc"], check=True)
        # mlflow.set_tag("input_artifact", input_artifact_path)

        logger.info("Running split step with the following arguments: %s", args)
        annot_path = abs_path(Path(args.annotations))
        image_dir = abs_path(Path(args.images_dir))
        logger.info(f"Annotation File {annot_path} exist: {annot_path.is_file()}")
        logger.info(f"Image Folder Dir {image_dir} exist: {image_dir.is_dir()}")

        # --- Log metrics / params (MLflow tracking) ---
        # mlflow.log_param("key", value)
        # mlflow.log_metric("metric", value)

        # --- Track and push output artifact (DVC) ---
        # output_artifact_path = "<output_path>"
        # subprocess.run(["dvc", "add", output_artifact_path], check=True)
        # subprocess.run(["dvc", "push"], check=True)
        # mlflow.set_tag("output_artifact", output_artifact_path)
        # mlflow.log_artifact(output_artifact_path)

        pass




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step: split")
    parser.add_argument(
        "--run_name", type=str,
        required=False,
        default="",
        help="Pipeline group id propagated from the root orchestrator"
    )

    
    parser.add_argument(
        "--annotations", type=str,
        required=True,
        help="Path to annotations.json from Source raw dataset"
    )
    

    
    parser.add_argument(
        "--images-dir", type=str,
        required=True,
        help="Path to folder containing raw dataset image files"
    )
    

    
    parser.add_argument(
        "--output_root", type=str,
        required=False,
        default='training_data',
        help="Output split dataset root"
    )
    

    
    parser.add_argument(
        "--train_ratio", type=float,
        required=False,
        default=0.8,
        help="Training split ratio"
    )
    

    
    parser.add_argument(
        "--val_ratio", type=float,
        required=False,
        default=0.1,
        help="Validation split ratio"
    )
    

    
    parser.add_argument(
        "--test_ratio", type=float,
        required=False,
        default=0.1,
        help="Test split ratio"
    )
    

    
    parser.add_argument(
        "--seed", type=int,
        required=False,
        default=42,
        help="Random seed"
    )
    

    
    parser.add_argument(
        "--extensions", type=str,
        required=False,
        default='.jpg,.jpeg,.png',
        help="Comma-separated image extensions to include"
    )
    

    
    parser.add_argument(
        "--remove-empty-objects", type=parse_bool,
        required=False,
        default=True,
        help="Deprecated: empty-object entries are removed by default unless --check-only is used (true/false)"
    )
    

    
    parser.add_argument(
        "--check-only", type=parse_bool,
        required=False,
        default=True,
        help="Only report issues without removing image entries that have an empty objects list. (true/false)"
    )
    

    args = parser.parse_args()
    sys.exit(go(args))
