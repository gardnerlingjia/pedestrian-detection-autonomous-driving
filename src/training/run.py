#!/usr/bin/env python
"""
Pipeline step: training

Train and evaluate Pedestrian detection model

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


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()

def go(args):
    # No multiplicity handling; all arguments are single set
    configure_project_mlflow(PROJECT_ROOT)



    with mlflow.start_run(run_name=args.run_name or None):
        mlflow.set_tag("step_name", "training")
        mlflow.set_tag("pipeline_group_id", args.run_name or "")
        # --- Pull input artifact (DVC) ---
        # input_artifact_path = "<input_path>"
        # subprocess.run(["dvc", "pull", "<input_path>.dvc"], check=True)
        # mlflow.set_tag("input_artifact", input_artifact_path)

        # TODO: implement step logic here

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
    parser = argparse.ArgumentParser(description="Step: training")
    parser.add_argument(
        "--run_name", type=str,
        required=False,
        default="",
        help="Pipeline group id propagated from the root orchestrator"
    )

    
    parser.add_argument(
        "--dataset_root", type=str,
        required=True,
        help="dataset root used for training"
    )
    

    
    parser.add_argument(
        "--model_name", type=str,
        required=False,
        default='yolo8n.pt',
        help="Base Classification model name (e.g., yolo8n.pt)"
    )
    

    
    parser.add_argument(
        "--run_name", type=str,
        required=False,
        default='pedestrian_detection_xyz',
        help="Run name under output/runs"
    )
    

    
    parser.add_argument(
        "--epochs", type=int,
        required=False,
        default=50,
        help="Number of training epochs"
    )
    

    
    parser.add_argument(
        "--imgsz", type=int,
        required=False,
        default=640,
        help="Input image size"
    )
    

    
    parser.add_argument(
        "--batch", type=int,
        required=False,
        default=-1,
        help="Batch size (-1 enables AutoBatch)"
    )
    

    
    parser.add_argument(
        "--device", type=int,
        required=False,
        default=0,
        help="GPU device index"
    )
    

    
    parser.add_argument(
        "--workers", type=int,
        required=False,
        default=10,
        help="Data loader workers"
    )
    

    args = parser.parse_args()
    sys.exit(go(args))
