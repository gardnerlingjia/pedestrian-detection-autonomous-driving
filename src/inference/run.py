#!/usr/bin/env python
"""
Pipeline step: inference

Run Pedestrian Detection inference on source (image dir, video file, webcam, RTSP stream) and save annotated output

"""
import argparse
import logging
import subprocess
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

import inference as predict


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()

def go(args):
    # No multiplicity handling; all arguments are single set
    configure_project_mlflow(PROJECT_ROOT)

    model_path = str(args.model_path)
    local_path = Path(model_path)

    if local_path.is_file():
        logger.info(f"Loading model from checkpoint {local_path}")
        pulled_model = load_detection_model(local_path)
    else:
        logger.info(f"Pulling model from {model_path}")
        pulled_model = mlflow.pytorch.load_model(model_path)

    source_file = args.source
    out_dir = args.output_dir
    conf_threshold = args.conf_threshold
    device = args.device

    with mlflow.start_run(run_name=args.run_name or None):
        mlflow.set_tag("component_name", "inference")
        mlflow.set_tag("pipeline_group_id", args.run_name or "")
        # --- Pull input artifact (DVC) ---
        # input_artifact_path = "<input_path>"
        # subprocess.run(["dvc", "pull", "<input_path>.dvc"], check=True)
        # mlflow.set_tag("input_artifact", input_artifact_path)

        predict.run_video_inference_batch(model=pulled_model,
                                    video_path=source_file,
                                    output_path=out_dir,
                                    score_thresh=conf_threshold,
                                    device=device)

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
    parser = argparse.ArgumentParser(description="Step: inference")
    parser.add_argument(
        "--run_name", type=str,
        required=False,
        default="",
        help="Pipeline group id propagated from the root orchestrator"
    )

    
    parser.add_argument(
        "--source", type=str,
        required=True,
        help="Inference source: local image/video path, directory, webcam index (0), or RTSP/HTTP stream URL"
    )
    

    
    parser.add_argument(
        "--output_dir", type=str,
        required=True,
        help="Output directory for annotated frames or images"
    )
    

    
    parser.add_argument(
        "--model_path", type=str,
        required=True,
        help="Path or URI to the model checkpoint (.pt file). URI can be mlflow version path e.g., 'models:/pedestrian_detection/1' or local path e.g., 'Models/frcnn_mobilenet_epoch_15.pt'"
    )
    

    
    parser.add_argument(
        "--conf_threshold", type=float,
        required=True,
        help="Minimum detection confidence to annotate"
    )
    

    
    parser.add_argument(
        "--device", type=int,
        required=True,
        help="GPU device index"
    )
    

    args = parser.parse_args()
    sys.exit(go(args))
