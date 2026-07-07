"""
Pipeline orchestrator for pedestrian_detection.
Driven by Hydra config (params.yaml). Run with:

    mlflow run . -P steps=all
    mlflow run . -P steps=download,training
    mlflow run . -P hydra_options="training.epochs=20"
"""
import os
import sys
import uuid
from pathlib import Path
import mlflow
import hydra
from omegaconf import DictConfig



def _serialize_param(value):
    return "" if value is None else str(value)


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.mlflow_utils import configure_project_mlflow


_steps = [
    "data_ingestion",
    "data_augmentation",
    "split",
    "training",
    "inference",
]

@hydra.main(version_base=None, config_name="params", config_path=".")
def go(config: DictConfig):
    main_cfg = config.get("main", {})
    experiment_name = str(main_cfg.get("experiment_name", "dev"))
    os.environ["MLFLOW_EXPERIMENT_NAME"] = experiment_name
    configure_project_mlflow(PROJECT_ROOT)
    pipeline_group_id = f"{experiment_name}-{uuid.uuid4().hex[-4:]}"
    steps_par = str(main_cfg.get("steps", "all"))
    active_steps = [s.strip() for s in steps_par.split(",") if s.strip()] if steps_par != "all" else _steps

    # ── src/ steps ─────────────────────────────────────────────────────────────
    if "data_ingestion" in active_steps:
        step_cfg_runtime = config.get("data_ingestion", {})
        mlflow.run(
            os.path.join(hydra.utils.get_original_cwd(), "src", "data_ingestion"),
            "main",
            env_manager="local",
            parameters={
                "run_name": _serialize_param(pipeline_group_id),
                "url": _serialize_param(step_cfg_runtime.get("url", '')),
                "output_root": _serialize_param(step_cfg_runtime.get("output_root", 'ingested_data')),
            },
        )
    if "data_augmentation" in active_steps:
        step_cfg_runtime = config.get("data_augmentation", {})
        mlflow.run(
            os.path.join(hydra.utils.get_original_cwd(), "src", "data_augmentation"),
            "main",
            env_manager="local",
            parameters={
                "run_name": _serialize_param(pipeline_group_id),
                "source_root": _serialize_param(step_cfg_runtime.get("source_root", '')),
                "output_root": _serialize_param(step_cfg_runtime.get("output_root", 'augmented_data')),
                "augmentation_config": _serialize_param(step_cfg_runtime.get("augmentation_config", {})),
            },
        )
    if "split" in active_steps:
        step_cfg_runtime = config.get("split", {})
        mlflow.run(
            os.path.join(hydra.utils.get_original_cwd(), "src", "split"),
            "main",
            env_manager="local",
            parameters={
                "run_name": _serialize_param(pipeline_group_id),
                "annotations": _serialize_param(step_cfg_runtime.get("annotations", '')),
                "images-dir": _serialize_param(step_cfg_runtime.get("images-dir", '')),
                "output_root": _serialize_param(step_cfg_runtime.get("output_root", 'training_data')),
                "train_ratio": _serialize_param(step_cfg_runtime.get("train_ratio", 0.8)),
                "val_ratio": _serialize_param(step_cfg_runtime.get("val_ratio", 0.1)),
                "test_ratio": _serialize_param(step_cfg_runtime.get("test_ratio", 0.1)),
                "seed": _serialize_param(step_cfg_runtime.get("seed", 42)),
                "extensions": _serialize_param(step_cfg_runtime.get("extensions", '.jpg,.jpeg,.png')),
                "remove-empty-objects": _serialize_param(step_cfg_runtime.get("remove-empty-objects", True)),
                "check-only": _serialize_param(step_cfg_runtime.get("check-only", True)),
            },
        )
    if "training" in active_steps:
        step_cfg_runtime = config.get("training", {})
        mlflow.run(
            os.path.join(hydra.utils.get_original_cwd(), "src", "training"),
            "main",
            env_manager="local",
            parameters={
                "run_name": _serialize_param(pipeline_group_id),
                "random_seed": _serialize_param(step_cfg_runtime.get("random_seed", 42)),
                "batch_size": _serialize_param(step_cfg_runtime.get("batch_size", 4)),
                "epochs": _serialize_param(step_cfg_runtime.get("epochs", 15)),
                "learning_rate": _serialize_param(step_cfg_runtime.get("learning_rate", 0.005)),
                "max_images": _serialize_param(step_cfg_runtime.get("max_images", 0)),
                "model_name": _serialize_param(step_cfg_runtime.get("model_name", 'frcnn_mobilenet')),
                "run_name": _serialize_param(step_cfg_runtime.get("run_name", '')),
                "oversample_peds": _serialize_param(step_cfg_runtime.get("oversample_peds", False)),
                "small_object_aug": _serialize_param(step_cfg_runtime.get("small_object_aug", False)),
                "unfreeze_backbone": _serialize_param(step_cfg_runtime.get("unfreeze_backbone", False)),
                "unfreeze_epoch": _serialize_param(step_cfg_runtime.get("unfreeze_epoch", 3)),
                "validation_split": _serialize_param(step_cfg_runtime.get("validation_split", 0.2)),
                "data_dir": _serialize_param(step_cfg_runtime.get("data_dir", '')),
                "train_annotations": _serialize_param(step_cfg_runtime.get("train_annotations", '')),
                "val_annotations": _serialize_param(step_cfg_runtime.get("val_annotations", '')),
                "images_dir": _serialize_param(step_cfg_runtime.get("images_dir", '')),
                "output_model_path": _serialize_param(step_cfg_runtime.get("output_model_path", 'Models')),
                "device": _serialize_param(step_cfg_runtime.get("device", 'auto')),
            },
        )
    if "inference" in active_steps:
        step_cfg_runtime = config.get("inference", {})
        mlflow.run(
            os.path.join(hydra.utils.get_original_cwd(), "src", "inference"),
            "main",
            env_manager="local",
            parameters={
                "run_name": _serialize_param(pipeline_group_id),
                "source": _serialize_param(step_cfg_runtime.get("source", '')),
                "output_dir": _serialize_param(step_cfg_runtime.get("output_dir", '')),
                "model_path": _serialize_param(step_cfg_runtime.get("model_path", '')),
                "conf_threshold": _serialize_param(step_cfg_runtime.get("conf_threshold", 0.25)),
                "device": _serialize_param(step_cfg_runtime.get("device", 0)),
                "font_scale": _serialize_param(step_cfg_runtime.get("font_scale", None)),
            },
        )
    # ── components/ ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sys.exit(go())
