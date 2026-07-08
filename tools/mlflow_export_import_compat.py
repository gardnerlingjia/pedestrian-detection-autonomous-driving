#!/usr/bin/env python
"""Portable MLflow export/import wrapper for this project.

This wrapper applies small runtime compatibility patches for
`mlflow-export-import==1.2.0` on Windows and MLflow 3.x, then delegates to the
package's export/import functions. It avoids editing `.venv/site-packages`, so
it works consistently on fresh machines.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlparse

import mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _is_remote_tracking_uri(uri: str | None) -> bool:
    return urlparse(uri or "").scheme in {"http", "https"}


def _mask_secret(value: str | None) -> str:
    if not value:
        return "<missing>"
    if len(value) <= 8:
        return "********"
    return f"{value[:4]}...{value[-4:]}"


def validate_remote_tracking_auth(
    write_test: bool = False,
    experiment_name: str = "_mlflow_import_preflight",
) -> None:
    """Validate DagsHub/remote MLflow credentials before a long import starts."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or mlflow.get_tracking_uri()
    if not _is_remote_tracking_uri(tracking_uri):
        return

    username = (os.environ.get("MLFLOW_TRACKING_USERNAME") or "").strip()
    password = (os.environ.get("MLFLOW_TRACKING_PASSWORD") or "").strip()
    missing = []
    if not username:
        missing.append("MLFLOW_TRACKING_USERNAME")
    if not password:
        missing.append("MLFLOW_TRACKING_PASSWORD")
    if missing:
        raise RuntimeError(
            "Remote MLflow tracking requires these environment variables: "
            + ", ".join(missing)
            + ". For DagsHub, use your DagsHub username and an access token as password."
        )

    print("Remote MLflow preflight:")
    print(f"  MLFLOW_TRACKING_URI={tracking_uri}")
    print(f"  MLFLOW_TRACKING_USERNAME={username}")
    print(f"  MLFLOW_TRACKING_PASSWORD={_mask_secret(password)}")

    client = mlflow.tracking.MlflowClient()
    try:
        client.search_experiments(max_results=1)
    except Exception as exc:
        raise RuntimeError(
            "Cannot read experiments from remote MLflow. Check URI, username, token, and repo access."
        ) from exc

    if write_test:
        try:
            experiment = client.get_experiment_by_name(experiment_name)
            experiment_id = experiment.experiment_id if experiment else client.create_experiment(experiment_name)
            run = client.create_run(experiment_id)
            client.set_terminated(run.info.run_id)
            print(f"  Write test succeeded: created and terminated run {run.info.run_id}")
        except Exception as exc:
            raise RuntimeError(
                "Remote MLflow write test failed. A 403 on /runs/create usually means "
                "the DagsHub token/user does not have write access to this repository."
            ) from exc


def apply_mlflow_export_import_patches() -> None:
    """Patch mlflow-export-import at runtime for Windows + MLflow 3.x."""
    from mlflow_export_import.common import http_client, io_utils, mlflow_utils
    from mlflow_export_import.common import filesystem as _filesystem

    def http_client_init(self, api_name, host=None, token=None):
        if host is None:
            host, token = http_client.mlflow_utils.get_mlflow_host_token()
            if host is None:
                raise http_client.MlflowExportImportException(
                    "MLflow host or token is not configured correctly"
                )
        self.api_uri = f"{host.rstrip('/')}/{api_name.lstrip('/')}"
        self.token = token

    def write_file(path, content, file_type=None):
        path = _filesystem.mk_local_path(path)
        if path.endswith(".json"):
            with open(path, "w", encoding="utf-8") as file:
                file.write(json.dumps(content, indent=2, default=str) + "\n")
        elif io_utils._is_yaml(path, file_type):
            with open(path, "w", encoding="utf-8") as file:
                io_utils.yaml.dump(content, file)
        else:
            with open(path, "wb") as file:
                file.write(content)

    def set_experiment(mlflow_client, dbx_client, exp_name, tags=None):
        """Set/create experiment safely, including OSS MLflow/DagsHub existing-name cases."""
        if not tags:
            tags = {}

        exp = mlflow_client.get_experiment_by_name(exp_name)
        if exp is not None:
            print(f"Using existing experiment '{exp.name}' with location '{exp.artifact_location}'")
            return exp.experiment_id

        try:
            exp_id = mlflow_client.create_experiment(exp_name, tags=tags)
            exp = mlflow_client.get_experiment(exp_id)
            print(f"Created experiment '{exp.name}' with location '{exp.artifact_location}'")
            return exp.experiment_id
        except Exception as exc:
            # mlflow-export-import only handles RestException. Local SQL stores can raise
            # MlflowException/IntegrityError on duplicate experiment names, especially when
            # its bulk importer accidentally creates experiments concurrently.
            if "already exists" not in str(exc).lower() and "resource_already_exists" not in str(exc).lower():
                raise
            exp = mlflow_client.get_experiment_by_name(exp_name)
            if exp is None:
                raise
            print(f"Using existing experiment '{exp.name}' with location '{exp.artifact_location}'")
            return exp.experiment_id

    http_client.HttpClient.__init__ = http_client_init
    io_utils.write_file = write_file
    mlflow_utils.set_experiment = set_experiment


def export_all(args: argparse.Namespace) -> None:
    apply_mlflow_export_import_patches()
    from mlflow_export_import.bulk.export_all import export_all as package_export_all

    package_export_all(
        output_dir=args.output_dir,
        notebook_formats=args.notebook_formats,
        use_threads=args.use_threads,
    )


def import_all(args: argparse.Namespace) -> None:
    apply_mlflow_export_import_patches()
    from mlflow_export_import.bulk.import_models import import_all as package_import_all

    validate_remote_tracking_auth(write_test=args.preflight_write_test)

    if args.skip_models:
        import_experiments_from_dir(
            os.path.join(args.input_dir, "experiments"),
            args.use_src_user_id,
            args.import_source_tags,
        )
        return

    client = mlflow.tracking.MlflowClient()
    package_import_all(
        client=client,
        input_dir=args.input_dir,
        delete_model=args.delete_model,
        use_src_user_id=args.use_src_user_id,
        import_source_tags=args.import_source_tags,
        verbose=args.verbose,
        use_threads=args.use_threads,
    )


def import_experiments_from_dir(
    input_dir: str,
    use_src_user_id: bool = False,
    import_source_tags: bool = False,
) -> None:
    from mlflow_export_import.common import io_utils
    from mlflow_export_import.experiment.import_experiment import ExperimentImporter

    client = mlflow.tracking.MlflowClient()
    experiments_info = io_utils.read_file_mlflow(os.path.join(input_dir, "experiments.json"))["experiments"]
    importer = ExperimentImporter(
        client,
        import_source_tags=import_source_tags,
        use_src_user_id=use_src_user_id,
    )

    print(f"Importing {len(experiments_info)} experiments sequentially from '{input_dir}'")
    for experiment in experiments_info:
        experiment_input_dir = os.path.join(input_dir, experiment["id"])
        print(f"Importing experiment '{experiment['name']}' from '{experiment_input_dir}'")
        importer.import_experiment(experiment["name"], experiment_input_dir)


def import_experiments(args: argparse.Namespace) -> None:
    apply_mlflow_export_import_patches()
    validate_remote_tracking_auth(write_test=args.preflight_write_test)
    import_experiments_from_dir(args.input_dir, args.use_src_user_id, args.import_source_tags)


def _find_imported_run(client: mlflow.tracking.MlflowClient, experiment_name: str, source_run_id: str):
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return None

    for run in client.search_runs([experiment.experiment_id], max_results=50000):
        if run.data.tags.get("mlflow_exim.run_info.run_id") == source_run_id:
            return run
    return None


def register_models(args: argparse.Namespace) -> None:
    """Create registered models on the destination server from imported run artifacts."""
    apply_mlflow_export_import_patches()
    validate_remote_tracking_auth(write_test=False)
    client = mlflow.tracking.MlflowClient()
    models_root = Path(args.input_dir) / "models"
    models_index_path = models_root / "models.json"

    with open(models_index_path, "r", encoding="utf-8") as file:
        models_index = json.load(file)["mlflow"]["models"]

    for model_name in models_index:
        model_json_path = models_root / model_name / "model.json"
        with open(model_json_path, "r", encoding="utf-8") as file:
            registered_model = json.load(file)["mlflow"]["registered_model"]

        try:
            client.create_registered_model(
                name=model_name,
                description=registered_model.get("description"),
                tags={tag["key"]: tag["value"] for tag in registered_model.get("tags", [])}
                if isinstance(registered_model.get("tags"), list)
                else registered_model.get("tags") or {},
            )
            print(f"Created registered model '{model_name}'")
        except Exception as exc:
            if "already exists" not in str(exc).lower() and "resource_already_exists" not in str(exc).lower():
                raise
            print(f"Using existing registered model '{model_name}'")

        versions = registered_model.get("versions", [])
        if args.latest_only and versions:
            versions = [max(versions, key=lambda version: int(version["version"]))]

        for version in versions:
            source_run_id = version["run_id"]
            experiment_name = version.get("_experiment_name") or args.experiment_name
            if not experiment_name:
                raise RuntimeError(
                    f"Cannot register model '{model_name}' version {version['version']}: "
                    "missing experiment name. Pass --experiment-name."
                )

            imported_run = _find_imported_run(client, experiment_name, source_run_id)
            if imported_run is None:
                raise RuntimeError(
                    f"Could not find imported destination run for source run '{source_run_id}' "
                    f"in experiment '{experiment_name}'. Re-import with --import-source-tags first."
                )

            source = f"{imported_run.info.artifact_uri.rstrip('/')}/{args.artifact_path.strip('/')}"
            print(
                f"Registering model '{model_name}' from imported run "
                f"{imported_run.info.run_id} source '{source}'"
            )
            created_version = client.create_model_version(
                name=model_name,
                source=source,
                run_id=imported_run.info.run_id,
                description=version.get("description"),
                tags=version.get("tags") or {},
            )

            current_stage = version.get("current_stage")
            if current_stage and current_stage != "None":
                client.transition_model_version_stage(model_name, created_version.version, current_stage)
            print(f"Created registered model version '{model_name}' v{created_version.version}")


def preflight(args: argparse.Namespace) -> None:
    validate_remote_tracking_auth(write_test=args.write_test, experiment_name=args.experiment_name)
    print("Remote MLflow preflight completed successfully.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Portable MLflow export/import wrapper")
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export-all", help="Export all experiments and registered models")
    export_parser.add_argument("--output-dir", required=True)
    export_parser.add_argument("--notebook-formats", default="")
    export_parser.add_argument("--use-threads", action="store_true")
    export_parser.set_defaults(func=export_all)

    import_parser = subparsers.add_parser("import-all", help="Import all experiments and registered models")
    import_parser.add_argument("--input-dir", required=True)
    import_parser.add_argument("--delete-model", action="store_true")
    import_parser.add_argument("--use-src-user-id", action="store_true")
    import_parser.add_argument("--import-source-tags", action="store_true")
    import_parser.add_argument("--verbose", action="store_true")
    import_parser.add_argument("--use-threads", action="store_true")
    import_parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Import only experiments/runs/artifacts from a full export directory and skip registered models.",
    )
    import_parser.add_argument("--preflight-write-test", action="store_true")
    import_parser.set_defaults(func=import_all)

    import_exps_parser = subparsers.add_parser("import-experiments", help="Import experiments only")
    import_exps_parser.add_argument("--input-dir", required=True)
    import_exps_parser.add_argument("--use-src-user-id", action="store_true")
    import_exps_parser.add_argument("--import-source-tags", action="store_true")
    import_exps_parser.add_argument("--use-threads", action="store_true")
    import_exps_parser.add_argument("--preflight-write-test", action="store_true")
    import_exps_parser.set_defaults(func=import_experiments)

    register_parser = subparsers.add_parser(
        "register-models",
        help="Create registered models from already imported runs/artifacts",
    )
    register_parser.add_argument("--input-dir", required=True)
    register_parser.add_argument(
        "--artifact-path",
        default="trained_model/checkpoints/frcnn_mobilenet_final.pt",
        help="Artifact path inside each imported run to use as the model version source.",
    )
    register_parser.add_argument(
        "--experiment-name",
        default=None,
        help="Fallback experiment name if model metadata does not contain one.",
    )
    register_parser.add_argument("--latest-only", action="store_true")
    register_parser.set_defaults(func=register_models)

    preflight_parser = subparsers.add_parser(
        "preflight",
        help="Validate remote MLflow credentials and optionally write permissions",
    )
    preflight_parser.add_argument("--write-test", action="store_true")
    preflight_parser.add_argument("--experiment-name", default="_mlflow_import_preflight")
    preflight_parser.set_defaults(func=preflight)

    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



