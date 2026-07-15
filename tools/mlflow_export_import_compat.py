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
import shutil
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlparse
import urllib.request

import mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


#DEFAULT_DAGSHUB_URI = "https://dagshub.com/kunalchandmare/pedestrian_detection.mlflow"
DEFAULT_DAGSHUB_URI = "https://dagshub.com/kunalchandmare/ped_detect.mlflow"
DEFAULT_DAGSHUB_USERNAME = "kunalchandmare"
DEFAULT_EXPORT_DIR = "mlflow-export-fixed"
DEFAULT_MODEL_ARTIFACT_PATH = "training/checkpoints/best/frcnn_mobilenet_best.pt"


def _parse_name_filter(value: str | None) -> set[str] | None:
    if value is None:
        return None
    names = {name.strip() for name in value.split(",") if name.strip()}
    return names or None


def _is_remote_tracking_uri(uri: str | None) -> bool:
    return urlparse(uri or "").scheme in {"http", "https"}


def _mask_secret(value: str | None) -> str:
    if not value:
        return "<missing>"
    if len(value) <= 8:
        return "********"
    return f"{value[:4]}...{value[-4:]}"


def _sqlite_uri(path: Path) -> str:
    return f"sqlite:///{path.resolve().as_posix()}"


def _file_uri(path: Path) -> str:
    return f"file:///{path.resolve().as_posix()}"


def _http_ready(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            response.read(1)
        return True
    except Exception:
        return False


def _wait_for_http(url: str, timeout_seconds: int = 60) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if _http_ready(url):
            return
        time.sleep(2)
    raise RuntimeError(f"Timed out waiting for MLflow server at {url}")


def validate_remote_tracking_auth(
    write_test: bool = False,
    experiment_name: str = "Default",
    allow_create_experiment: bool = False,
    delete_test_run: bool = True,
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
            if experiment is None:
                if not allow_create_experiment:
                    experiments = client.search_experiments(max_results=1)
                    if not experiments:
                        raise RuntimeError(
                            f"Experiment '{experiment_name}' was not found and no existing experiment is available for write test."
                        )
                    experiment = experiments[0]
                    print(
                        f"  Write-test experiment '{experiment_name}' not found; "
                        f"using existing experiment '{experiment.name}' instead."
                    )
                else:
                    experiment_id = client.create_experiment(experiment_name)
                    experiment = client.get_experiment(experiment_id)

            experiment_id = experiment.experiment_id
            run = client.create_run(experiment_id)
            client.set_tag(run.info.run_id, "mlflow_import_preflight", "true")
            client.set_terminated(run.info.run_id)
            if delete_test_run:
                client.delete_run(run.info.run_id)
                print(f"  Write test succeeded: created, terminated, and deleted test run {run.info.run_id}")
            else:
                print(f"  Write test succeeded: created and terminated run {run.info.run_id}")
        except Exception as exc:
            raise RuntimeError(
                "Remote MLflow write test failed. This can mean missing write access, "
                "an invalid experiment for the remote server, or incompatible server-side validation. "
                f"Original error: {type(exc).__name__}: {exc}"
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
            _parse_name_filter(args.experiments),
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
    experiment_names: set[str] | None = None,
) -> None:
    from mlflow.utils.mlflow_tags import MLFLOW_PARENT_RUN_ID
    from mlflow_export_import.common import io_utils, mlflow_utils, utils
    from mlflow_export_import.common.source_tags import (
        fmt_timestamps,
        mk_source_tags_mlflow_tag,
        set_source_tags_for_field,
    )
    from mlflow_export_import.run.import_run import RunImporter

    client = mlflow.tracking.MlflowClient()
    experiments_info = io_utils.read_file_mlflow(os.path.join(input_dir, "experiments.json"))["experiments"]
    if experiment_names is not None:
        available_names = {experiment["name"] for experiment in experiments_info}
        missing_names = sorted(experiment_names - available_names)
        if missing_names:
            raise RuntimeError(
                f"Requested experiment(s) not found in export metadata: {missing_names}. "
                f"Available experiments: {sorted(available_names)}"
            )
        experiments_info = [experiment for experiment in experiments_info if experiment["name"] in experiment_names]

    importer = RunImporter(
        client,
        import_source_tags=import_source_tags,
        use_src_user_id=use_src_user_id,
    )

    print(f"Importing {len(experiments_info)} experiments sequentially from '{input_dir}'")
    for experiment in experiments_info:
        experiment_input_dir = os.path.join(input_dir, experiment["id"])
        print(f"Importing experiment '{experiment['name']}' from '{experiment_input_dir}'")
        experiment_export = io_utils.read_file(os.path.join(experiment_input_dir, "experiment.json"))
        experiment_info = io_utils.get_info(experiment_export)
        experiment_payload = io_utils.get_mlflow(experiment_export)
        experiment_metadata = experiment_payload["experiment"]

        tags = experiment_metadata["tags"]
        if import_source_tags:
            tags = {**tags, **mk_source_tags_mlflow_tag(tags)}
            set_source_tags_for_field(experiment_metadata, tags)
            fmt_timestamps("creation_time", experiment_metadata, tags)
            fmt_timestamps("last_update_time", experiment_metadata, tags)

        mlflow_utils.set_experiment(client, importer.dbx_client, experiment["name"], tags)
        existing_runs_by_source_id = _existing_runs_by_source_id(client, experiment["name"])
        run_ids_map = {}
        failed_run_ids = set(experiment_info.get("failed_runs", []))

        for source_run_id in experiment_payload["runs"]:
            source_run_dir = os.path.join(experiment_input_dir, source_run_id)
            source_run = io_utils.read_file_mlflow(os.path.join(source_run_dir, "run.json"))
            source_parent_run_id = source_run["tags"].get(MLFLOW_PARENT_RUN_ID)

            existing_run = existing_runs_by_source_id.get(source_run_id)
            if existing_run is not None:
                print(
                    f"Skipping already imported source run '{source_run_id}' "
                    f"-> destination run '{existing_run.info.run_id}'"
                )
                _apply_source_run_status(client, existing_run.info.run_id, source_run)
                run_ids_map[source_run_id] = {
                    "dst_run_id": existing_run.info.run_id,
                    "src_parent_run_id": source_parent_run_id,
                }
                continue

            if source_run_id in failed_run_ids:
                print(f"Skipping source run '{source_run_id}' because it was marked failed in export metadata")
                continue

            destination_run, imported_parent_run_id = importer.import_run(experiment["name"], source_run_dir)
            _apply_source_run_status(client, destination_run.info.run_id, source_run)
            run_ids_map[source_run_id] = {
                "dst_run_id": destination_run.info.run_id,
                "src_parent_run_id": imported_parent_run_id,
            }

        utils.nested_tags(client, run_ids_map)


def _existing_runs_by_source_id(client: mlflow.tracking.MlflowClient, experiment_name: str) -> dict[str, Any]:
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return {}

    result = {}
    for run in client.search_runs([experiment.experiment_id], max_results=50000):
        source_run_id = run.data.tags.get("mlflow_exim.run_info.run_id")
        if source_run_id and source_run_id not in result:
            result[source_run_id] = run
    return result


def _apply_source_run_status(client: mlflow.tracking.MlflowClient, destination_run_id: str, source_run: dict[str, Any]) -> None:
    """Preserve the source run terminal status on the imported destination run."""
    source_info = source_run.get("info", {})
    source_status = source_info.get("status")
    if source_status not in {"FINISHED", "FAILED", "KILLED"}:
        return

    destination_run = client.get_run(destination_run_id)
    if destination_run.info.status == source_status:
        return

    end_time = source_info.get("end_time")
    client.set_terminated(destination_run_id, status=source_status, end_time=end_time)
    print(
        f"Updated imported run '{destination_run_id}' status "
        f"from '{destination_run.info.status}' to source status '{source_status}'"
    )


def import_experiments(args: argparse.Namespace) -> None:
    apply_mlflow_export_import_patches()
    validate_remote_tracking_auth(write_test=args.preflight_write_test)
    import_experiments_from_dir(
        args.input_dir,
        args.use_src_user_id,
        args.import_source_tags,
        _parse_name_filter(args.experiments),
    )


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
    experiment_names = _parse_name_filter(args.experiments)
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
        if experiment_names is not None:
            versions = [
                version
                for version in versions
                if (version.get("_experiment_name") or args.experiment_name) in experiment_names
            ]
            if not versions:
                print(f"Skipping model '{model_name}' because no versions match experiments {sorted(experiment_names)}")
                continue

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
            version_tags = version.get("tags") or {}
            version_tags = {
                **version_tags,
                "mlflow_import_source_run_id": source_run_id,
                "mlflow_import_source_model_version": str(version.get("version", "")),
            }

            existing_versions = client.search_model_versions(f"name = '{model_name}'")
            existing_version = next(
                (
                    existing
                    for existing in existing_versions
                    if existing.run_id == imported_run.info.run_id
                    and str(existing.source).rstrip("/") == source.rstrip("/")
                ),
                None,
            )
            if existing_version is not None:
                print(
                    f"Skipping existing registered model version '{model_name}' "
                    f"v{existing_version.version} for imported run {imported_run.info.run_id}"
                )
                continue

            print(
                f"Registering model '{model_name}' from imported run "
                f"{imported_run.info.run_id} source '{source}'"
            )
            created_version = client.create_model_version(
                name=model_name,
                source=source,
                run_id=imported_run.info.run_id,
                description=version.get("description"),
                tags=version_tags,
            )

            current_stage = version.get("current_stage")
            if current_stage and current_stage != "None":
                client.transition_model_version_stage(model_name, created_version.version, current_stage)
            print(f"Created registered model version '{model_name}' v{created_version.version}")


def dedupe_runs(args: argparse.Namespace) -> None:
    """Report or soft-delete duplicate imported runs grouped by original source run ID."""
    validate_remote_tracking_auth(write_test=False)
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(args.experiment_name)
    if experiment is None:
        raise RuntimeError(f"Experiment '{args.experiment_name}' was not found")

    groups: dict[str, list[Any]] = {}
    untracked_runs = []
    for run in client.search_runs([experiment.experiment_id], max_results=50000):
        source_run_id = run.data.tags.get("mlflow_exim.run_info.run_id")
        if not source_run_id:
            untracked_runs.append(run)
            continue
        groups.setdefault(source_run_id, []).append(run)

    duplicate_groups = {source_id: runs for source_id, runs in groups.items() if len(runs) > 1}
    print(f"Experiment '{args.experiment_name}' total active runs scanned: {sum(len(runs) for runs in groups.values()) + len(untracked_runs)}")
    print(f"Runs with source-id tags: {sum(len(runs) for runs in groups.values())}")
    print(f"Runs without source-id tags: {len(untracked_runs)}")
    print(f"Duplicate source-run groups: {len(duplicate_groups)}")

    if untracked_runs:
        print("Runs without source-id tags:")
        for run in sorted(untracked_runs, key=lambda item: item.info.start_time or 0):
            print(
                f"  run_id={run.info.run_id}, "
                f"run_name={run.data.tags.get('mlflow.runName', run.info.run_name)}, "
                f"start_time={run.info.start_time}"
            )

    tagged_count = sum(len(runs) for runs in groups.values())
    untracked_count = len(untracked_runs)
    if args.expect_tagged_count is not None and tagged_count != args.expect_tagged_count:
        raise RuntimeError(
            f"Refusing cleanup: expected {args.expect_tagged_count} tagged runs, found {tagged_count}."
        )
    if args.expect_untagged_count is not None and untracked_count != args.expect_untagged_count:
        raise RuntimeError(
            f"Refusing cleanup: expected {args.expect_untagged_count} untagged runs, found {untracked_count}."
        )

    deleted_count = 0
    for source_run_id, runs in sorted(duplicate_groups.items()):
        runs = sorted(runs, key=lambda run: run.info.start_time or 0)
        keep_run = runs[-1] if args.keep == "latest" else runs[0]
        duplicate_runs = [run for run in runs if run.info.run_id != keep_run.info.run_id]
        print(
            f"source_run_id={source_run_id}: keep={keep_run.info.run_id}, "
            f"duplicates={[run.info.run_id for run in duplicate_runs]}"
        )

        if args.delete:
            for duplicate_run in duplicate_runs:
                client.set_tag(duplicate_run.info.run_id, "mlflow_import_duplicate_of", keep_run.info.run_id)
                client.delete_run(duplicate_run.info.run_id)
                deleted_count += 1

    if args.delete:
        print(f"Soft-deleted {deleted_count} duplicate runs from experiment '{args.experiment_name}'")
    else:
        print("Dry run only. Re-run with --delete to soft-delete duplicates.")

    if args.delete_untagged:
        if not args.delete:
            raise RuntimeError("Use --delete together with --delete-untagged to confirm untagged cleanup.")
        if not groups:
            raise RuntimeError("Refusing to delete untagged runs because no tagged imported runs were found.")
        for run in untracked_runs:
            client.set_tag(run.info.run_id, "mlflow_import_cleanup_reason", "untagged_duplicate_import")
            client.delete_run(run.info.run_id)
        print(f"Soft-deleted {len(untracked_runs)} untagged runs from experiment '{args.experiment_name}'")


def preflight(args: argparse.Namespace) -> None:
    validate_remote_tracking_auth(
        write_test=args.write_test,
        experiment_name=args.experiment_name,
        allow_create_experiment=args.allow_create_experiment,
        delete_test_run=not args.keep_test_run,
    )
    print("Remote MLflow preflight completed successfully.")


def cleanup_preflight(args: argparse.Namespace) -> None:
    """Report or delete old preflight experiments created by earlier wrapper versions."""
    validate_remote_tracking_auth(write_test=False)
    client = mlflow.tracking.MlflowClient()
    experiments = client.search_experiments(max_results=10000)
    matches = [experiment for experiment in experiments if experiment.name.startswith(args.prefix)]

    print(f"Found {len(matches)} active preflight experiment(s) with prefix '{args.prefix}'")
    for experiment in matches:
        runs = client.search_runs([experiment.experiment_id], max_results=10000)
        print(f"  experiment_id={experiment.experiment_id}, name={experiment.name}, active_runs={len(runs)}")
        if args.delete:
            for run in runs:
                client.delete_run(run.info.run_id)
            client.delete_experiment(experiment.experiment_id)
            print(f"  soft-deleted experiment '{experiment.name}'")

    if not args.delete:
        print("Dry run only. Re-run with --delete to soft-delete these experiments.")


def sync_dagshub(args: argparse.Namespace) -> None:
    """Cross-platform one-command local MLflow -> DagsHub sync orchestration."""
    local_uri = f"http://127.0.0.1:{args.local_port}"
    backend_store_uri = _sqlite_uri(PROJECT_ROOT / "mlflow.db")
    artifact_root_uri = _file_uri(PROJECT_ROOT / "mlruns")
    server_process: subprocess.Popen | None = None
    server_log_path = PROJECT_ROOT / "mlflow-local-server.log"

    dagshub_token = args.dagshub_token or os.environ.get("DAGSHUB_TOKEN") or os.environ.get("MLFLOW_TRACKING_PASSWORD")
    dagshub_username = args.dagshub_username or os.environ.get("MLFLOW_TRACKING_USERNAME") or DEFAULT_DAGSHUB_USERNAME
    dagshub_uri = args.dagshub_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_DAGSHUB_URI

    def print_step(message: str) -> None:
        print(f"\n=== {message} ===")

    def ensure_token_if_needed() -> None:
        if args.export_only:
            return
        if not dagshub_token:
            raise RuntimeError(
                "Missing DagsHub token. Set DAGSHUB_TOKEN or MLFLOW_TRACKING_PASSWORD, "
                "or pass --dagshub-token."
            )

    try:
        print_step("Configuration")
        print(f"Repo root:        {PROJECT_ROOT}")
        print(f"Local MLflow URI: {local_uri}")
        print(f"Backend DB:       {backend_store_uri}")
        print(f"Artifact root:    {artifact_root_uri}")
        print(f"DagsHub URI:      {dagshub_uri}")
        print(f"DagsHub user:     {dagshub_username}")
        print(f"Export dir:       {args.output_dir}")

        ensure_token_if_needed()

        if not args.import_only and not args.preflight_only:
            print_step("Start local MLflow server")
            if _http_ready(local_uri):
                print(f"Local MLflow server already running at {local_uri}")
            else:
                command = [
                    sys.executable,
                    "-m",
                    "mlflow",
                    "server",
                    "--backend-store-uri",
                    backend_store_uri,
                    "--default-artifact-root",
                    artifact_root_uri,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(args.local_port),
                ]
                print("Starting:", " ".join(command))
                server_log = open(server_log_path, "w", encoding="utf-8")
                server_process = subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT)
                print(f"Started MLflow server process id {server_process.pid}")
                _wait_for_http(local_uri, timeout_seconds=args.server_timeout)

            print_step("Export local MLflow data")
            os.environ["MLFLOW_TRACKING_URI"] = local_uri
            if args.clean_export:
                shutil.rmtree(PROJECT_ROOT / args.output_dir, ignore_errors=True)
            export_all(
                argparse.Namespace(
                    output_dir=args.output_dir,
                    notebook_formats="",
                    use_threads=False,
                )
            )

        if not args.export_only:
            print_step("Configure DagsHub MLflow credentials")
            os.environ["MLFLOW_TRACKING_URI"] = dagshub_uri
            os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_username
            os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token or ""

            print_step("DagsHub preflight write test")
            validate_remote_tracking_auth(write_test=True, experiment_name=args.preflight_experiment)
            if args.preflight_only:
                print("Preflight-only mode completed.")
                return

            print_step("Import runs/artifacts to DagsHub idempotently")
            import_all(
                argparse.Namespace(
                    input_dir=args.output_dir,
                    delete_model=False,
                    use_src_user_id=False,
                    import_source_tags=True,
                    verbose=False,
                    use_threads=False,
                    skip_models=True,
                    preflight_write_test=True,
                    experiments=args.experiments,
                )
            )

            if not args.skip_register_models:
                print_step("Register models on DagsHub")
                register_models(
                    argparse.Namespace(
                        input_dir=args.output_dir,
                        artifact_path=args.model_artifact_path,
                        experiment_name=None,
                        experiments=args.experiments,
                        latest_only=not args.all_model_versions,
                    )
                )

            if args.cleanup_duplicates:
                print_step("Cleanup duplicate untagged DagsHub runs")
                if args.expected_tagged_count is None or args.expected_untagged_count is None:
                    raise RuntimeError(
                        "--cleanup-duplicates requires --expected-tagged-count and --expected-untagged-count."
                    )
                dedupe_runs(
                    argparse.Namespace(
                        experiment_name=args.cleanup_experiment,
                        keep="latest",
                        delete=True,
                        delete_untagged=True,
                        expect_tagged_count=args.expected_tagged_count,
                        expect_untagged_count=args.expected_untagged_count,
                    )
                )

        print_step("Done")
        print("MLflow export/import workflow completed successfully.")
    finally:
        if server_process is not None and not args.keep_existing_local_server:
            print_step("Stop local MLflow server started by this command")
            server_process.terminate()
            try:
                server_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_process.kill()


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
    import_parser.add_argument("--experiments", default=None, help="Comma-separated experiment names to import.")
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
    import_exps_parser.add_argument("--experiments", default=None, help="Comma-separated experiment names to import.")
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
        default="trained_model/checkpoints/frcnn_mobilenet_best.pt",
        help="Artifact path inside each imported run to use as the model version source.",
    )
    register_parser.add_argument(
        "--experiment-name",
        default=None,
        help="Fallback experiment name if model metadata does not contain one.",
    )
    register_parser.add_argument("--experiments", default=None, help="Comma-separated experiment names whose model versions should be registered.")
    register_parser.add_argument("--latest-only", action="store_true")
    register_parser.set_defaults(func=register_models)

    preflight_parser = subparsers.add_parser(
        "preflight",
        help="Validate remote MLflow credentials and optionally write permissions",
    )
    preflight_parser.add_argument("--write-test", action="store_true")
    preflight_parser.add_argument("--experiment-name", default="Default")
    preflight_parser.add_argument("--allow-create-experiment", action="store_true")
    preflight_parser.add_argument("--keep-test-run", action="store_true")
    preflight_parser.set_defaults(func=preflight)

    cleanup_preflight_parser = subparsers.add_parser(
        "cleanup-preflight",
        help="Report or soft-delete old preflight experiments",
    )
    cleanup_preflight_parser.add_argument("--prefix", default="_mlflow_import_preflight")
    cleanup_preflight_parser.add_argument("--delete", action="store_true")
    cleanup_preflight_parser.set_defaults(func=cleanup_preflight)

    dedupe_parser = subparsers.add_parser(
        "dedupe-runs",
        help="Report or soft-delete duplicate imported runs by source run ID",
    )
    dedupe_parser.add_argument("--experiment-name", required=True)
    dedupe_parser.add_argument("--keep", choices=["earliest", "latest"], default="latest")
    dedupe_parser.add_argument("--delete", action="store_true")
    dedupe_parser.add_argument(
        "--delete-untagged",
        action="store_true",
        help="Soft-delete runs that do not have mlflow_exim.run_info.run_id. Use only for old duplicate imports.",
    )
    dedupe_parser.add_argument("--expect-tagged-count", type=int, default=None)
    dedupe_parser.add_argument("--expect-untagged-count", type=int, default=None)
    dedupe_parser.set_defaults(func=dedupe_runs)

    sync_parser = subparsers.add_parser(
        "sync-dagshub",
        help="Run the complete local MLflow export -> DagsHub import/register workflow",
    )
    sync_parser.add_argument("--dagshub-uri", default=None)
    sync_parser.add_argument("--dagshub-username", default=None)
    sync_parser.add_argument("--dagshub-token", default=None)
    sync_parser.add_argument("--output-dir", default=DEFAULT_EXPORT_DIR)
    sync_parser.add_argument("--local-port", type=int, default=5000)
    sync_parser.add_argument("--server-timeout", type=int, default=60)
    sync_parser.add_argument("--preflight-experiment", default="Default")
    sync_parser.add_argument("--experiments", default=None, help="Comma-separated experiment names to sync, e.g. pipeline_construct,dev")
    sync_parser.add_argument("--model-artifact-path", default=DEFAULT_MODEL_ARTIFACT_PATH)
    sync_parser.add_argument("--preflight-only", action="store_true")
    sync_parser.add_argument("--export-only", action="store_true")
    sync_parser.add_argument("--import-only", action="store_true")
    sync_parser.add_argument("--skip-register-models", action="store_true")
    sync_parser.add_argument("--all-model-versions", action="store_true")
    sync_parser.add_argument("--cleanup-duplicates", action="store_true")
    sync_parser.add_argument("--cleanup-experiment", default="pipeline_construct")
    sync_parser.add_argument("--expected-tagged-count", type=int, default=None)
    sync_parser.add_argument("--expected-untagged-count", type=int, default=None)
    sync_parser.add_argument("--clean-export", action="store_true")
    sync_parser.add_argument("--keep-existing-local-server", action="store_true")
    sync_parser.set_defaults(func=sync_dagshub)

    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


