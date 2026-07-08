from __future__ import annotations

from contextlib import contextmanager
import logging
import os
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import urlparse

import mlflow


DEFAULT_TRACKING_DB = "mlflow.db"
logger = logging.getLogger(__name__)


def sqlite_tracking_uri(db_path: str | Path) -> str:
    """Build a Windows-safe SQLite tracking URI for an absolute database path."""
    return f"sqlite:///{Path(db_path).resolve().as_posix()}"


def _resolve_tracking_uri(
    project_root: Path,
    tracking_db_name: str,
    tracking_uri: Optional[str],
) -> str:
    """Resolve tracking URI from explicit value, env var, or local SQLite fallback."""
    raw_uri = (tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or "").strip()
    if not raw_uri:
        return sqlite_tracking_uri(project_root / tracking_db_name)

    # Keep explicit URI values (e.g., https://... for DagsHub, sqlite:///..., file:///...).
    if "://" in raw_uri:
        return raw_uri

    # If a plain path is provided, treat it as a SQLite DB file path.
    db_path = Path(raw_uri).expanduser()
    if not db_path.is_absolute():
        db_path = project_root / db_path
    return sqlite_tracking_uri(db_path)


def configure_project_mlflow(
    project_root: str | Path,
    experiment_name: Optional[str] = None,
    tracking_db_name: str = DEFAULT_TRACKING_DB,
    tracking_uri: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """Configure MLflow for local SQLite or remote tracking servers (e.g., DagsHub)."""
    project_root = Path(project_root).resolve()
    resolved_tracking_uri = _resolve_tracking_uri(project_root, tracking_db_name, tracking_uri)

    parsed_uri = urlparse(resolved_tracking_uri)
    is_remote_http_tracking = parsed_uri.scheme in {"http", "https"}
    if is_remote_http_tracking:
        tracking_username = (os.environ.get("MLFLOW_TRACKING_USERNAME") or "").strip()
        if not tracking_username:
            logger.error(
                "MLFLOW_TRACKING_USERNAME is required for remote MLflow tracking URI '%s'. Aborting run setup.",
                resolved_tracking_uri,
            )
            raise RuntimeError(
                "Missing required environment variable: MLFLOW_TRACKING_USERNAME for remote MLflow tracking."
            )

    mlflow.set_tracking_uri(resolved_tracking_uri)
    os.environ["MLFLOW_TRACKING_URI"] = resolved_tracking_uri

    resolved_experiment = experiment_name or os.environ.get("MLFLOW_EXPERIMENT_NAME")
    if resolved_experiment:
        mlflow.set_experiment(resolved_experiment)
        os.environ["MLFLOW_EXPERIMENT_NAME"] = resolved_experiment

    return resolved_tracking_uri, resolved_experiment


@contextmanager
def start_run_with_fallback(logger: logging.Logger | None = None) -> Iterator[mlflow.ActiveRun]:
    """Start an MLflow run and recover if inherited run-id context is invalid."""
    inherited_run_id = os.environ.get("MLFLOW_RUN_ID")
    if inherited_run_id is not None:
        normalized_run_id = inherited_run_id.strip()
        if normalized_run_id:
            os.environ["MLFLOW_RUN_ID"] = normalized_run_id
        else:
            os.environ.pop("MLFLOW_RUN_ID", None)

    try:
        with mlflow.start_run() as active_run:
            yield active_run
        return
    except Exception as exc:
        exc_text = str(exc).lower()
        if "not found" in exc_text or "parameter 'run_id'" in exc_text or "run with id=" in exc_text:
            inherited_run_id = os.environ.get("MLFLOW_RUN_ID")
            if logger is not None:
                logger.warning(
                    "Inherited MLFLOW_RUN_ID=%s is invalid for current tracking context; starting a new run.",
                    inherited_run_id or "<unset>",
                )
            os.environ.pop("MLFLOW_RUN_ID", None)
            os.environ.pop("MLFLOW_RUN_CONTEXT", None)
            os.environ.pop("MLFLOW_PARENT_RUN_ID", None)
            with mlflow.start_run() as active_run:
                yield active_run
            return
        raise

def register_model(run_id):
    result = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name="PedestrianDetector"
    )
    print(result)

def load_model(run_id):
    return mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
