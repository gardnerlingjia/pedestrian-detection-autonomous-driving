import argparse
from pathlib import Path


NULL_TOKENS = {"", "null", "none"}

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CLEAN_DATA_DIR = PROJECT_ROOT / "clean_data"
CHECK_ANNOTATION_IMAGE_MAPPING_SCRIPT = CLEAN_DATA_DIR / "check_annotation_image_mapping.py"

def build_mlflow_params(params: dict) -> dict:
    cleaned = {}

    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, str) and value.strip() == "":
            continue
        cleaned[key] = str(value)

    return cleaned

def clean_optional_filename(value):
    value = parse_optional_str(value)
    if value is None:
        return None

    cleaned = str(value).strip().strip('"').strip("'").strip()

    if cleaned == "":
        return None

    return cleaned

def abs_path(relative_path):
    """Return an absolute path for a path relative to PROJECT_ROOT.

    If `relative_path` is already absolute, it is returned resolved.
    """
    path = Path(relative_path).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value!r}")


def parse_optional_str(value):
    if value is None:
        return None
    text = str(value)
    if text.strip().lower() in NULL_TOKENS:
        return None
    return text


def parse_optional_int(value):
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in NULL_TOKENS:
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected an integer value, got: {value!r}") from exc


def parse_optional_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in NULL_TOKENS:
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a float value, got: {value!r}") from exc


def parse_optional_bool(value):
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in NULL_TOKENS:
        return None
    return parse_bool(text)

import logging
from pathlib import Path


def setup_logger(run_name: str, log_dir: str = "logs"):
    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in run_name).strip("_") or "run"
    log_path = Path(log_dir) / f"{safe_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    file_handler.setLevel(logging.INFO)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    stream_handler.setLevel(logging.INFO)

    root.addHandler(file_handler)
    root.addHandler(stream_handler)

    mlflow_logger = logging.getLogger("mlflow")
    mlflow_logger.setLevel(logging.INFO)
    mlflow_logger.handlers.clear()
    mlflow_logger.propagate = True

    return log_path
