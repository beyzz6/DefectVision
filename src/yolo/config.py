from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "yolo.json"


class ConfigError(ValueError):
    pass


def _require_dict(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"Missing or invalid '{key}' object")
    return value


def _require_int(section: dict[str, Any], key: str, minimum: int = 1) -> int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"'{key}' must be an integer >= {minimum}")
    return value


def _require_float(
    section: dict[str, Any], key: str, minimum: float = 0.0, maximum: float = 1.0
) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{key}' must be a number")
    value = float(value)
    if not minimum <= value <= maximum:
        raise ConfigError(f"'{key}' must be between {minimum} and {maximum}")
    return value


def validate_config(data: dict[str, Any]) -> dict[str, Any]:
    model = _require_dict(data, "model")
    training = _require_dict(data, "training")
    smoke = _require_dict(data, "smoke")
    validation = _require_dict(data, "validation")
    inference = _require_dict(data, "inference")
    benchmark = _require_dict(data, "benchmark")

    for key in ("name", "pretrained_weights", "weights_url"):
        if not isinstance(model.get(key), str) or not model[key].strip():
            raise ConfigError(f"model.{key} must be a non-empty string")

    for key in ("imgsz", "batch", "fallback_batch", "epochs", "seed"):
        _require_int(training, key, 0 if key == "seed" else 1)
    augmentation = _require_dict(training, "augmentation")
    for key in (
        "perspective",
        "scale",
        "rotation",
        "mosaic",
        "mixup",
        "copy_paste",
        "translate",
    ):
        _require_float(augmentation, key, maximum=180 if key == "rotation" else 1)
    if model["name"] != "yolo11n" or model["pretrained_weights"] != "yolo11n.pt":
        raise ConfigError("Expected YOLO11n COCO configuration")
    _require_int(smoke, "epochs")
    _require_int(smoke, "train_samples")

    candidates = validation.get("confidence_candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ConfigError("validation.confidence_candidates must be a non-empty list")
    for candidate in candidates:
        if isinstance(candidate, bool) or not isinstance(candidate, (int, float)):
            raise ConfigError("confidence candidates must be numbers")
        if not 0.0 <= float(candidate) <= 1.0:
            raise ConfigError("confidence candidates must be between 0 and 1")
    if validation.get("checkpoint_metric") != "mAP50-95":
        raise ConfigError("validation.checkpoint_metric must be 'mAP50-95'")

    if inference.get("device") not in ("cpu", "cuda"):
        raise ConfigError("inference.device must be 'cpu' or 'cuda'")
    if "confidence" not in inference:
        raise ConfigError(
            "inference.confidence is missing; use null for the initial unresolved value"
        )
    confidence = inference["confidence"]
    if confidence is not None:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ConfigError("inference.confidence must be null or a number")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ConfigError("inference.confidence must be between 0 and 1")
    _require_float(inference, "iou")
    _require_int(inference, "max_det")

    for key in ("batch", "warmup", "repeats", "sample_count"):
        _require_int(benchmark, key)
    return data


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Broken JSON in config file {config_path}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Cannot read config file {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("Config root must be a JSON object")
    return validate_config(data)
