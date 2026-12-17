from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.evaluation.evaluate import CLASSES
from src.evaluation.matching import validate_bbox

from .config import ConfigError, validate_config
from .weights import WeightStatus, inspect_weight


class ModelUnavailableError(FileNotFoundError):
    status = "model_unavailable"


def _open_model(path: Path):
    from ultralytics import YOLO

    return YOLO(str(path))


def _check_model(model) -> None:
    if model is None:
        raise ModelUnavailableError("model_unavailable")
    if not callable(getattr(model, "predict", None)) or getattr(model, "task", "detect") != "detect":
        raise ValueError("Expected a detection model with predict()")
    names = getattr(model, "names", None)
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    if names != dict(enumerate(CLASSES)):
        raise ValueError(f"Expected PCB classes in order: {CLASSES}")


def load_model(
    model_path: str | Path, expected_sha256: str | None = None
) -> tuple[Any, WeightStatus]:
    weight = inspect_weight(Path(model_path).resolve(), expected_sha256)
    if weight.status == "model_unavailable":
        raise ModelUnavailableError(f"model_unavailable: {weight.path}")
    if weight.status not in {"valid", "hash_computed_unverified"}:
        raise ValueError(f"Invalid weight: {weight.status}")
    if weight.path.suffix != ".pt":
        raise ValueError("Expected a local .pt checkpoint")
    try:
        model = _open_model(weight.path)
    except Exception as exc:
        raise RuntimeError(f"Cannot load checkpoint {weight.path}: {exc}") from exc
    _check_model(model)
    return model, weight


def inference_options(config: dict) -> dict:
    if not isinstance(config, dict):
        raise ConfigError("Expected a config object")
    settings = validate_config(config)["inference"]
    if settings["confidence"] is None:
        raise ConfigError("Set inference.confidence explicitly before prediction")
    if settings["device"] != "cpu":
        raise ConfigError("Local inference requires device=cpu")
    return {
        "device": settings["device"],
        "imgsz": config["training"]["imgsz"],
        "conf": settings["confidence"],
        "iou": settings["iou"],
        "max_det": settings["max_det"],
    }


def _array(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError("Expected finite numeric detection values")
    return array


def _convert(result, height: int, width: int) -> list[dict]:
    if getattr(result, "orig_shape", None) != (height, width):
        raise ValueError("Unexpected orig_shape")
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        raise ValueError("Missing detection boxes")
    coords, classes, scores = _array(boxes.xyxy), _array(boxes.cls), _array(boxes.conf)
    if (classes.ndim != 1 or scores.shape != classes.shape
            or coords.shape != (classes.size, 4)):
        raise ValueError("Inconsistent detection tensor shapes")
    output = []
    for row, label, score in zip(coords, classes, scores, strict=True):
        if not 0 <= label < len(CLASSES) or int(label) != label:
            raise ValueError(f"Invalid class_id: {label}")
        if not 0 <= score <= 1:
            raise ValueError(f"Invalid confidence: {score}")
        bbox = [float(value) for value in row]
        validate_bbox(bbox, width, height)
        output.append({"bbox": bbox, "class_id": int(label), "confidence": float(score)})
    return output


def detect(inspected: np.ndarray, model, config: dict) -> list[dict]:
    if not isinstance(inspected, np.ndarray) or inspected.dtype != np.uint8 or not inspected.size:
        raise ValueError("Expected a nonempty uint8 NumPy image")
    if inspected.ndim == 2:
        image = cv2.cvtColor(inspected, cv2.COLOR_GRAY2BGR)
    elif inspected.ndim == 3 and inspected.shape[2] == 3:
        image = inspected.copy()
    else:
        raise ValueError("Expected HxW grayscale or HxWx3 BGR")
    options = inference_options(config)
    _check_model(model)
    results = model.predict(source=image, verbose=False, save=False, **options)
    if not isinstance(results, (list, tuple)) or len(results) != 1:
        raise ValueError("Expected one result per image")
    return _convert(results[0], *image.shape[:2])
