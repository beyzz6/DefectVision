from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


def create_synthetic_pcb(size: int = 640, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(size, bool) or not isinstance(size, int) or size != 640:
        raise ValueError("Synthetic PCB size must be exactly 640")
    rng = np.random.default_rng(seed)
    gray = np.full((size, size), 180, dtype=np.uint8)

    for _ in range(18):
        x1 = int(rng.integers(20, size - 100))
        y1 = int(rng.integers(20, size - 100))
        x2 = min(size - 20, x1 + int(rng.integers(30, 120)))
        y2 = y1 + int(rng.integers(1, 5))
        cv2.rectangle(gray, (x1, y1), (x2, y2), 55, 2)

    cx = int(size * 0.52)
    cy = int(size * 0.48)
    cv2.circle(gray, (cx, cy), int(size * 0.035), 210, -1)
    cv2.line(gray, (cx - 35, cy), (cx + 35, cy), 30, 4)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    noise = rng.normal(0, 2.5, gray.shape)
    gray = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def mock_predict(image: np.ndarray) -> list[dict[str, Any]]:
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise ValueError("image dtype must be uint8")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a 3-channel BGR image")
    height, width = image.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("image cannot be empty")
    if height == 640 and width == 640:
        return [
            {
                "class_id": 0,
                "confidence": 0.8,
                "bbox": [100, 100, 120, 120],
                "is_mock": True,
            }
        ]
    return []


def run_mock_smoke(seed: int = 42) -> dict[str, Any]:
    bgr, gray = create_synthetic_pcb(seed=seed)
    predictions = mock_predict(bgr)
    return {
        "status": "mock_smoke_passed",
        "model_tested": False,
        "is_mock": True,
        "bgr_shape": list(bgr.shape),
        "gray_shape": list(gray.shape),
        "bgr_dtype": str(bgr.dtype),
        "prediction_count": len(predictions),
        "predictions": predictions,
    }


def run_real_weight_smoke(weight_path: str | Path, predict: Callable[[np.ndarray], Any] | None = None) -> dict[str, Any]:
    path = Path(weight_path)
    if not path.is_file():
        return {"status": "model_unavailable", "model_tested": False, "is_mock": False}
    if path.stat().st_size == 0:
        return {"status": "invalid_weight", "reason": "empty_weight", "model_tested": False, "is_mock": False}
    if path.suffix.lower() not in (".pt", ".pth"):
        return {"status": "invalid_weight", "reason": "invalid_extension", "model_tested": False, "is_mock": False}
    if predict is not None:
        del predict
    return {
        "status": "real_weight_smoke_deferred",
        "reason": "No verified local YOLO model loader was approved or configured",
        "model_tested": False,
        "is_mock": False,
        "weight": str(path),
    }


def main() -> int:
    print(json.dumps(run_mock_smoke(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
