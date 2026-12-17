from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .environment import collect_environment


VALID_STATUSES = {"planned", "running", "completed", "failed", "interrupted"}


def canonical_sha256(data: dict) -> str:
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_model_meta(**values: Any) -> dict[str, Any]:
    status = values.get("status", "planned")
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid run status: {status}")
    environment = collect_environment()
    meta: dict[str, Any] = {
        "run_id": values.get("run_id"),
        "work_type": values.get("work_type"),
        "package_type": values.get("package_type"),
        "status": status,
        "started_at": values.get("started_at"),
        "completed_at": values.get("completed_at"),
        "training_duration_seconds": values.get("training_duration_seconds"),
        "epoch_times_seconds": values.get("epoch_times_seconds"),
        "python_version": environment["python_version"],
        "torch_version": environment["torch_version"],
        "torchvision_version": environment["torchvision_version"],
        "cuda_version": environment["cuda_version"],
        "ultralytics_version": environment["ultralytics_version"],
        "gpu_name": environment["gpu_name"],
        "gpu_memory_bytes": values.get("gpu_memory_bytes"),
        "model_name": values.get("model_name"),
        "starting_weight_path": values.get("starting_weight_path"),
        "starting_weight_url": values.get("starting_weight_url"),
        "starting_weight_sha256": values.get("starting_weight_sha256"),
        "weight_sha256_status": values.get("weight_sha256_status"),
        "best_checkpoint": values.get("best_checkpoint"),
        "last_checkpoint": values.get("last_checkpoint"),
        "best_checkpoint_sha256": values.get("best_checkpoint_sha256"),
        "last_checkpoint_sha256": values.get("last_checkpoint_sha256"),
        "manifest_sha256": values.get("manifest_sha256"),
        "ground_truth_sha256": values.get("ground_truth_sha256"),
        "config_sha256": values.get("config_sha256"),
        "source_commit": values.get("source_commit"),
        "seed": values.get("seed"),
        "image_size": values.get("image_size"),
        "requested_batch": values.get("requested_batch"),
        "actual_batch": values.get("actual_batch"),
        "target_epochs": values.get("target_epochs"),
        "completed_epochs": values.get("completed_epochs"),
        "augmentation": values.get("augmentation"),
        "best_validation_epoch": values.get("best_validation_epoch"),
        "best_validation_map50_95": values.get("best_validation_map50_95"),
        "model_selection_metric": values.get("model_selection_metric"),
        "resume": values.get("resume", False),
        "oom": values.get("oom", False),
        "error": values.get("error"),
        "output_paths": values.get("output_paths"),
    }
    for key, value in list(meta.items()):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Metadata value must be finite: {key}")
    return meta


def write_model_meta(path: str | Path, meta: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
