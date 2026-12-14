from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from .weights import calculate_sha256 as sha256_file

CHECKPOINT_NAMES = ("best.pt", "last.pt")


def create_run_id() -> str:
    return uuid.uuid4().hex


def persist_checkpoint(source: str | Path, destination: str | Path) -> dict[str, Any]:
    source_path = Path(source)
    destination_path = Path(destination)
    if not source_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source_path}")
    if source_path.stat().st_size == 0:
        raise ValueError(f"Checkpoint is empty: {source_path}")
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_path.with_name(destination_path.name + ".tmp")
    try:
        shutil.copy2(source_path, temporary)
        if sha256_file(temporary) != sha256_file(source_path):
            raise OSError("Checkpoint copy hash mismatch")
        temporary.replace(destination_path)
        return {
            "status": "copied",
            "sha256": sha256_file(destination_path),
            "path": str(destination_path),
        }
    except OSError as exc:
        if temporary.exists():
            temporary.unlink()
        return {"status": "failed", "error": str(exc), "path": str(destination_path)}


def validate_checkpoint(
    checkpoint_path: str | Path,
    *,
    work_type: str,
    manifest_hash: str,
    config_hash: str,
    metadata_path: str | Path,
    ground_truth_hash: str | None = None,
    run_id: str | None = None,
    model_name: str | None = None,
    expected_checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_path)
    metadata_file = Path(metadata_path)
    if not checkpoint.is_file():
        return {"valid": False, "reason": "missing_checkpoint"}
    if checkpoint.stat().st_size == 0:
        return {"valid": False, "reason": "empty_checkpoint"}
    if not metadata_file.is_file():
        return {"valid": False, "reason": "missing_resume_metadata"}
    try:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return {"valid": False, "reason": f"invalid_resume_metadata: {exc}"}
    if not isinstance(metadata, dict):
        return {"valid": False, "reason": "invalid_resume_metadata"}
    if metadata.get("status") == "completed":
        return {"valid": False, "reason": "run_already_completed"}
    if (
        metadata.get("status") not in ("running", "failed", "interrupted")
        or checkpoint.name != "last.pt"
    ):
        return {"valid": False, "reason": "invalid_resume_source"}
    if metadata.get("work_type") != work_type:
        return {"valid": False, "reason": "work_type_mismatch"}
    if metadata.get("manifest_sha256") != manifest_hash:
        return {"valid": False, "reason": "manifest_mismatch"}
    if metadata.get("config_sha256") != config_hash:
        return {"valid": False, "reason": "config_mismatch"}
    if (
        ground_truth_hash is not None
        and metadata.get("ground_truth_sha256") != ground_truth_hash
    ):
        return {"valid": False, "reason": "ground_truth_mismatch"}
    if run_id is not None and metadata.get("run_id") != run_id:
        return {"valid": False, "reason": "run_id_mismatch"}
    if model_name is not None and metadata.get("model_name") != model_name:
        return {"valid": False, "reason": "model_mismatch"}
    actual_hash = sha256_file(checkpoint)
    if (
        expected_checkpoint_sha256 is not None
        and metadata.get("last_checkpoint_sha256") != expected_checkpoint_sha256
    ):
        return {"valid": False, "reason": "checkpoint_hash_mismatch"}
    if expected_checkpoint_sha256 is None:
        expected_checkpoint_sha256 = metadata.get("last_checkpoint_sha256")
    if not expected_checkpoint_sha256:
        return {"valid": False, "reason": "missing_checkpoint_hash"}
    if (
        not isinstance(expected_checkpoint_sha256, str)
        or len(expected_checkpoint_sha256) != 64
    ):
        return {"valid": False, "reason": "invalid_checkpoint_hash"}
    if actual_hash.lower() != expected_checkpoint_sha256.lower():
        return {"valid": False, "reason": "checkpoint_hash_mismatch"}
    return {"valid": True, "reason": None}
