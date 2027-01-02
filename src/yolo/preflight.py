from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import load_config
from .environment import collect_environment
from .validate_dataset import validate_dataset
from .weights import inspect_weight


@dataclass(frozen=True)
class PreflightReport:
    work_type: str
    passed: bool
    issues: list[str]
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_preflight(
    work_type: str,
    data_root: str | Path,
    output_root: str | Path,
    run_id: str,
    *,
    config_path: str | Path | None = None,
    weight_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    ground_truth_path: str | Path | None = None,
    device: str = "cpu",
    teacher_approved: bool = False,
    pilot_approved: bool = False,
    pilot_visual_review_passed: bool = False,
    resume: bool = False,
    used_run_ids: set[str] | None = None,
    expected_weight_sha256: str | None = None,
) -> PreflightReport:
    issues: list[str] = []
    details: dict[str, Any] = {}
    if work_type not in ("pilot", "full"):
        issues.append("Unsupported work type")
        work_type = "unknown"

    try:
        config = load_config(config_path) if config_path is not None else load_config()
    except (OSError, ValueError, TypeError) as exc:
        config = None
        issues.append(f"Config invalid: {exc}")

    data_path = Path(data_root)
    if not data_path.is_dir():
        issues.append(f"Data package is missing: {data_path}")
        dataset = None
    else:
        dataset = validate_dataset(
            data_path,
            pilot=(work_type == "pilot"),
            manifest_path=manifest_path,
            ground_truth_path=ground_truth_path,
        )
        if not dataset.accepted:
            issues.append("Dataset rejected")
            issues.extend(issue.message for issue in dataset.issues)

    if work_type == "full":
        if dataset is None or not dataset.training_ready:
            issues.append("Full training requires a training-ready full dataset")
        if dataset is not None:
            if dataset.package_type != "full":
                issues.append("Full training requires a full data package")
            if dataset.audit_status != "frozen":
                issues.append("Full training requires frozen audit status")
            if dataset.training_allowed_by_data_audit is not True:
                issues.append("Data audit has not allowed training")
            if dataset.visual_review_status != "passed":
                issues.append("Visual review must be passed for full training")
        if teacher_approved is not True:
            issues.append("Instructor approval is required for full training")
    elif work_type == "pilot":
        if pilot_approved is not True:
            issues.append("Explicit pilot usage approval is required")
        if teacher_approved is not True:
            issues.append("Instructor approval is required for pilot training")
        if pilot_visual_review_passed is not True:
            issues.append("Pilot visual review must be passed")
        if dataset is not None and dataset.package_type != "pilot":
            issues.append("Pilot training requires a pilot data package")
    environment = collect_environment()
    details["environment"] = environment
    if environment["ultralytics_version"] != "8.3.202":
        issues.append("Expected ultralytics 8.3.202")
    if device not in ("cpu", "cuda", "cuda:0"):
        issues.append("Unsupported device")
    elif device.startswith("cuda") and not environment["cuda_available"]:
        issues.append("Requested CUDA device is unavailable")

    try:
        import torch
        import torchvision
        from ultralytics import YOLO

        details["loader_ready"] = callable(YOLO)
        details["torch_version"] = torch.__version__
        details["torchvision_version"] = torchvision.__version__
        if not details["loader_ready"]:
            issues.append("YOLO loader unavailable")

        details["ultralytics_available"] = True
        details["torch_available"] = True
    except (ImportError, RuntimeError, OSError) as exc:
        details["ultralytics_available"] = False
        details["torch_available"] = False
        issues.append(f"Required training package is unavailable: {exc}")

    if weight_path is None and config is not None:
        weight_path = config["model"]["pretrained_weights"]
    weight = Path(weight_path) if weight_path is not None else None
    if weight is None or weight.name != ("last.pt" if resume else "yolo11n.pt"):
        issues.append("Unexpected weight filename")
    if weight is not None:
        state = inspect_weight(weight, None if resume else expected_weight_sha256)
        details["weight_status"] = state.status
        details["weight_sha256"] = state.sha256
        if state.status not in ("valid", "hash_computed_unverified"):
            issues.append(f"Invalid weight: {state.status}")
        if not resume and weight.is_file():
            for record in (Path(output_root) / "pilot").glob("*/model_meta.json"):
                import json

                prior = json.loads(record.read_text(encoding="utf-8"))
                if state.sha256 in (
                    prior.get("best_checkpoint_sha256"),
                    prior.get("last_checkpoint_sha256"),
                ):
                    issues.append("Pilot checkpoint cannot initialize training")
    output_path = Path(output_root)
    if output_path.exists() and not output_path.is_dir():
        issues.append("Output path is not a directory")
    if not resume and (
        run_id in (used_run_ids or set()) or (output_path / work_type / run_id).exists()
    ):
        issues.append("Run ID already exists")
    details["dataset"] = dataset.to_dict() if dataset is not None else None
    details["config_valid"] = config is not None
    return PreflightReport(work_type, not issues, issues, details)
