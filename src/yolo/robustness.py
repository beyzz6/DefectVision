from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path, PureWindowsPath

from src.evaluation import evaluate
from src.robustness.transforms import is_bbox_inside_roi

from .config import DEFAULT_CONFIG_PATH, load_config
from .evaluation import validate_decision
from .inference import load_model
from .metadata import canonical_sha256, utc_now, write_model_meta
from .run import _prediction
from .thresholds import (
    OUTPUT, candidates, check_checkpoint, effective_config, experiment,
    output_folder, read_object, select_best,
)
from .validate_dataset import valid_sha256
from .weights import calculate_sha256

CONDITIONS = ("clean_subset", "shift3", "brightness80")
PROTOCOL = DEFAULT_CONFIG_PATH.with_name("robustness.json")


def _inside(root, path):
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError(f"Unsafe path under {root}: {path}")
    return path


def _path(root, value):
    if not value or "\\" in value or ".." in value.split("/") or value.startswith("//"):
        raise ValueError(f"Invalid manifest path: {value!r}")
    path = Path(value)
    if PureWindowsPath(value).anchor and not path.is_absolute():
        raise ValueError(f"Foreign or drive-relative path: {value}")
    if ":" in value[len(path.anchor):] or PureWindowsPath(value).is_reserved():
        raise ValueError(f"Invalid path: {value}")
    return _inside(root, root / path)


def _ids(values):
    if not isinstance(values, list) or any(
        not isinstance(i, str) or not i.strip() or i != i.strip() for i in values
    ) or len(set(values)) != len(values):
        raise ValueError("Invalid or duplicate sample IDs")
    return set(values)


def _condition(folder, root, protocol, spec):
    name = spec["condition"]
    manifest, gt, metadata = [
        _inside(root, folder / file)
        for file in ("manifest.csv", "ground_truth.jsonl", "condition.json")
    ]
    data = read_object(metadata)
    ids = _ids(data.get("selected_ids"))
    eligible = _ids(data.get("eligible_ids", data["selected_ids"]))
    excluded = _ids(data.get("excluded_ids", []))
    if not 1 <= len(ids) <= protocol["sample_limit"] or ids - eligible or eligible & excluded:
        raise ValueError(f"{name}: invalid selection")
    expected = {
        "condition": name, **protocol["conditions"][name],
        **{k: protocol[k] for k in ("seed", "sample_limit", "roi")},
        "parent_sample_id": {i: i for i in ids},
        "input_policy": {
            "reference": "unchanged", "test": name, "classical_roi_mask": True,
            "yolo_full_image": True, "clip_predictions_to_roi": True, "padding": "constant_zero",
        },
    }
    for key, value in expected.items():
        if canonical_sha256({key: data.get(key)}) != canonical_sha256({key: value}):
            raise ValueError(f"{name}: invalid {key}")
    if data.get("is_mock", spec["is_mock"]) is not spec["is_mock"]:
        raise ValueError("Condition mode mismatch")
    rows = evaluate.read_manifest(manifest)
    truth = evaluate.read_jsonl(gt)
    if rows.keys() != ids or truth.keys() != ids:
        raise ValueError(f"{name}: selected IDs, manifest and GT differ")
    evaluate.require_valid_rows(truth, rows, spec)
    paths = {}
    for sid, row in rows.items():
        if row["split"] != "test" or any(
            item.get("dataset") == "pilot" or item.get("package_type") == "pilot"
            or str(item.get("is_pilot")).lower() in ("true", "1")
            for item in (data, truth[sid], row)
        ):
            raise ValueError(f"Expected non-pilot test data: {sid}")
        if "is_mock" in row and row["is_mock"].lower() != str(spec["is_mock"]).lower():
            raise ValueError(f"Manifest mode mismatch: {sid}")
        if any(not is_bbox_inside_roi(b["bbox"], data["roi"]) for b in truth[sid]["boxes"]):
            raise ValueError(f"GT outside ROI: {sid}")
        path = _path(root, row.get("test_path"))
        if path.relative_to(folder / "images").as_posix() != f"{sid}.png":
            raise ValueError(f"Wrong test_path for {sid}: {path}")
        for key in ("reference_path", "annotation_path"):
            if _path(root, row.get(key)) == path:
                raise ValueError(f"{key} equals test_path for {sid}")
        paths[sid] = path
    if len(set(paths.values())) != len(ids):
        raise ValueError("Duplicate image path")
    hashes = dict(manifest_sha256=calculate_sha256(manifest), ground_truth_sha256=calculate_sha256(gt),
                  condition_sha256=calculate_sha256(metadata))
    return rows, paths, dict(expected, selected_ids=data["selected_ids"], **hashes)


def _official_scope(path, expected, archived, conditions):
    path = Path(path)
    digest = calculate_sha256(path)
    if digest != expected.lower():
        raise ValueError("Official manifest SHA256 mismatch")
    official = evaluate.read_manifest(path)
    if calculate_sha256(path) != digest:
        raise ValueError("Official manifest changed during validation")
    for sid in official.keys() & archived.keys():
        if official[sid]["split"] != archived[sid]["split"]:
            raise ValueError(f"Official manifest conflicts with archived splits: {sid}")
    test = {sid: row for sid, row in official.items() if row["split"] == "test"}
    if not test:
        raise ValueError("Empty official test split")
    archived_test = {sid for sid, row in archived.items() if row["split"] == "test"}
    for name, rows in conditions.items():
        ids = rows.keys()
        if (ids & archived.keys()) - archived_test or (archived_test and ids - archived_test):
            raise ValueError("Sample IDs conflict with archived splits")
        for sid, row in rows.items():
            if sid not in test:
                raise ValueError(f"{name}: not in official test split: {sid}")
            for field in ("width", "height", "group_id"):
                if field in test[sid] and field in row and test[sid][field] != row[field]:
                    raise ValueError(f"{name}: official {field} mismatch for {sid}")
    return dict(official_manifest_sha256=digest, official_test_count=len(test))


def _locked(cfg, config, source_hash, model_path, training_meta, decision,
            expected_sha256, expected_method_sha256, conditions, official_manifest,
            expected_official_manifest_sha256):
    if not all((model_path, training_meta, decision, expected_sha256, expected_method_sha256)):
        raise ValueError("Real mode requires checkpoint, training metadata, decision and both hashes")
    info, digest = check_checkpoint(model_path, training_meta, source_hash, expected_sha256, config=cfg)
    if info.get("checkpoints_verified") is not True or info.get("ultralytics_version") != "8.3.202":
        raise ValueError("Unverified checkpoint or wrong training version")
    if version("ultralytics") != info["ultralytics_version"]:
        raise ValueError("Incompatible Ultralytics version")
    locked = validate_decision(decision, cfg, info, digest, source_hash, config_path=config)
    if (locked.get("seed") != cfg["training"]["seed"]
            or locked["method_config_sha256"] != expected_method_sha256):
        raise ValueError("Unexpected validation seed or method hash")
    base = Path(decision).resolve().parent
    original = evaluate.read_manifest(base / "manifest.csv")
    official = _official_scope(official_manifest, expected_official_manifest_sha256, original, conditions)
    best = select_best(locked["candidates"])
    raw = (base / "real" / best["experiment_id"] / "method_config.json").read_bytes()
    settings = effective_config(cfg, locked["selected_confidence"])
    if (hashlib.sha256(raw).hexdigest() != expected_method_sha256
            or canonical_sha256(json.loads(raw)) != canonical_sha256(settings)):
        raise ValueError("Changed method config")
    return settings, raw, digest, official


def _predict(out, rows, paths, details, spec, model, cfg, raw, identity):
    out.mkdir()
    (out / "method_config.json").write_bytes(raw)
    spec = dict(
        spec, **identity, manifest_sha256=details["manifest_sha256"],
        expected_manifest_sha256=details["manifest_sha256"],
        expected_ground_truth_sha256=details["ground_truth_sha256"],
        expected_model_sha256=identity["model_sha256"], expected_images=len(rows),
        confidence=cfg["inference"]["confidence"], timing_scope="detect only" if model is not None else None,
    )
    write_model_meta(out / "experiment.json", spec)
    meta = {
        **spec, **details, "schema_version": evaluate.SCHEMA_VERSION,
        "model_name": cfg["model"]["name"], "config": cfg, "config_sha256": spec["method_config_sha256"],
        "nms_iou": cfg["inference"]["iou"], "max_det": cfg["inference"]["max_det"],
        "imgsz": cfg["training"]["imgsz"], "device": cfg["inference"]["device"],
        "complete": False, "started_at": utc_now(), "n_expected": len(rows), "n_processed": 0, "n_errors": 0,
    }
    write_model_meta(out / "run_meta.json", meta)
    with (
        (out / "predictions.jsonl").open("x", encoding="utf-8") as predictions,
        (out / "errors.jsonl").open("x", encoding="utf-8") as errors,
    ):
        for sid, row in rows.items():
            try:
                record = _prediction(row, paths[sid], model, cfg, spec)
                evaluate.validate_record(record, rows, spec, prediction=True)
                line = json.dumps(record, allow_nan=False)
            except Exception as exc:
                error = dict(sample_id=sid, error=f"{type(exc).__name__}: {exc}", status="error",
                             boxes=[], elapsed_ms=None, is_mock=spec["is_mock"])
                errors.write(json.dumps(error) + "\n")
                meta["n_errors"] += 1
            else:
                predictions.write(line + "\n")
                meta["n_processed"] += 1
    meta.update(complete=meta["n_processed"] == len(rows), completed_at=utc_now())
    write_model_meta(out / "run_meta.json", meta)


def run_robustness(
    *, input_root, data_root, experiment_id, real, condition="all", output_root=OUTPUT,
    config=DEFAULT_CONFIG_PATH, model_path=None, training_meta=None, decision=None,
    expected_sha256=None, expected_method_sha256=None,
    official_manifest=None, expected_official_manifest_sha256=None,
) -> Path:
    if type(real) is not bool or condition not in (*CONDITIONS, "all"):
        raise ValueError("Invalid mode or condition")
    if real:
        if not official_manifest:
            raise ValueError("Real mode requires --official-manifest")
        if not valid_sha256(expected_official_manifest_sha256):
            raise ValueError("Real mode requires valid --expected-official-manifest-sha256")
    elif official_manifest is not None or expected_official_manifest_sha256 is not None:
        raise ValueError("Mock mode cannot accept official manifest inputs")
    root = Path(data_root).resolve(strict=True)
    source = _inside(root, Path(input_root).absolute())
    cfg = load_config(config)
    protocol = read_object(PROTOCOL)
    if (protocol["seed"] != cfg["training"]["seed"] or protocol["seed"] != 42
            or protocol["sample_limit"] != 50 or protocol["roi"] != [8, 8, 632, 632]):
        raise ValueError("Incompatible robustness protocol")
    base = experiment(experiment_id, "test", not real, cfg)
    inputs = {}
    conditions = {}
    ids = None
    for name in CONDITIONS:
        folder = source / name
        if condition != "all" and name != condition and not folder.exists():
            continue
        spec = dict(base, condition=name, experiment_id=f"{experiment_id}-{name}")
        rows, paths, details = _condition(folder, root, protocol, spec)
        if ids is not None and ids != rows.keys():
            raise ValueError("Different sample IDs across conditions")
        ids = rows.keys()
        conditions[name] = rows
        if condition in ("all", name):
            inputs[name] = rows, paths, details, spec
    source_hash = calculate_sha256(config)
    if real:
        cfg, raw, digest, official = _locked(
            cfg, config, source_hash, model_path, training_meta, decision,
            expected_sha256, expected_method_sha256, conditions, official_manifest,
            expected_official_manifest_sha256,
        )
    else:
        official = {}
        real_inputs = (model_path, training_meta, decision, expected_sha256, expected_method_sha256)
        if any(x is not None for x in real_inputs):
            raise ValueError("Mock mode cannot accept real model or decision inputs")
        cfg = effective_config(cfg, candidates(cfg)[0])
        raw = json.dumps(cfg, indent=2, allow_nan=False).encode()
        digest = None
    identity = dict(
        source_config_sha256=source_hash, model_sha256=digest, data_root=str(root),
        method_config_sha256=hashlib.sha256(raw).hexdigest(),
        decision_sha256=calculate_sha256(decision) if real else None,
        **official,
    )
    out = output_folder(output_root, "robustness", base)
    model = load_model(model_path, digest)[0] if real else None
    for name, inputs_for_condition in inputs.items():
        _predict(out / name, *inputs_for_condition, model, cfg, raw, identity)
    return out


def main():
    parser = argparse.ArgumentParser(description="Predict on prepared robustness images", allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--real", action="store_true")
    mode.add_argument("--mock", dest="real", action="store_false")
    parser.add_argument("--input-root", type=Path, required=True, help="Parent of condition directories")
    parser.add_argument("--data-root", type=Path, required=True, help="Common root for manifest paths")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--training-meta", type=Path)
    parser.add_argument("--decision", type=Path, help="Archived validation threshold_decision.json")
    parser.add_argument("--official-manifest", type=Path, help="Full or test-only manifest (required for real)")
    parser.add_argument("--expected-official-manifest-sha256",
                        help="Independent delivery SHA256 of the official manifest (required for real)")
    parser.add_argument("--expected-sha256", help="Trusted checkpoint SHA256 (real only)")
    parser.add_argument("--expected-method-sha256", help="Trusted method_config.json SHA256 (real only)")
    args = parser.parse_args()
    try:
        out = run_robustness(**vars(args))
        print(out)
        return int(any(not read_object(p)["complete"] for p in out.glob("*/run_meta.json")))
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
