from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src.data.export_yolo import sample_stem
from src.evaluation import evaluate

from .config import DEFAULT_CONFIG_PATH, load_config
from .inference import ModelUnavailableError, detect, inference_options, load_model
from .metadata import canonical_sha256, utc_now, write_model_meta
from .smoke import mock_predict
from .validate_dataset import SPLITS, read_export_audit, validate_data_yaml, validate_id_map
from .weights import calculate_sha256


def resolve_samples(manifest, data_root, split):
    root = Path(data_root).resolve()
    if split not in SPLITS:
        raise ValueError("Invalid split")
    for name in ("export_audit.json", "data.yaml", "id_map.csv"):
        path = root / name
        if path.resolve() != path:
            raise ValueError(f"Invalid package path: {name}")
    issues = []
    dataset = read_export_audit(root, issues).get("dataset")
    if issues:
        raise ValueError(issues[0].message)
    if dataset not in ("pilot", "yolo_train_val", "full"):
        raise ValueError(f"Invalid dataset in export_audit.json: {dataset!r}")
    if dataset != "full" and split == "test":
        raise ValueError(f"Test split is forbidden for {dataset}")
    validate_data_yaml(root, dataset, issues)
    mapping = validate_id_map(root, dataset, issues)
    if issues:
        raise ValueError(issues[0].message)
    rows = evaluate.read_manifest(Path(manifest))
    if dataset != "full" and any(row["split"] == "test" for row in rows.values()):
        raise ValueError(f"Manifest contains forbidden test records for {dataset}")
    scope = {sid: row for sid, row in rows.items() if row["split"] == split}
    if not scope:
        raise ValueError(f"Empty split: {split}")
    if {sid for sid, (_, part) in mapping.items() if part == split} != scope.keys():
        raise ValueError(f"Manifest and id_map IDs differ for {split}")
    folder = root / "images" / split
    paths = {}
    for sid in scope:
        stem, _ = mapping[sid]
        if stem != sample_stem(sid):
            raise ValueError(f"Unexpected stem for {sid}")
        path = folder / f"{stem}.jpg"
        if path.resolve() != path:
            raise ValueError(f"Unexpected image path for {sid}")
        paths[sid] = path
    return scope, paths


def read_image(path: Path, row: dict) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    if image.shape[:2] != (row["height"], row["width"]):
        raise ValueError(f"Unexpected image dimensions: {path}")
    return image


def _prediction(row, path, model, config, experiment):
    image = read_image(path, row)
    elapsed = None
    if experiment["is_mock"]:
        boxes = mock_predict(image)
        for box in boxes:
            box.pop("is_mock", None)
            box["bbox"] = list(map(float, box["bbox"]))
        boxes = [box for box in boxes if box["confidence"] >= config["inference"]["confidence"]]
    else:
        start = time.perf_counter_ns()
        boxes = detect(image, model, config)
        elapsed = (time.perf_counter_ns() - start) / 1_000_000
    return {
        "schema_version": evaluate.SCHEMA_VERSION,
        "sample_id": row["sample_id"], "split": row["split"],
        "width": row["width"], "height": row["height"],
        "method": experiment["method"], "condition": experiment["condition"],
        "boxes": boxes, "elapsed_ms": elapsed, "is_mock": experiment["is_mock"],
        "status": "ok",
    }


def run_batch(
    *, manifest, data_root, split, experiment_id, output_dir, is_mock,
    condition="clean", config=DEFAULT_CONFIG_PATH, model_path=None,
    expected_sha256=None, confidence=None, _model_loader=None, _decision=None, _method_bytes=None,
) -> Path:
    if condition != "clean":
        raise ValueError("Only condition='clean' is supported for unmodified YOLO export images")
    cfg = load_config(config)
    source_digest = canonical_sha256(cfg)
    if confidence is not None:
        cfg["inference"]["confidence"] = confidence
    inference_options(cfg)
    experiment = evaluate.validate_config({
        "experiment_id": experiment_id, "method": "yolo", "condition": condition,
        "prediction_kind": "yolo", "split": split, "is_mock": is_mock,
        "seed": cfg["training"]["seed"],
    })
    if is_mock and (model_path is not None or expected_sha256 is not None):
        raise ValueError("Mock mode does not accept weights")
    scope, paths = resolve_samples(manifest, data_root, split)
    if split == "test" and not is_mock:
        if (not _decision or _decision.get("is_mock") is not False or _decision.get("complete") is not True
                or _decision.get("selection_split") != "val" or not expected_sha256
                or _decision.get("model_sha256") != expected_sha256
                or _decision.get("selected_confidence") != cfg["inference"]["confidence"]
                or _decision.get("source_config_canonical_sha256") != source_digest
                or _method_bytes is None):
            raise ValueError("Real test requires a frozen decision via src.yolo.evaluation")
    base = Path(output_dir).resolve() / ("mock" if is_mock else "real")
    out = base / experiment_id
    if out.resolve() != out:
        raise ValueError("Unexpected output path")
    cfg["variant"] = experiment["method"]
    json.dumps(cfg, allow_nan=False)
    out.mkdir(parents=True, exist_ok=False)
    method_config = out / "method_config.json"
    if _method_bytes is None:
        write_model_meta(method_config, cfg)
    else:
        if canonical_sha256(json.loads(_method_bytes)) != canonical_sha256(cfg):
            raise ValueError("Locked method config content differs")
        method_config.write_bytes(_method_bytes)
    config_hash = calculate_sha256(method_config)
    if _decision is not None and config_hash != _decision.get("method_config_sha256"):
        raise ValueError("Test method config differs from the frozen decision")
    meta = {
        **experiment, "schema_version": evaluate.SCHEMA_VERSION,
        "started_at": utc_now(), "complete": False,
        "n_expected": len(scope), "n_processed": 0, "n_errors": 0,
        "config": cfg, "config_sha256": config_hash, "method_config_sha256": config_hash,
        "source_config_sha256": calculate_sha256(config),
        "source_config_canonical_sha256": source_digest,
        "manifest_sha256": calculate_sha256(manifest),
        "id_map_sha256": calculate_sha256(Path(data_root) / "id_map.csv"),
        "model_name": cfg["model"]["name"], "model_path": str(model_path) if model_path else None,
        "model_sha256": None, "expected_sha256": expected_sha256,
        "timing_scope": None if is_mock else "detect only",
    }
    meta_path = out / "run_meta.json"
    write_model_meta(meta_path, meta)
    model = None
    failure = None
    if not is_mock:
        try:
            if not model_path:
                raise ModelUnavailableError("model_unavailable: model_path required")
            loader = load_model if _model_loader is None else _model_loader
            model, weight = loader(model_path, expected_sha256)
            meta.update(model_sha256=weight.sha256, weight_sha256_status=weight.status)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            meta["model_status"] = getattr(exc, "status", "model_error")
            meta["error"] = failure
    with (
        (out / "predictions.jsonl").open("x", encoding="utf-8") as predictions,
        (out / "errors.jsonl").open("x", encoding="utf-8") as errors,
    ):
        for sid, row in scope.items():
            error = failure
            if error is None:
                try:
                    record = _prediction(row, paths[sid], model, cfg, experiment)
                    evaluate.validate_record(record, scope, experiment, prediction=True)
                    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            if error:
                entry = {"sample_id": sid, "error": error, "is_mock": is_mock,
                         "status": "error", "elapsed_ms": None, "boxes": []}
                errors.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
                meta["n_errors"] += 1
            else:
                predictions.write(line + "\n")
                meta["n_processed"] += 1
    meta["complete"] = meta["n_processed"] == len(scope) and not meta["n_errors"]
    meta["completed_at"] = utc_now()
    write_model_meta(meta_path, meta)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PCB detection on a local YOLO export")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--condition", default="clean", help="Only clean export images are supported")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--expected-sha256")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", dest="is_mock", action="store_true")
    mode.add_argument("--model-path", type=Path)
    try:
        out = run_batch(**vars(parser.parse_args()))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    print(out, meta.get("error", "complete" if meta["complete"] else "incomplete"))
    return 0 if meta["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
