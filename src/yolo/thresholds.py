from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from src.evaluation import evaluate

from .config import DEFAULT_CONFIG_PATH, load_config
from .inference import inference_options, load_model
from .metadata import canonical_sha256, utc_now, write_model_meta
from .run import resolve_samples, run_batch
from .validate_dataset import valid_sha256
from .weights import calculate_sha256, inspect_weight

OUTPUT = Path("artifacts/yolo")
TIE_BREAK = ["micro_f1_desc", "recall_desc", "fp_asc", "config_order"]


def read_object(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def candidates(config):
    values = config["validation"]["confidence_candidates"]
    if not isinstance(values, list) or not values or any(
        type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values
    ):
        raise ValueError("Expected finite confidence candidates in [0, 1]")
    if len(set(values)) != len(values):
        raise ValueError("Duplicate confidence candidates")
    return values


def select_best(rows):
    def rank(row):
        tp, fp, fn = (row[key] for key in ("tp", "fp", "fn"))
        if any(type(v) is not int or v < 0 for v in (tp, fp, fn)):
            raise ValueError("Invalid detection counts")
        return Fraction(2 * tp, 2 * tp + fp + fn or 1), Fraction(tp, tp + fn or 1), -fp

    return max(rows, key=rank)


def experiment(experiment_id, split, is_mock, cfg):
    return evaluate.validate_config({
        "experiment_id": experiment_id, "method": "yolo", "prediction_kind": "yolo",
        "split": split, "condition": "clean", "is_mock": is_mock, "seed": cfg["training"]["seed"],
    })


def output_folder(root, kind, spec):
    path = Path(root).resolve() / ("mock" if spec["is_mock"] else "real") / kind / spec["experiment_id"]
    if path.resolve() != path:
        raise ValueError("Unsafe output path")
    path.mkdir(parents=True, exist_ok=False)
    return path


def effective_config(cfg, confidence):
    result = dict(cfg, variant="yolo", inference=dict(cfg["inference"], confidence=confidence))
    inference_options(result)
    return result


def check_checkpoint(model_path, training_meta, config_hash, expected_sha256=None, *, config=None):
    if not model_path or not training_meta:
        raise ValueError("Model path and training metadata required")
    info = read_object(training_meta)
    required = dict(status="completed", work_type="full", package_type="full", model_name="yolo11n")
    if any(info.get(k) != v for k, v in required.items()) or info.get("is_mock", False) is not False:
        raise ValueError("Expected completed full training with matching model and config")
    if not valid_sha256(info.get("config_sha256")) or not valid_sha256(config_hash):
        raise ValueError("Missing training config SHA256")
    if info.get("training_source") == "ultralytics_direct" and info.get("checkpoints_verified") is not True:
        raise ValueError("Unverified imported checkpoints")
    if config is not None and info.get("config_canonical_sha256"):
        if info["config_canonical_sha256"] != canonical_sha256(config):
            raise ValueError("Training config differs")
    if info["config_sha256"] != config_hash:
        original = Path(training_meta).parent / "config.json"
        if (config is None or not original.is_file() or calculate_sha256(original) != info["config_sha256"]
                or canonical_sha256(load_config(original)) != canonical_sha256(config)):
            raise ValueError("Training config SHA256 mismatch")
    digest = info.get("best_checkpoint_sha256")
    if not valid_sha256(digest) or not info.get("best_checkpoint"):
        raise ValueError("Missing best checkpoint identity")
    if not all(valid_sha256(info.get(k)) for k in ("manifest_sha256", "ground_truth_sha256")):
        raise ValueError("Missing training manifest or ground truth SHA256")
    if expected_sha256 is not None and (
        not valid_sha256(expected_sha256) or digest.lower() != expected_sha256.lower()
    ):
        raise ValueError("Expected model SHA256 differs from training metadata")
    weight = inspect_weight(model_path, digest)
    if weight.status != "valid":
        raise ValueError(f"Checkpoint verification failed: {weight.status}")
    return info, weight.sha256


def check_inputs(root, manifest, ground_truth, split, spec):
    scope, paths = resolve_samples(manifest, root, split)
    hashes = {
        "manifest_sha256": calculate_sha256(manifest),
        "ground_truth_sha256": calculate_sha256(ground_truth),
        "id_map_sha256": calculate_sha256(root / "id_map.csv"),
    }
    if not spec["is_mock"]:
        audit = read_object(root / "export_audit.json")
        if audit.get("dataset") == "pilot" or audit.get("status") != "frozen":
            raise ValueError("Expected a frozen non-pilot export")
        if any(audit.get(k) != v for k, v in hashes.items()):
            raise ValueError("Manifest, ground truth or id_map differs from export audit")
        counts = audit.get("split_counts")
        if not isinstance(counts, dict) or counts.get(split) != len(scope):
            raise ValueError("Export split count mismatch")
    truth = evaluate.read_jsonl(Path(ground_truth))
    if {sid for sid, row in truth.items() if row.get("split") == split} != scope.keys():
        raise ValueError("Ground truth IDs differ from selected split")
    for sid in scope:
        evaluate.validate_record(truth[sid], scope, spec)
    hashes["images_sha256"] = image_digest(paths)
    return scope, paths, truth, hashes


def image_digest(paths):
    digest = hashlib.sha256()
    for sid in sorted(paths):
        digest.update(bytes.fromhex(calculate_sha256(paths[sid])))
    return digest.hexdigest()


def score_candidate(folder, spec, cfg, scope, truth, identity, confidence):
    meta = read_object(folder / "run_meta.json")
    settings = effective_config(cfg, confidence)
    config_hash = calculate_sha256(folder / "method_config.json")
    expected = {
        **spec, **identity, "config": settings, "config_sha256": config_hash,
        "method_config_sha256": config_hash, "n_expected": len(scope), "n_processed": len(scope),
        "n_errors": 0, "complete": True,
    }
    if any(type(meta.get(k)) is not type(v) or meta[k] != v for k, v in expected.items()):
        reason = meta.get("error", "Incomplete batch or inconsistent candidate identity")
        raise ValueError(f"{spec['experiment_id']}: {reason}")
    if (canonical_sha256(read_object(folder / "method_config.json")) != canonical_sha256(settings)
            or evaluate.read_jsonl(folder / "errors.jsonl")):
        raise ValueError("Invalid method config or failed predictions")
    predictions = evaluate.read_jsonl(folder / "predictions.jsonl")
    if predictions.keys() != scope.keys():
        raise ValueError("Prediction IDs differ from validation scope")
    for record in predictions.values():
        evaluate.validate_record(record, scope, spec, prediction=True)
        if record.get("status", "ok") != "ok":
            raise ValueError("Failed prediction")
    summary, _, _ = evaluate.score_images(list(scope), truth, predictions, 0.5, True, spec, "complete")
    return {
        "experiment_id": spec["experiment_id"], "confidence": confidence,
        "method_config_sha256": config_hash, "n_errors": 0,
        "method_config_canonical_sha256": canonical_sha256(settings),
        "predictions_sha256": calculate_sha256(folder / "predictions.jsonl"),
        "run_meta_sha256": calculate_sha256(folder / "run_meta.json"),
        "errors_sha256": calculate_sha256(folder / "errors.jsonl"),
        **{k: summary[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1",
                                  "mean_matched_iou", "n_images")},
    }


def run_sweep(
    *, manifest, ground_truth, data_root, experiment_id, split="val", config=DEFAULT_CONFIG_PATH,
    model_path=None, training_meta=None, expected_sha256=None, output_root=OUTPUT, is_mock=False,
):
    if split != "val":
        raise ValueError("Confidence selection requires split=val")
    if is_mock and (
        Path(output_root).resolve() == OUTPUT.resolve()
        or any(x is not None for x in (model_path, training_meta, expected_sha256))
    ):
        raise ValueError("Mock selection requires a separate temporary root and no checkpoint")
    cfg = load_config(config)
    values = candidates(cfg)
    spec = experiment(experiment_id, split, is_mock, cfg)
    root = Path(data_root)
    source_hash = calculate_sha256(config)
    model_hash = None
    if not is_mock:
        info, model_hash = check_checkpoint(model_path, training_meta, source_hash, expected_sha256, config=cfg)
    scope, paths, truth, hashes = check_inputs(root, manifest, ground_truth, split, spec)
    if not is_mock and any(info.get(k) != hashes[k] for k in
                           ("manifest_sha256", "ground_truth_sha256", "id_map_sha256")):
        raise ValueError("Validation manifest or GT differs from training")
    out = output_folder(output_root, "thresholds", spec)
    decision = out / "threshold_decision.json"
    write_model_meta(decision, {**spec, "complete": False})
    for source, name in ((config, "config.json"), (manifest, "manifest.csv"),
                         (ground_truth, "ground_truth.jsonl"), (root / "id_map.csv", "id_map.csv")):
        shutil.copyfile(source, out / name)
    identity = dict(model_sha256=model_hash, source_config_sha256=source_hash,
                    manifest_sha256=hashes["manifest_sha256"], id_map_sha256=hashes["id_map_sha256"])
    loader = lru_cache(maxsize=1)(load_model)
    rows = []
    for index, value in enumerate(values):
        candidate_id = f"{experiment_id}-c{index + 1}"
        folder = run_batch(
            manifest=manifest, data_root=root, split=split, experiment_id=candidate_id,
            output_dir=out, is_mock=is_mock, config=config, model_path=model_path,
            expected_sha256=model_hash, confidence=value, _model_loader=loader,
        )
        if (calculate_sha256(ground_truth) != hashes["ground_truth_sha256"]
                or calculate_sha256(manifest) != hashes["manifest_sha256"]
                or calculate_sha256(config) != source_hash
                or image_digest(paths) != hashes["images_sha256"]
                or (not is_mock and calculate_sha256(model_path) != model_hash)):
            raise ValueError("Inputs changed during confidence selection")
        rows.append(score_candidate(folder, dict(spec, experiment_id=candidate_id), cfg,
                                    scope, truth, identity, value))
    best = select_best(rows)
    evaluate.write_csv(out / "threshold_candidates.csv", list(rows[0]), rows)
    write_model_meta(decision, {
        **spec, **identity, **hashes, "validation_manifest_sha256": hashes["manifest_sha256"],
        "source_config_canonical_sha256": canonical_sha256(cfg),
        "candidates_csv_sha256": calculate_sha256(out / "threshold_candidates.csv"),
        "model_name": cfg["model"]["name"], "selected_confidence": best["confidence"],
        "confidence_candidates": values, "selection_metric": "class_agnostic_micro_f1",
        "selection_split": split, "comparison_iou": 0.5, "comparison_operator": ">=",
        "nms_iou": cfg["inference"]["iou"], "max_det": cfg["inference"]["max_det"],
        "method_config_sha256": best["method_config_sha256"], "candidates": rows,
        "tie_break": TIE_BREAK, "created_at": utc_now(), "complete": True,
    })
    return out


def cli(function, *, evaluation=False):
    parser = argparse.ArgumentParser(description=function.__doc__ or function.__name__)
    parser.add_argument("--real", action="store_true", required=True, help="Explicitly run a real checkpoint")
    for key in ("manifest", "ground-truth", "data-root", "model-path", "training-meta"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--split", default="val", choices=["val", "test"] if evaluation else ["val"])
    if evaluation:
        parser.add_argument("--decision", type=Path, help="Frozen validation decision, required for test")
    args = vars(parser.parse_args())
    args.pop("real")
    try:
        print(function(**args))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    cli(run_sweep)
