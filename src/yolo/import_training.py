from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path

import yaml

from src.data.export_yolo import sample_stem
from src.evaluation import evaluate

from .config import load_config
from .inference import load_model
from .metadata import canonical_sha256, utc_now, write_model_meta
from .training import build_training_args, select_best_validation_epoch
from .validate_dataset import valid_sha256, validate_id_map
from .weights import calculate_sha256, inspect_weight

MAP = "metrics/mAP50-95(B)"


def _results(path, epochs):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = [name.strip() for name in reader.fieldnames or []]
        if not {"epoch", MAP}.issubset(fields) or len(set(fields)) != len(fields) or "" in fields:
            raise ValueError("Invalid results.csv columns")
        reader.fieldnames = fields
        history = {name: [] for name in fields}
        for number, row in enumerate(reader, 1):
            if None in row or any(not v or not v.strip() for v in row.values()):
                raise ValueError(f"Malformed results.csv row {number}")
            if int(row["epoch"]) != number or number > epochs:
                raise ValueError("Expected consecutive epochs starting at 1")
            for key, raw in row.items():
                value = float(raw)
                if not math.isfinite(value) or (key.startswith("metrics/") and not 0 <= value <= 1):
                    raise ValueError(f"Invalid {key} at epoch {number}")
                if key == "time" and (value < 0 or (history[key] and value < history[key][-1])):
                    raise ValueError("Invalid cumulative epoch time")
                history[key].append(value)
    if len(history["epoch"]) != epochs:
        raise ValueError("Incomplete epoch history")
    return history


def _arguments(path, config, cfg):
    args = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(args, dict) or args.get("task") != "detect" or args.get("mode") != "train":
        raise ValueError("Expected detection training args.yaml")
    if Path(str(args.get("model"))).name != cfg["model"]["pretrained_weights"]:
        raise ValueError("Unexpected starting model")
    if not isinstance(args.get("data"), str) or not args["data"].strip() or args.get("resume"):
        raise ValueError("Expected an identifiable direct training dataset without resume")
    expected = build_training_args("full", args["data"], config_path=config)
    expected.pop("device")
    expected.pop("data")
    if args.get("batch") == cfg["training"]["fallback_batch"]:
        expected["batch"] = cfg["training"]["fallback_batch"]
    for key, value in expected.items():
        actual = args.get(key)
        if actual != value or (type(value) in (int, bool) and type(actual) is not type(value)):
            raise ValueError(f"Training config mismatch: {key}")
        if isinstance(actual, bool) and not isinstance(value, bool):
            raise ValueError(f"Invalid training argument: {key}")
    if (args["epochs"] <= 2 or args.get("split", "val") != "val" or args.get("fraction", 1) != 1
            or args.get("single_cls") or args.get("classes") is not None
            or "pilot" in re.split("[^a-z0-9]+", args["data"].lower())):
        raise ValueError("Unsupported pilot, subset or validation split")
    return args, {k: v for k, v in args.items() if k not in expected}


def _dataset(manifest, ground_truth, id_map, export_audit):
    audit = json.loads(export_audit.read_text(encoding="utf-8"))
    if (not isinstance(audit, dict) or audit.get("dataset") != "yolo_train_val"
            or audit.get("status") != "frozen" or id_map.name != "id_map.csv"):
        raise ValueError("Expected a frozen train/val export")
    hashes = dict(manifest_sha256=calculate_sha256(manifest), ground_truth_sha256=calculate_sha256(ground_truth),
                  id_map_sha256=calculate_sha256(id_map))
    if any(audit.get(k) != v for k, v in hashes.items()):
        raise ValueError("Export audit hash mismatch")
    rows = evaluate.read_manifest(manifest)
    gt = evaluate.read_jsonl(ground_truth)
    issues = []
    mapping = validate_id_map(id_map.parent, "yolo_train_val", issues)
    counts = Counter(r["split"] for r in rows.values())
    if (issues or set(counts) != {"train", "val"} or dict(counts) != audit.get("split_counts")
            or rows.keys() != gt.keys() or rows.keys() != mapping.keys()):
        raise ValueError("Inconsistent training dataset")
    for sid, row in rows.items():
        if mapping[sid] != (sample_stem(sid), row["split"]):
            raise ValueError(f"Invalid mapping: {sid}")
        evaluate.validate_record(gt[sid], rows, {"is_mock": False})
    return dict(hashes, export_audit_sha256=calculate_sha256(export_audit))


def _verify_checkpoint(path, digest, args, history, expected_map):
    model, _ = load_model(path, digest)
    architecture = model.model.yaml
    if (model.task != "detect" or not isinstance(architecture, dict) or architecture.get("scale") != "n"
            or Path(architecture.get("yaml_file", "")).stem not in ("yolo11", "yolo11n")):
        raise ValueError("Expected a YOLO11n detection checkpoint")
    ckpt = model.ckpt
    if (not isinstance(ckpt, dict) or ckpt.get("version") != "8.3.202" or ckpt.get("epoch") != -1
            or "optimizer" not in ckpt or ckpt["optimizer"] is not None
            or ckpt.get("train_results") != history):
        raise ValueError("Missing finalization evidence or mismatched checkpoint history")
    saved = ckpt.get("train_args")
    mutable = {"save_dir", "workers", "warmup_bias_lr"}
    if not isinstance(saved, dict) or any(saved.get(k) != v for k, v in args.items() if k not in mutable):
        raise ValueError("Checkpoint arguments differ from args.yaml")
    metrics = ckpt.get("train_metrics")
    if not isinstance(metrics, dict):
        raise ValueError("Missing checkpoint training metrics")
    for key in (MAP, "fitness"):
        value = metrics.get(key)
        if type(value) not in (float, int) or not 0 <= value <= 1 or float(f"{value:.6g}") != expected_map:
            raise ValueError(f"Unexpected checkpoint {key}")
    if metrics["fitness"] != metrics[MAP]:
        raise ValueError("Checkpoint fitness differs from detection mAP50-95")
    return metrics["fitness"]


def import_training(
    *, training_dir, config, manifest, ground_truth, id_map, export_audit, output_dir,
    source_commit=None, environment=None, verify_trusted_checkpoints=False,
):
    root = Path(training_dir).resolve()
    out = Path(output_dir).resolve()
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    if source_commit is not None and not re.fullmatch(r"[0-9a-fA-F]{7,40}", source_commit):
        raise ValueError("Invalid source commit")
    env = json.loads(Path(environment).read_text(encoding="utf-8")) if environment else {}
    if not isinstance(env, dict):
        raise ValueError("Expected a training environment JSON object")
    reported = env.get("pretrained_sha256")
    if reported is not None and not valid_sha256(reported):
        raise ValueError("Invalid reported pretrained_sha256")
    release = env.get("ultralytics_version", env.get("ultralytics"))
    if "ultralytics" in env and release != env["ultralytics"]:
        raise ValueError("Conflicting Ultralytics versions")
    cfg = load_config(config)
    args_file, results = root / "args.yaml", root / "results.csv"
    args, runtime = _arguments(args_file, config, cfg)
    history = _results(results, args["epochs"])
    best = select_best_validation_epoch(results)
    dataset = _dataset(Path(manifest), Path(ground_truth), Path(id_map), Path(export_audit))
    weights = {}
    for name in ("best", "last"):
        path = root / "weights" / f"{name}.pt"
        weight = inspect_weight(path)
        if path.resolve() != path or not weight.sha256:
            raise ValueError(f"Missing or invalid {name}.pt: {weight.status}")
        weights[f"{name}_checkpoint"] = str(path)
        weights[f"{name}_checkpoint_sha256"] = weight.sha256
    verified = verify_trusted_checkpoints is True
    fitness = {}
    if verified:
        if ("ultralytics_version" in env or "ultralytics" in env) and release != "8.3.202":
            raise ValueError("Environment differs from supported checkpoint version")
        for name, score in (("best", best["map50_95"]), ("last", history[MAP][-1])):
            fitness[name] = _verify_checkpoint(
                Path(weights[f"{name}_checkpoint"]), weights[f"{name}_checkpoint_sha256"], args, history, score
            )
        if fitness["best"] < fitness["last"]:
            raise ValueError("Best checkpoint fitness below final fitness")
    meta = {
        **weights, **dataset, "training_source": "ultralytics_direct", "post_training_import": True,
        "imported_at": utc_now(), "status": "completed" if verified else "unverified",
        "checkpoints_verified": verified, "approval_status": "unconfirmed", "source_commit": source_commit,
        "work_type": "full", "package_type": "full", "model_name": cfg["model"]["name"],
        "training_environment": env, "starting_weight_path": args["model"], "starting_weight_sha256": None,
        "reported_starting_weight_sha256": reported,
        "runtime_args": runtime, "target_epochs": args["epochs"], "completed_epochs": len(history["epoch"]),
        "requested_batch": cfg["training"]["batch"], "actual_batch": args["batch"],
        "image_size": args["imgsz"], "seed": args["seed"], "augmentation": cfg["training"]["augmentation"],
        "config_sha256": calculate_sha256(config), "config_canonical_sha256": canonical_sha256(cfg),
        "args.yaml_sha256": calculate_sha256(args_file), "results.csv_sha256": calculate_sha256(results),
        "csv_best_validation_epoch": best["epoch"], "csv_best_validation_map50_95": best["map50_95"],
        "validation_map50_95": history[MAP], "best_validation_epoch": None,
        "best_validation_map50_95": fitness.get("best"), "model_selection_metric": "mAP50-95" if verified else None,
        "checkpoint_fitness": fitness, "ultralytics_version": "8.3.202" if verified else release,
    }
    canonical_sha256(meta)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config, out / "config.json")
    write_model_meta(out / "model_meta.json", meta)
    return out / "model_meta.json"


def main():
    parser = argparse.ArgumentParser(description="Verify a completed local Ultralytics training export")
    for key in ("training-dir", "config", "manifest", "ground-truth", "id-map", "export-audit", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--source-commit")
    parser.add_argument("--environment", type=Path)
    parser.add_argument("--verify-trusted-checkpoints", action="store_true",
                        help="Load trusted local checkpoints to verify finalization. Otherwise status is unverified.")
    try:
        print(import_training(**vars(parser.parse_args())))
    except (ValueError, OSError, RuntimeError, yaml.YAMLError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
