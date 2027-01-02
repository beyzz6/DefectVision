"""Evaluate stored DeepPCB predictions using the shared PRD v1.2 protocol."""

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import sleep

from .matching import match_boxes, validate_bbox

SCHEMA_VERSION = "1.0"
THRESHOLDS = ((0.50, True), (0.33, False))
CLASSES = ("open", "short", "mousebite", "spur", "copper", "pin-hole")
SUMMARY_FIELDS = (
    "method", "condition", "split", "iou_threshold", "n_images", "n_gt", "n_pred",
    "tp", "fp", "fn", "precision", "recall", "f1", "mean_matched_iou", "mean_ms",
    "median_ms", "is_mock", "status",
)
IMAGE_FIELDS = ("sample_id", "tp", "fp", "fn", "matched_ious", "elapsed_ms")
CLASS_FIELDS = ("class_id", "class_name", "n_gt", "tp", "fn", "recall")


def digest(path):
    if path is None:
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def add_record(records, record, source):
    if not isinstance(record, dict):
        raise ValueError(f"{source}: expected a record object")
    sample_id = record.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id or sample_id != sample_id.strip():
        raise ValueError(f"{source}: missing or invalid sample_id")
    if sample_id in records:
        raise ValueError(f"{source}: duplicate sample_id {sample_id}")
    records[sample_id] = record


def read_jsonl(path):
    records = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: {error.msg}") from error
            add_record(records, record, f"{path}:{line_number}")
    return records


def read_manifest(path):
    records = {}
    required = {"sample_id", "split", "width", "height"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: missing required manifest columns")
        for row in reader:
            add_record(records, row, f"{path}:{reader.line_num}")
            try:
                row["width"], row["height"] = int(row["width"]), int(row["height"])
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}:{reader.line_num}: invalid image dimensions") from error
            if (min(row["width"], row["height"]) <= 0
                    or row["split"] not in {"train", "val", "test"}):
                raise ValueError(f"{path}:{reader.line_num}: invalid image dimensions or split")
    return records


def read_config(path):
    return validate_config(json.loads(path.read_text(encoding="utf-8-sig")))


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Experiment config must be an object")
    for key in ("experiment_id", "method", "condition", "split", "prediction_kind"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"Experiment config requires {key}")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", config["experiment_id"]):
        raise ValueError("experiment_id may contain letters, digits, hyphens and underscores")
    if config["split"] not in {"train", "val", "test"}:
        raise ValueError("Experiment split must be train, val or test")
    if config["prediction_kind"] not in {"classical", "yolo"}:
        raise ValueError("prediction_kind must be classical or yolo")
    if type(config.get("is_mock")) is not bool or type(config.get("seed")) is not int:
        raise ValueError("Experiment config requires boolean is_mock and integer seed")
    return config


def validate_record(record, manifest, config, *, prediction=False):
    if record["sample_id"] not in manifest:
        raise ValueError("ID is not in the selected manifest scope")
    row = manifest[record["sample_id"]]
    if record.get("is_mock") is not config["is_mock"]:
        raise ValueError("Mock/real mismatch or missing boolean is_mock")
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version {SCHEMA_VERSION}")
    if (row["split"] != record.get("split")
            or any(type(record.get(dim)) is not int or row[dim] != record[dim]
                   for dim in ("width", "height"))):
        raise ValueError("Split or dimensions differ from the manifest")
    if not isinstance(record.get("boxes"), list):
        raise ValueError("boxes must be a list (use [] for zero boxes)")

    if prediction:
        if any(record.get(k) != config[k] for k in ("method", "condition")):
            raise ValueError("Prediction method or condition differs from the experiment")
        status = record.get("status", "ok")
        if status not in ("ok", "error"):
            raise ValueError("Prediction status, when provided, must be ok or error")
        elapsed = record.get("elapsed_ms")
        if "elapsed_ms" not in record:
            raise ValueError("Missing elapsed_ms field")
        if config["is_mock"] or status == "error":
            if elapsed is not None:
                raise ValueError("Mock or failed predictions must have null elapsed_ms")
            if status == "error" and record["boxes"]:
                raise ValueError("Failed predictions must have empty boxes")
        elif type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Real successful predictions require finite elapsed_ms >= 0")

    for box in record["boxes"]:
        if not isinstance(box, dict) or not {"class_id", "bbox"}.issubset(box):
            raise ValueError("Boxes require bbox and class_id")
        validate_bbox(box["bbox"], row["width"], row["height"])
        class_id = box["class_id"]
        if prediction and config["prediction_kind"] == "classical":
            if class_id is not None or "confidence" not in box or box["confidence"] is not None:
                raise ValueError("Classical boxes require null class_id and confidence")
        else:
            if type(class_id) is not int or not 0 <= class_id < len(CLASSES):
                raise ValueError("Class ID must be an integer in 0..5")
            if prediction:
                score = box.get("confidence")
                if type(score) not in (int, float) or not 0 <= score <= 1:
                    raise ValueError("YOLO confidence must be in [0, 1]")


def require_valid_rows(records, scope, config, *, prediction=False):
    for sample_id, record in records.items():
        try:
            validate_record(record, scope, config, prediction=prediction)
        except ValueError as error:
            label = "prediction" if prediction else "GT"
            raise ValueError(f"{label} {sample_id}: {error}") from error


def selected_ids(scope, eligible_path):
    if not scope:
        raise ValueError("Manifest has no images in the selected split")
    if eligible_path is None:
        return list(scope)
    ids = json.loads(eligible_path.read_text(encoding="utf-8-sig"))
    if (not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids)
            or len(set(ids)) != len(ids) or set(ids) - scope.keys()):
        raise ValueError("Eligible IDs must be a nonempty list of unique IDs from the selected split")
    keep = set(ids)
    return [i for i in scope if i in keep]


def evaluation_errors(ids, gt, predictions, reported):
    errors = []
    for sample_id in ids:
        if sample_id not in gt:
            errors.append({"sample_id": sample_id, "source": "ground_truth", "reason": "Missing GT row"})
        if sample_id in reported:
            errors.append({"sample_id": sample_id, "source": "prediction", "reason": reported[sample_id]})
        elif sample_id not in predictions or predictions[sample_id].get("status") == "error":
            reason = "Missing prediction row" if sample_id not in predictions else "Failed prediction without error details"
            errors.append({"sample_id": sample_id, "source": "prediction", "reason": reason})
    return errors


def validate_prediction_error(row, scope, config, predictions):
    sample_id = row["sample_id"]
    explanations = [row[key] for key in ("reason", "error") if key in row]
    if (sample_id not in scope or not explanations
            or any(not isinstance(value, str) or not value.strip() for value in explanations)):
        raise ValueError(f"Invalid prediction error record: {sample_id}")
    if len({value.strip() for value in explanations}) != 1:
        raise ValueError(f"Conflicting prediction error explanations: {sample_id}")
    if "is_mock" in row and row["is_mock"] is not config["is_mock"]:
        raise ValueError(f"Mock/real mismatch in prediction error: {sample_id}")
    if sample_id in predictions and predictions[sample_id].get("status", "ok") != "error":
        raise ValueError(f"Conflicting successful prediction and error record: {sample_id}")
    return explanations[0]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def score_images(ids, gt, predictions, threshold, inclusive, config, status):
    per_image, matched_ious, timings = [], [], []
    gt_class, hit_class = Counter(), Counter()
    for sample_id in ids:
        truth, predicted = gt[sample_id]["boxes"], predictions[sample_id]["boxes"]
        elapsed = predictions[sample_id]["elapsed_ms"]
        matches = match_boxes([b["bbox"] for b in truth], [b["bbox"] for b in predicted],
                              threshold, inclusive=inclusive)
        ious = [m.iou for m in matches]
        tp = len(matches)
        matched_ious.extend(ious)
        gt_class.update(box["class_id"] for box in truth)
        hit_class.update(truth[m.gt_index]["class_id"] for m in matches)
        if elapsed is not None:
            timings.append(elapsed)
        per_image.append({"sample_id": sample_id, "tp": tp, "fp": len(predicted) - tp,
                          "fn": len(truth) - tp, "matched_ious": json.dumps(ious), "elapsed_ms": elapsed})

    tp, fp, fn = (sum(row[key] for row in per_image) for key in ("tp", "fp", "fn"))
    summary = {
        "method": config["method"], "condition": config["condition"], "split": config["split"],
        "iou_threshold": threshold, "n_images": len(ids), "n_gt": tp + fn, "n_pred": tp + fp,
        "tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "mean_matched_iou": mean(matched_ious) if matched_ious else None,
        "mean_ms": mean(timings) if timings else None, "median_ms": median(timings) if timings else None,
        "is_mock": config["is_mock"], "status": status,
    }
    per_class = [{"class_id": c, "class_name": name, "n_gt": gt_class[c], "tp": hit_class[c],
                  "fn": gt_class[c] - hit_class[c], "recall": ratio(hit_class[c], gt_class[c])}
                 for c, name in enumerate(CLASSES)]
    return summary, per_image, per_class


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def code_sha():
    try:
        repo = Path(__file__).resolve().parents[2]
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def publish_results(staging, output):
    for delay in (0.05, 0.15, 0.35, 0.75, None):
        if output.exists():
            raise FileExistsError(f"Evaluation already exists: {output}")
        try:
            staging.rename(output)
        except PermissionError as error:
            if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            # Windows can briefly hold a handle on newly written result files.
            sleep(delay)
        else:
            return


def evaluate(manifest_path, gt_path, predictions_path, config_path, output_root, *,
             prediction_errors=None, eligible_ids=None, method_config=None, model=None):
    config = read_config(config_path)
    output = output_root / config["experiment_id"]
    if output.exists():
        raise FileExistsError(f"Evaluation already exists: {output}")

    hashes = {"manifest_sha256": digest(manifest_path), "config_sha256": digest(config_path),
              "ground_truth_sha256": digest(gt_path), "predictions_sha256": digest(predictions_path),
              "prediction_errors_sha256": digest(prediction_errors), "eligible_ids_sha256": digest(eligible_ids),
              "method_config_sha256": digest(method_config), "model_sha256": digest(model)}
    locked_test = not config["is_mock"] and config["split"] == "test"
    required = {"manifest_sha256", "method_config_sha256"} if locked_test else set()
    if locked_test and config["prediction_kind"] == "yolo":
        required.add("model_sha256")
    for key in ("manifest_sha256", "method_config_sha256", "model_sha256"):
        if key in required and (not config.get(key) or hashes[key] is None):
            raise ValueError(f"Real test requires a locked {key} and its input file")
        if key in config and config[key] != hashes[key]:
            raise ValueError(f"Computed {key} does not match experiment config")

    manifest = read_manifest(manifest_path)
    scope = {i: row for i, row in manifest.items() if row["split"] == config["split"]}
    requested = selected_ids(scope, eligible_ids)
    gt, predictions = read_jsonl(gt_path), read_jsonl(predictions_path)
    require_valid_rows(gt, manifest, config)
    require_valid_rows(predictions, scope, config, prediction=True)
    reported = {}
    if prediction_errors is not None:
        reported = {
            sample_id: validate_prediction_error(row, scope, config, predictions)
            for sample_id, row in read_jsonl(prediction_errors).items()
        }

    errors = evaluation_errors(requested, gt, predictions, reported)
    failed = {row["sample_id"] for row in errors}
    measured = [i for i in requested if i not in failed]
    status = "incomplete" if errors else "complete"
    metadata = {
        **config, **hashes, "schema_version": SCHEMA_VERSION, "prd_version": "1.2",
        "status": status, "n_errors": len(errors), "n_failed_images": len(failed),
        "n_split_images": len(scope), "n_requested_images": len(requested), "n_measured_images": len(measured),
        "measured_ids": measured, "failed_ids": [i for i in requested if i in failed],
        "git_head_sha": code_sha(), "prediction_code_sha": config.get("prediction_code_sha"),
        "evaluator_sha256": digest(Path(__file__)), "matching_sha256": digest(Path(__file__).with_name("matching.py")),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_environment": {"python": platform.python_version(), "platform": platform.platform(),
                                   "processor": platform.processor() or None},
        "timing_scope": config.get("timing_scope"),
        "matching": {"algorithm": "class-agnostic IoU greedy; sort by -IoU, GT index, prediction index",
                     "coordinates": "half-open xyxy", "thresholds": [">=0.50", ">0.33"]},
        "metric_policy": {"averaging": "micro", "zero_denominator": 0,
                          "zero_denominator_reason": "No positive denominator for this metric",
                          "mean_matched_iou_without_tp": None},
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_root) as temporary:
        staging = Path(temporary) / config["experiment_id"]
        staging.mkdir()
        summaries = []
        for threshold, inclusive in THRESHOLDS:
            summary, images, classes = score_images(measured, gt, predictions, threshold, inclusive, config, status)
            summaries.append(summary)
            directory = staging if inclusive else staging / "iou_gt_0_33"
            directory.mkdir(exist_ok=True)
            write_csv(directory / "per_image.csv", IMAGE_FIELDS, images)
            write_csv(directory / "per_class_recall.csv", CLASS_FIELDS, classes)
        write_csv(staging / "summary.csv", SUMMARY_FIELDS, summaries)
        (staging / "run_meta.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        (staging / "errors.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in errors), encoding="utf-8")
        publish_results(staging, output)
    return output, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "ground-truth", "predictions", "config"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--prediction-errors", type=Path)
    parser.add_argument("--eligible-ids", type=Path)
    parser.add_argument("--method-config", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    try:
        output, metadata = evaluate(
            args.manifest, args.ground_truth, args.predictions, args.config, args.output_root,
            prediction_errors=args.prediction_errors, eligible_ids=args.eligible_ids,
            method_config=args.method_config, model=args.model,
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"Evaluation rejected: {error}\n")
    print(f"{metadata['status']}: {metadata['n_measured_images']}/{metadata['n_requested_images']} images in {output}")
    return 1 if metadata["status"] == "incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
