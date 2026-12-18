"""Audit frozen classical clean-test deliveries and score them without inference."""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .evaluate import digest, evaluate, read_jsonl, read_manifest
from .preflight import preflight

RUNS = (("clean-test-K1-v1", "K1", "K1.json"),
        ("clean-test-K2-v1", "K2", "K2.json"),
        ("clean-test-K3-closing-v1", "K3", "K3-Closing.json"))
FILES = ("predictions.jsonl", "errors.jsonl", "run_meta.json", "config.json")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def extract_delivery(archive, output):
    """Only the twelve agreed regular members may be materialized."""
    expected = {f"{run}/{name}" for run, _, _ in RUNS for name in FILES}
    with zipfile.ZipFile(archive) as bundle:
        entries = bundle.infolist()
        names = [entry.filename for entry in entries]
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError("Expected exactly the three clean test runs and their four files")
        if any(entry.is_dir() or (entry.external_attr >> 16) & 0o170000 == 0o120000
               for entry in entries):
            raise ValueError("Test delivery must contain regular files")
        for entry in entries:
            path = output / entry.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bundle.read(entry))
    return {name: digest(output / name) for name in sorted(expected)}


def verify_counts(directory, prediction_count, gt_count):
    summaries = csv_rows(directory / "summary.csv")
    if [row["iou_threshold"] for row in summaries] != ["0.5", "0.33"]:
        raise ValueError("Expected both protocol IoU thresholds")
    for summary, folder in zip(summaries, (directory, directory / "iou_gt_0_33")):
        images = csv_rows(folder / "per_image.csv")
        classes = csv_rows(folder / "per_class_recall.csv")
        counts = {key: int(summary[key]) for key in ("tp", "fp", "fn", "n_gt", "n_pred", "n_images")}
        if (counts["n_images"] != 500 or len(images) != 500 or summary["status"] != "complete"
                or counts["n_gt"] != gt_count or counts["n_pred"] != prediction_count
                or counts["tp"] + counts["fn"] != gt_count
                or counts["tp"] + counts["fp"] != prediction_count
                or any(sum(int(row[key]) for row in images) != counts[key] for key in ("tp", "fp", "fn"))
                or {int(row["class_id"]) for row in classes} != set(range(6))
                or any(sum(int(row[key]) for row in classes) != counts[key] for key in ("n_gt", "tp", "fn"))):
            raise ValueError("Test per-image/class/summary totals do not reconcile")
    return summaries


def evaluate_archive(archive, manifest, ground_truth, freeze_record, detector_file, output_root, *,
                     archive_sha256, manifest_sha256, ground_truth_sha256, prediction_code_sha):
    for path, wanted in ((archive, archive_sha256), (manifest, manifest_sha256),
                         (ground_truth, ground_truth_sha256)):
        if digest(path) != wanted:
            raise ValueError("Pinned input SHA256 differs")
    freeze = json.loads(freeze_record.read_text(encoding="utf-8-sig"))
    if freeze.get("status") != "frozen_before_test" or freeze.get("selected") != "K3-Closing":
        raise ValueError("Expected the owner's pre-test K3-Closing freeze record")
    content = detector_file.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
    if blob != freeze["detector_blob"]:
        raise ValueError("Detector differs from the frozen Git blob")
    locks = {Path(row["config_path"]).name: row["config_sha256"]
             for row in freeze["validation"] if row.get("config_path")}
    if set(locks) != {name for _, _, name in RUNS}:
        raise ValueError("Frozen config hash set differs")
    main, truth = read_manifest(manifest), read_jsonl(ground_truth)
    test_ids = {sid for sid, row in main.items() if row["split"] == "test"}
    if len(test_ids) != 500 or set(truth) != set(main):
        raise ValueError("Expected full manifest/GT with the official 500-ID test scope")
    gt_count = sum(len(truth[sid]["boxes"]) for sid in test_ids)
    output_root.mkdir(parents=True, exist_ok=False)
    payload = extract_delivery(archive, output_root / "incoming")
    prepared = []
    # All runs must pass before any result is scored.
    for run, method, config_name in RUNS:
        folder = output_root / "incoming" / run
        batch = json.loads((folder / "run_meta.json").read_text(encoding="utf-8-sig"))
        if (batch.get("commit_sha") != prediction_code_sha or batch.get("code_dirty") is not False
                or batch.get("experiment_id") != run
                or digest(folder / "config.json") != locks[config_name]):
            raise ValueError("Run code identity, experiment ID or frozen config differs")
        config = {"experiment_id": run + "-isil-eval", "method": method, "condition": "clean",
                  "split": "test", "prediction_kind": "classical", "is_mock": False, "seed": 42,
                  "expected_manifest_sha256": manifest_sha256,
                  "expected_ground_truth_sha256": ground_truth_sha256,
                  "manifest_sha256": manifest_sha256, "method_config_sha256": locks[config_name],
                  "prediction_code_sha": prediction_code_sha, "timing_scope": batch.get("timing_scope")}
        files = {"manifest": manifest, "ground_truth": ground_truth,
                 "predictions": folder / "predictions.jsonl", "errors": folder / "errors.jsonl",
                 "run_meta": folder / "run_meta.json", "method_config": folder / "config.json"}
        with TemporaryDirectory() as temporary:
            report, _, _ = preflight(files, config, Path(temporary))
        write_json(output_root / (run + "-preflight.json"), report)
        if report["status"] != "ready" or set(report["expected_ids"]) != test_ids:
            raise ValueError("Clean test preflight is blocked")
        prepared.append((run, method, config, files, report))
    summaries, review_ids, evaluations = [], [], []
    for run, method, config, files, report in prepared:
        config_path = output_root / (run + "-evaluation_config.json")
        write_json(config_path, config)
        directory, metadata = evaluate(manifest, ground_truth, files["predictions"], config_path,
                                       output_root / "evaluations", prediction_errors=files["errors"],
                                       method_config=files["method_config"])
        predictions = read_jsonl(files["predictions"])
        count = sum(len(row["boxes"]) for row in predictions.values())
        for row in verify_counts(directory, count, gt_count):
            summaries.append(dict(row, operation="closing" if method == "K3" else None))
        images = csv_rows(directory / "per_image.csv")
        for criterion in ("fp", "fn"):
            ranked = sorted(images, key=lambda row: (-int(row[criterion]), row["sample_id"]))
            for rank, row in enumerate([r for r in ranked if int(r[criterion]) > 0][:5], 1):
                review_ids.append(dict(method=method, criterion=criterion, rank=rank, **row))
        evaluations.append({"run": run, "output_directory": str(directory),
                            "run_meta_sha256": digest(directory / "run_meta.json"),
                            "config_sha256": config["method_config_sha256"],
                            "status": metadata["status"], "preflight_status": report["status"]})
    result = {"status": "complete", "split": "test", "n_images_per_run": 500,
              "n_gt_per_run": gt_count, "archive_sha256": archive_sha256,
              "manifest_sha256": manifest_sha256, "ground_truth_sha256": ground_truth_sha256,
              "freeze_record_sha256": digest(freeze_record), "detector_blob": blob,
              "prediction_code_sha": prediction_code_sha, "payload_sha256": payload,
              "summaries": summaries, "error_review_ids": review_ids, "evaluations": evaluations,
              "selection_changed": False, "selected_before_test": "K3-Closing",
              "inference_performed": False, "cpu_benchmark_verified": False,
              "visual_error_review_completed": False}
    write_json(output_root / "report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "manifest", "ground-truth", "freeze-record", "detector-file", "output-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("archive-sha256", "manifest-sha256", "ground-truth-sha256", "prediction-code-sha"):
        parser.add_argument("--" + name, required=True)
    try:
        result = evaluate_archive(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(2, f"Classical clean test rejected: {error}\n")
    print(result["status"])


if __name__ == "__main__":
    main()
