"""Verify and evaluate an archived nine-candidate K1 validation delivery."""

import argparse
import csv
import json
import math
import re
import shutil
import zipfile
from fractions import Fraction
from pathlib import Path, PurePosixPath, PureWindowsPath

from .evaluate import digest
from .run_batch import run_tasks

CANDIDATES = tuple((threshold, area) for threshold in (15, 30, 60) for area in (2, 5, 10))
def reference_config_path(root):
    frozen_k1 = root / "configs/classical/K1.json"
    return frozen_k1 if frozen_k1.is_file() else root / "configs/classic.json"


REFERENCE_CONFIG = reference_config_path(Path(__file__).resolve().parents[2])


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fraction(numerator, denominator):
    return Fraction(numerator, denominator) if denominator else Fraction(0)


def selection_key(row):
    tp, fp, fn = (row[key] for key in ("tp", "fp", "fn"))
    return (-fraction(2 * tp, 2 * tp + fp + fn), -fraction(tp, tp + fn), fp,
            CANDIDATES.index((row["threshold"], row["min_area"])))


def rank_candidates(rows):
    """Apply the pre-recorded rule to nine complete, comparable real val results."""
    if len(rows) != 9 or {(r["threshold"], r["min_area"]) for r in rows} != set(CANDIDATES):
        raise ValueError("Exactly the nine distinct agreed K1 candidates are required")
    for row in rows:
        if (row.get("status") != "complete" or row.get("n_images") != 200
                or row.get("n_errors") != 0 or row.get("is_mock") is not False):
            raise ValueError("Ranking requires all nine complete real 200-image val results")
        for key in ("tp", "fp", "fn", "n_gt", "n_pred"):
            if type(row.get(key)) is not int or row[key] < 0:
                raise ValueError(f"Invalid integer count: {key}")
        if row["tp"] + row["fn"] != row["n_gt"] or row["tp"] + row["fp"] != row["n_pred"]:
            raise ValueError("TP/FP/FN totals do not reconcile")
    if len({r["n_gt"] for r in rows}) != 1:
        raise ValueError("Candidates must use the same ground truth")
    return sorted(rows, key=selection_key)


def extract_verified(archive, destination):
    """Preserve original bytes and verify complete SHA256SUMS coverage."""
    with zipfile.ZipFile(archive) as bundle:
        files = {}
        for entry in bundle.infolist():
            name = entry.filename
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or "\\" in name
                    or PureWindowsPath(name).anchor or str(path) != name.rstrip("/")
                    or (entry.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f"Invalid archive path: {name}")
            if entry.is_dir():
                continue
            if name in files:
                raise ValueError(f"Duplicate archive member: {name}")
            files[name] = entry
        hashes = {}
        for line in bundle.read("SHA256SUMS.txt").decode("utf-8-sig").splitlines():
            checksum, name = line.split(maxsplit=1)
            name = name.removeprefix("*")
            if not re.fullmatch(r"[a-f0-9]{64}", checksum) or name in hashes:
                raise ValueError("Invalid or duplicate SHA256SUMS entry")
            hashes[name] = checksum
        if set(hashes) != set(files) - {"SHA256SUMS.txt"}:
            raise ValueError("SHA256SUMS must cover every payload file exactly once")
        destination.mkdir(parents=True)
        for name, entry in files.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(entry) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
            if name in hashes and digest(target) != hashes[name]:
                raise ValueError(f"Archive hash mismatch: {name}")
    return hashes


def run_validation(archive, manifest, ground_truth, output_root, *, manifest_sha256,
                   ground_truth_sha256, reference_config=REFERENCE_CONFIG):
    for path, expected in ((manifest, manifest_sha256), (ground_truth, ground_truth_sha256)):
        if digest(path) != expected:
            raise ValueError(f"Input differs from the approved delivery: {path.name}")
    output_root.mkdir(parents=True, exist_ok=False)
    incoming = output_root / "incoming"
    hashes = extract_verified(archive, incoming)
    write_json(output_root / "archive_receipt.json", {
        "archive_sha256": digest(archive), "archive_bytes": archive.stat().st_size,
        "manifest_sha256": manifest_sha256, "ground_truth_sha256": ground_truth_sha256,
        "reference_config_sha256": digest(reference_config),
        "payload_sha256": hashes,
    })
    technical = csv_rows(incoming / "summary.csv")
    if [(int(row["threshold"]), int(row["min_area"])) for row in technical] != list(CANDIDATES):
        raise ValueError("Technical summary differs from the nine-candidate protocol order")
    baseline = json.loads(reference_config.read_text(encoding="utf-8-sig"))
    if (baseline.get("variant") != "K1" or baseline.get("gaussian_enabled") is not False
            or baseline.get("morphology_enabled") is not False or baseline.get("roi") is not None):
        raise ValueError("Reference config must be the agreed clean K1 baseline")
    tasks = []
    for source in technical:
        name = source["experiment_id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError("Invalid batch experiment ID")
        config_file = incoming / name / "config.json"
        config = json.loads(config_file.read_text(encoding="utf-8-sig"))
        wanted = dict(baseline, variant="K1", threshold=int(source["threshold"]),
                      min_area=int(source["min_area"]))
        if config != wanted or config.get("roi") is not None:
            raise ValueError(f"Non-grid settings differ from the agreed reference: {name}")
        if (source["manifest_sha256"] != manifest_sha256
                or source["config_sha256"] != digest(config_file)):
            raise ValueError(f"Technical summary hash mismatch: {name}")
        if (any(int(source[k]) != 200 for k in ("n_expected", "n_processed"))
                or int(source["n_errors"]) != 0 or source["complete"].lower() != "true"):
            raise ValueError(f"Technical summary reports an incomplete candidate: {name}")
        tasks.append({"experiment_id": name + "-isil-eval", "method": "K1", "split": "val",
                      "condition": "clean", "is_mock": False, "batch_dir": str((incoming / name).resolve())})
    inputs = output_root / "inputs"
    inputs.mkdir()
    for path, name in ((manifest, "manifest.csv"), (ground_truth, "ground_truth.jsonl")):
        shutil.copyfile(path, inputs / name)
    jobs = {"manifest": str((inputs / "manifest.csv").resolve()),
            "ground_truth": str((inputs / "ground_truth.jsonl").resolve()), "seed": 42,
            "expected_manifest_sha256": manifest_sha256,
            "expected_ground_truth_sha256": ground_truth_sha256, "tasks": tasks}
    task_file = output_root / "tasks.json"
    write_json(task_file, jobs)
    evaluation_root = output_root / "evaluations"
    preflight = run_tasks(task_file, evaluation_root, check_only=True)
    write_json(output_root / "preflight.json", preflight)
    if preflight["status"] != "ready":
        raise ValueError("Delivery preflight blocked scoring; see preflight.json")
    result = run_tasks(task_file, evaluation_root)
    write_json(output_root / "evaluation_run.json", result)
    if result["status"] != "complete":
        raise ValueError("Evaluation incomplete; no protocol ranking was produced")
    candidates, all_rows = [], []
    for source, task in zip(technical, result["tasks"]):
        directory = Path(task["output"])
        for summary in csv_rows(directory / "summary.csv"):
            row = {key: int(summary[key]) for key in ("tp", "fp", "fn", "n_gt", "n_pred", "n_images")}
            row.update(threshold=int(source["threshold"]), min_area=int(source["min_area"]),
                       status=summary["status"], is_mock=False, n_errors=0,
                       experiment_id=source["experiment_id"], iou_threshold=summary["iou_threshold"],
                       iou_operator=">=" if summary["iou_threshold"] == "0.5" else ">",
                       **{key: float(summary[key]) for key in ("precision", "recall", "f1")})
            if row["n_pred"] != int(source["total_predicted_boxes"]):
                raise ValueError("Source prediction count differs from evaluation")
            for key, source_key in (("mean_ms", "mean_elapsed_ms"), ("median_ms", "median_elapsed_ms")):
                if not math.isclose(float(summary[key]), float(source[source_key]), abs_tol=1e-8):
                    raise ValueError("Source timing summary differs from prediction records")
            details = directory / ("iou_gt_0_33" if summary["iou_threshold"] == "0.33" else "")
            per_image = csv_rows(details / "per_image.csv")
            per_class = csv_rows(details / "per_class_recall.csv")
            for key in ("tp", "fp", "fn"):
                if sum(int(image[key]) for image in per_image) != row[key]:
                    raise ValueError("Per-image totals differ from summary")
            if (sum(int(c["n_gt"]) for c in per_class) != row["n_gt"]
                    or any(sum(int(c[key]) for c in per_class) != row[key] for key in ("tp", "fn"))):
                raise ValueError("Per-class totals differ from summary")
            all_rows.append(row)
            if summary["iou_threshold"] == "0.5":
                candidates.append(row)
    ranked = rank_candidates(candidates)
    winner = ranked[0]
    decision = {
        "status": "complete", "selection_split": "val", "comparison_iou": 0.5,
        "comparison_operator": ">=", "selection_rule": ["exact_micro_f1_desc", "exact_recall_desc",
                                                           "fp_asc", "fixed_candidate_order"],
        "protocol_best": winner, "ranking": ranked,
        "next_step": "Beyza confirms and runs K2, K3-Opening, K3-Closing with the shared parameters",
        "archive_sha256": digest(archive), "manifest_sha256": manifest_sha256,
        "ground_truth_sha256": ground_truth_sha256, "test_evaluated": False,
    }
    with (output_root / "candidate_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0])); writer.writeheader(); writer.writerows(all_rows)
    write_json(output_root / "decision.json", decision)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "manifest", "ground-truth", "output-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--ground-truth-sha256", required=True)
    parser.add_argument("--reference-config", type=Path, default=REFERENCE_CONFIG)
    try:
        decision = run_validation(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(2, f"K1 validation rejected: {error}\n")
    print(json.dumps(decision["protocol_best"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
