"""Read-only audit of robustness inputs against the frozen official test data."""

import argparse
import csv
import hashlib
import io
import json
import random
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

import cv2
import numpy as np

from .evaluate import digest, read_jsonl, read_manifest, validate_record

SOURCE_PREFIX = "DeepPCB-08e98c4db5922613fb97176eb3d6497d48260cb1/PCBData/"
ROI = [8, 8, 632, 632]
CONDITIONS = {"clean_subset": (0, 0, 1.0), "shift3": (3, 3, 1.0),
              "brightness80": (0, 0, 0.8)}


def relative_name(value):
    if (not isinstance(value, str) or not value or "\\" in value
            or PureWindowsPath(value).anchor or ":" in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError(f"Expected a relative POSIX manifest path: {value!r}")
    return value


def member_index(bundle):
    index, backslashes = {}, []
    for entry in bundle.infolist():
        name = entry.filename.replace("\\", "/")
        relative_name(name.rstrip("/"))
        if (entry.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError("Archive symlinks are not valid robustness inputs")
        if "\\" in entry.orig_filename:
            backslashes.append(entry.orig_filename)
        if entry.is_dir():
            continue
        if name in index:
            raise ValueError(f"Ambiguous archive member: {name}")
        index[name] = entry.filename
    return index, backslashes


def inside(box):
    x1, y1, x2, y2 = box
    return 8 <= x1 < x2 <= 632 and 8 <= y1 < y2 <= 632


def decode(data):
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape[:2] != (640, 640) or image.dtype != np.uint8:
        raise ValueError("Expected a readable uint8 640x640 image")
    return image


def verify_package(archive, manifest, ground_truth, source_archive, *, archive_sha256,
                   manifest_sha256, ground_truth_sha256, source_archive_sha256):
    files = {"archive": (archive, archive_sha256), "manifest": (manifest, manifest_sha256),
             "ground_truth": (ground_truth, ground_truth_sha256),
             "source_archive": (source_archive, source_archive_sha256)}
    for name, (path, expected) in files.items():
        if digest(path) != expected:
            raise ValueError(f"Pinned {name} SHA256 differs")
    main = read_manifest(manifest)
    truth = read_jsonl(ground_truth)
    if main.keys() != truth.keys():
        raise ValueError("Main manifest/GT IDs differ")
    for record in truth.values():
        validate_record(record, main, {"is_mock": False})
    test_ids = sorted(sid for sid, row in main.items() if row["split"] == "test")
    if len(test_ids) != 500:
        raise ValueError("Expected the complete official 500-ID test pool")
    eligible = [sid for sid in test_ids if all(
        inside(box["bbox"]) and inside([v + 3 for v in box["bbox"]])
        for box in truth[sid]["boxes"])]
    excluded = sorted(set(test_ids) - set(eligible))
    if len(eligible) < 50:
        raise ValueError("Insufficient geometrically eligible test IDs")
    selected = sorted(random.Random(42).sample(eligible, 50))
    reports = []
    with zipfile.ZipFile(archive) as bundle, zipfile.ZipFile(source_archive) as source:
        index, backslashes = member_index(bundle)
        for condition, (dx, dy, factor) in CONDITIONS.items():
            read = lambda name: bundle.read(index[relative_name(name)])
            manifest_bytes = read(condition + "/manifest.csv")
            gt_bytes = read(condition + "/ground_truth.jsonl")
            meta_bytes = read(condition + "/condition.json")
            rows = list(csv.DictReader(io.StringIO(manifest_bytes.decode("utf-8-sig"))))
            records = [json.loads(line) for line in gt_bytes.decode("utf-8-sig").splitlines() if line.strip()]
            by_id = {record["sample_id"]: record for record in records}
            if (len(rows) != 50 or len(records) != len(by_id) or set(by_id) != set(selected)
                    or [row["sample_id"] for row in rows] != selected):
                raise ValueError(f"{condition}: IDs differ from the seed-42 official test selection")
            meta = json.loads(meta_bytes)
            expected_meta = {"condition": condition, "seed": 42, "sample_limit": 50, "roi": ROI,
                             "dx": dx, "dy": dy, "brightness_factor": factor,
                             "eligible_ids": eligible, "excluded_ids": excluded, "selected_ids": selected,
                             "parent_sample_id": {sid: sid for sid in selected}}
            if any(json.dumps(meta.get(key), sort_keys=True) != json.dumps(value, sort_keys=True)
                   for key, value in expected_meta.items()):
                raise ValueError(f"{condition}: condition metadata differs from the agreed protocol")
            expected_policy = {"reference": "unchanged", "test": condition, "classical_roi_mask": True,
                               "yolo_full_image": True, "clip_predictions_to_roi": True,
                               "padding": "constant_zero"}
            if meta.get("input_policy") != expected_policy:
                raise ValueError(f"{condition}: ROI/input policy differs")
            for row in rows:
                sid = row["sample_id"]
                original = main[sid]
                if any(str(row.get(k)) != str(original[k]) for k in ("group_id", "split", "width", "height")):
                    raise ValueError(f"{condition}/{sid}: manifest identity/dimensions differ")
                for field in ("reference_path", "test_path", "annotation_path"):
                    relative_name(row[field])
                for field in ("reference_path", "annotation_path"):
                    original_name = SOURCE_PREFIX + relative_name(original[field])
                    if read(row[field]) != source.read(original_name):
                        raise ValueError(f"{condition}/{sid}: source {field} bytes differ")
                original_image = decode(source.read(SOURCE_PREFIX + relative_name(original["test_path"])))
                if condition == "shift3":
                    expected_image = np.zeros_like(original_image)
                    expected_image[dy:, dx:] = original_image[:-dy, :-dx]
                elif condition == "brightness80":
                    expected_image = np.clip(np.round(original_image.astype(np.float32) * factor), 0, 255).astype(np.uint8)
                else:
                    expected_image = original_image
                actual_image = decode(read(row["test_path"]))
                if not np.array_equal(actual_image, expected_image):
                    raise ValueError(f"{condition}/{sid}: transformed pixels differ")
                validate_record(by_id[sid], main, {"is_mock": False})
                boxes = [dict(box, bbox=[v + 3 for v in box["bbox"]]) for box in truth[sid]["boxes"]] if dx else truth[sid]["boxes"]
                if by_id[sid]["boxes"] != boxes:
                    raise ValueError(f"{condition}/{sid}: transformed GT differs")
            reports.append({"condition": condition, "n_images": 50,
                            "n_gt": sum(len(r["boxes"]) for r in records),
                            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                            "ground_truth_sha256": hashlib.sha256(gt_bytes).hexdigest(),
                            "condition_sha256": hashlib.sha256(meta_bytes).hexdigest(),
                            "pixel_comparison": "passed", "source_reference_annotation_bytes": "unchanged"})
    warnings = []
    if backslashes:
        warnings.append({"code": "windows_zip_member_names", "members": len(backslashes),
                         "owner": "Elif", "message": "Manifest paths are POSIX, but ZIP member names use backslashes; Python/Linux extraction does not create the expected POSIX directories. Repackage with '/' member names."})
    return {"status": "passed_with_warning" if warnings else "passed", "data_status": "passed",
            "hashes": {name + "_sha256": value[1] for name, value in files.items()},
            "official_test_pool": 500, "eligible": len(eligible), "excluded": len(excluded),
            "selected": 50, "selection_seed": 42, "selected_ids": selected, "roi": ROI,
            "conditions": reports, "warnings": warnings,
            "archive_modified": False, "inspection_lookup": "read-only normalized member names",
            "source_annotation_policy": "unchanged; scoring must use each condition's ground_truth.jsonl",
            "prediction_or_scoring_performed": False, "pending_outputs": ["K3-Closing", "yolo"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "manifest", "ground-truth", "source-archive", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("archive", "manifest", "ground-truth", "source-archive"):
        parser.add_argument("--" + name + "-sha256", required=True)
    args = vars(parser.parse_args())
    report_path = args.pop("report")
    if report_path.exists():
        parser.error("Report already exists")
    try:
        report = verify_package(**args)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(2, f"Robustness inputs rejected: {error}\n")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(report["status"])


if __name__ == "__main__":
    main()
