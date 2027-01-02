"""Export a matching DeepPCB manifest/GT pair as an Ultralytics dataset."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .audit_final import CLASSES, SCHEMA_VERSION, digest, relative_path, sha256_bytes, write_csv, write_json

MAX_ERROR_PX = 0.01


def to_yolo_label(box, width, height):
    class_id = box["class_id"]
    if type(class_id) is not int or not 0 <= class_id < len(CLASSES):
        raise ValueError(f"Invalid YOLO class ID: {class_id}")
    x1, y1, x2, y2 = box["bbox"]
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError(f"Invalid box coordinates: {box}")
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Box outside image or nonpositive: {box}")
    values = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
              (x2 - x1) / width, (y2 - y1) / height)
    label = f"{class_id} " + " ".join(f"{v:.8f}" for v in values)
    restored = decode_label(label, width, height)["bbox"]
    error = max(abs(a - b) for a, b in zip(restored, (x1, y1, x2, y2)))
    if error > MAX_ERROR_PX:
        raise ValueError(f"YOLO round-trip error {error} exceeds {MAX_ERROR_PX} px")
    return label, error


def decode_label(label, width, height):
    class_id, *values = label.split()
    cx, cy, w, h = map(float, values)
    if not (all(0 <= value <= 1 for value in (cx, cy, w, h)) and w > 0 and h > 0):
        raise ValueError(f"Invalid normalized label: {label}")
    return {"class_id": int(class_id),
            "bbox": [(cx - w / 2) * width, (cy - h / 2) * height,
                     (cx + w / 2) * width, (cy + h / 2) * height]}


def read_inputs(inputs, pilot):
    manifest = inputs / ("pilot_manifest.csv" if pilot else "manifest.csv")
    gt = inputs / ("pilot_gt.jsonl" if pilot else "ground_truth.jsonl")
    metadata = json.loads((inputs / ("pilot_meta.json" if pilot else "dataset_meta.json"))
                          .read_text(encoding="utf-8"))
    classes = json.loads((inputs / "classes.json").read_text(encoding="utf-8"))
    if classes != {str(i): name for i, name in enumerate(CLASSES)}:
        raise ValueError("classes.json does not match the PRD class mapping")
    if digest(manifest) != metadata["manifest_sha256"] or digest(gt) != metadata["ground_truth_sha256"]:
        raise ValueError("Manifest or GT hash does not match metadata")
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with gt.open(encoding="utf-8") as stream:
        ground_truth = [json.loads(line) for line in stream]
    by_id = {row["sample_id"]: row for row in ground_truth}
    manifest_ids = {row["sample_id"] for row in rows}
    if len(rows) != len(manifest_ids) or len(by_id) != len(ground_truth) or by_id.keys() != manifest_ids:
        raise ValueError("Manifest and GT must contain the same unique IDs")
    return rows, by_id, metadata


def sample_stem(sample_id):
    group, sample = relative_path(sample_id).parts
    if "__" in group or "__" in sample:
        raise ValueError(f"Ambiguous sample ID: {sample_id}")
    return f"{group}__{sample}"


def export(root, inputs, output, *, pilot=False, draft=False):
    rows, by_id, meta = read_inputs(inputs, pilot)
    if not (pilot or draft) and meta["status"] != "frozen":
        raise ValueError("A full final YOLO export requires a frozen dataset")
    splits = ("train", "val") if pilot else ("train", "val", "test")
    counts = Counter(row["split"] for row in rows)
    if set(counts) != set(splits) or dict(counts) != meta["split_counts"]:
        raise ValueError("YOLO split counts do not match the expected splits and metadata")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / output.name
        for split in splits:
            for kind in ("images", "labels"):
                (staging / kind / split).mkdir(parents=True)

        mapping, class_counts = [], {split: Counter() for split in splits}
        max_error = 0.0
        for row in rows:
            sample_id, split = row["sample_id"], row["split"]
            stem = sample_stem(sample_id)
            gt = by_id[sample_id]
            size = (int(row["width"]), int(row["height"]))
            if (min(size) <= 0 or gt["schema_version"] != SCHEMA_VERSION or gt["is_mock"] is not False
                    or (gt["width"], gt["height"]) != size or gt["split"] != split):
                raise ValueError(f"Incompatible manifest/GT record: {sample_id}")

            inspected = relative_path(row["test_path"])
            if inspected.suffix != ".jpg" or not inspected.name.endswith("_test.jpg"):
                raise ValueError(f"Expected inspected JPEG path for {sample_id}")
            content = (root / inspected).read_bytes()
            if sha256_bytes(content) != meta["inspected_image_sha256"][sample_id]:
                raise ValueError(f"Inspected image hash changed: {sample_id}")

            labels = []
            for box in gt["boxes"]:
                label, error = to_yolo_label(box, *size)
                labels.append(label + "\n")
                max_error = max(max_error, error)
                class_counts[split][box["class_id"]] += 1

            (staging / "images" / split / f"{stem}.jpg").write_bytes(content)
            (staging / "labels" / split / f"{stem}.txt").write_text(
                "".join(labels), encoding="ascii", newline="\n")
            mapping.append({"sample_id": sample_id, "stem": stem, "split": split})

        yaml = [f"{split}: images/{split}" for split in splits]
        yaml.extend([f"nc: {len(CLASSES)}", f"names: {json.dumps(CLASSES)}"])
        (staging / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8", newline="\n")
        write_csv(staging / "id_map.csv", ("sample_id", "stem", "split"), mapping)
        report = {
            "status": meta["status"],
            "dataset": "pilot" if pilot else "full",
            "manifest_sha256": meta["manifest_sha256"],
            "ground_truth_sha256": meta["ground_truth_sha256"],
            "split_counts": dict(counts),
            "class_counts": {split: {name: counter[i] for i, name in enumerate(CLASSES)}
                             for split, counter in class_counts.items()},
            "id_map_sha256": digest(staging / "id_map.csv"),
            "max_round_trip_error_px": max_error,
            "round_trip_limit_px": MAX_ERROR_PX,
            "visual_review": meta["visual_review"],
            "training_allowed_by_data_audit": meta["status"] == "frozen",
        }
        write_json(staging / "export_audit.json", report)
        if output.exists():
            original = {p.relative_to(output): digest(p) for p in output.rglob("*") if p.is_file()}
            generated = {p.relative_to(staging): digest(p) for p in staging.rglob("*") if p.is_file()}
            if original != generated:
                raise FileExistsError(f"Export differs from an existing directory: {output}")
        else:
            staging.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Use the 12 development samples only")
    mode.add_argument("--draft", action="store_true", help="Export a review candidate")
    parser.add_argument("--root", type=Path, default=Path("data/raw/PCBData"))
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inputs = args.inputs or Path("artifacts/data")
    if args.draft and args.inputs is None:
        inputs /= "candidate"
    output_name = "yolo_pilot" if args.pilot else "yolo_candidate" if args.draft else "yolo"
    output = args.output or Path("data/processed") / output_name
    print(export(args.root, inputs, output, pilot=args.pilot, draft=args.draft))


if __name__ == "__main__":
    main()
