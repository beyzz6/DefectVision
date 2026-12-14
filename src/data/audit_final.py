"""Verify the archived DeepPCB snapshot and inventory its original splits."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from statistics import median
from zipfile import ZipFile

import cv2
import numpy as np

from .audit import read_boxes
from .audit_duplicates import repeated_groups, sha256_bytes

CLASSES = ("open", "short", "mousebite", "spur", "copper", "pin-hole")
DIMENSION = 640
EXPECTED = {"trainval": 1000, "test": 500}
PAPER_COUNTS = {
    "trainval": (1149, 924, 1258, 1047, 927, 927),
    "test": (553, 393, 490, 398, 394, 393),
}
PRD_VERSION = "1.2"
SCHEMA_VERSION = "1.0"
FULL_CLASS_MASK = (1 << len(CLASSES)) - 1


@dataclass(frozen=True)
class Sample:
    sample_id: str
    group_id: str
    reference_path: str
    test_path: str
    annotation_path: str
    original_split: str
    boxes: tuple
    file_hashes: tuple
    pixel_hashes: tuple

    @property
    def class_mask(self):
        return sum(1 << (c - 1) for c in {box[4] for box in self.boxes})


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def relative_path(value):
    path = PurePosixPath(value)
    if (not path.parts or path.is_absolute() or ".." in path.parts
            or path.as_posix() != value or "\\" in value or ":" in value):
        raise ValueError(f"Invalid relative POSIX path: {value}")
    return path


def parse_record(line):
    image_value, label_value = line.split()
    base, label = relative_path(image_value), relative_path(label_value)
    if (len(base.parts) < 2 or len(label.parts) < 2
            or base.suffix != ".jpg" or label.suffix != ".txt"
            or base.parts[0] != label.parts[0] or base.stem != label.stem):
        raise ValueError(f"Image and label paths do not identify the same sample: {line}")
    return base, label


def decode(content, flags=cv2.IMREAD_UNCHANGED):
    image = cv2.imdecode(np.frombuffer(content, np.uint8), flags) if content else None
    if image is None or image.shape[:2] != (DIMENSION, DIMENSION):
        raise ValueError("Expected a readable 640x640 image")
    return image


def image_hash(path, content):
    try:
        image = decode(content)
    except (ValueError, cv2.error) as error:
        raise ValueError(f"{path}: {error}") from error
    header = f"{image.shape}|{image.dtype}|".encode("ascii")
    return sha256_bytes(content), sha256_bytes(header + image.tobytes())


def verified_bytes(root, archive, prefix, relative):
    local = (root / relative).read_bytes()
    if local != archive.read(f"{prefix}/{relative}"):
        raise ValueError(f"Local file differs from the archive: {relative}")
    return local


def scan(root, archive_path, source_path, config):
    source = json.loads(source_path.read_text(encoding="utf-8-sig"))
    for field, expected in config["source"].items():
        if source[field] != expected:
            raise ValueError(f"Source metadata {field} differs from configs/data.json")
    if not source.get("downloaded_at_utc"):
        raise ValueError("Source metadata is missing the download timestamp")
    actual_hash = digest(archive_path)
    if actual_hash != source["archive_sha256"]:
        raise ValueError(f"Archive SHA256 mismatch: {archive_path}")

    prefix = f"DeepPCB-{source['source_commit']}/PCBData"
    source.update(
        archive_sha256_verified=actual_hash,
        source_json_sha256=digest(source_path),
        extracted_files_checked_against_archive=True,
    )
    errors, samples, lists = [], [], {}
    with ZipFile(archive_path) as archive:
        for split, expected in EXPECTED.items():
            try:
                content = verified_bytes(root, archive, prefix, f"{split}.txt")
                lines = content.decode("utf-8-sig").splitlines()
            except (OSError, ValueError, KeyError) as error:
                errors.append({"split": split, "reason": str(error)})
                lines, content = [], None

            ids = []
            lists[split] = {
                "expected": expected, "listed": len(lines), "ids": ids,
                "sha256": sha256_bytes(content) if content is not None else None,
            }
            if len(lines) != expected:
                errors.append({"split": split, "reason": f"Expected {expected} rows, found {len(lines)}"})
            for number, line in enumerate(lines, 1):
                sample_id = None
                try:
                    base, label = parse_record(line)
                    group = base.parts[0]
                    sample_id = f"{group}/{base.stem}"
                    ids.append(sample_id)
                    reference, inspected = [base.with_name(base.stem + suffix).as_posix()
                                            for suffix in ("_temp.jpg", "_test.jpg")]
                    hashes = [image_hash(path, verified_bytes(root, archive, prefix, path))
                              for path in (reference, inspected)]
                    verified_bytes(root, archive, prefix, label.as_posix())
                    boxes = tuple(read_boxes(root / label))
                    files, pixels = map(tuple, zip(*hashes))
                    samples.append(Sample(sample_id, group, reference, inspected,
                                          label.as_posix(), split, boxes, files, pixels))
                except (OSError, ValueError, KeyError) as error:
                    errors.append({"split": split, "line_number": number, "sample_id": sample_id,
                                   "record": line, "reason": str(error)})

    report = {
        "prd_version": PRD_VERSION,
        "source": source,
        "coordinate_policy": "Half-open xyxy pixel edges, without +1. The source README "
                             "describes the corners without specifying endpoint inclusivity.",
        "paper_comparison_note": "Figure 2 values are reported comparisons. Counts are "
                                 "from the pinned archive; annotation coordinates and classes are unchanged.",
        "group_policy": "Directory group; physical board identity is unverified.",
        "area_bands_px2": {"small": "<1024", "medium": "[1024,9216)", "large": ">=9216"},
        "splits": {},
        "errors": errors,
    }
    for split, info in lists.items():
        counts = Counter(info.pop("ids"))
        repeated = {key: n for key, n in counts.items() if n > 1}
        info.update(unique_ids=len(counts), duplicate_ids=repeated)
        for sample_id, n in repeated.items():
            errors.append({"split": split, "sample_id": sample_id, "reason": f"ID listed {n} times"})
        stats = summarize(s for s in samples if s.original_split == split)
        info.update(stats)
        paper = dict(zip(CLASSES, PAPER_COUNTS[split]))
        info["paper_counts_figure_2"] = paper
        info["count_delta_observed_minus_paper"] = {
            name: stats["class_counts"][name] - paper[name] for name in CLASSES
        }
        info["paper_total"] = sum(paper.values())
        info["total_delta_observed_minus_paper"] = stats["boxes"] - info["paper_total"]
        report["splits"][split] = info

    grouped = {split: {s.group_id for s in samples if s.original_split == split} for split in EXPECTED}
    ids = {split: {s.sample_id for s in samples if s.original_split == split} for split in EXPECTED}
    report["cross_split_groups"] = sorted(grouped["trainval"] & grouped["test"])
    report["cross_split_ids"] = sorted(ids["trainval"] & ids["test"])
    report["duplicate_images"] = image_duplicates((s, s.original_split) for s in samples)
    report["machine_checks_passed"] = not errors
    return samples, report


def image_duplicates(assignments):
    indexes = {"file": defaultdict(list), "pixels": defaultdict(list)}
    for sample, split in assignments:
        for measure, values in (("file", sample.file_hashes), ("pixels", sample.pixel_hashes)):
            for kind, value in zip(("reference", "inspected"), values):
                indexes[measure][value].append(
                    {"sample_id": sample.sample_id, "split": split, "role": kind})
    return {
        name: [entry for entry in repeated_groups(index)
               if len({(s["sample_id"], s["split"]) for s in entry["samples"]}) > 1]
        for name, index in indexes.items()
    }


def summarize(samples):
    samples = list(samples)
    widths = [b[2] - b[0] for s in samples for b in s.boxes]
    heights = [b[3] - b[1] for s in samples for b in s.boxes]
    areas = [w * h for w, h in zip(widths, heights)]
    count = Counter(b[4] for s in samples for b in s.boxes)
    bands = Counter("small" if a < 1024 else "medium" if a < 9216 else "large" for a in areas)

    def describe(values):
        return dict(min=min(values), median=median(values), max=max(values)) if values else None

    return {
        "used": len(samples), "groups": sorted({s.group_id for s in samples}),
        "boxes": len(areas),
        "class_counts": {name: count[i] for i, name in enumerate(CLASSES, 1)},
        "box_width_px": describe(widths), "box_height_px": describe(heights),
        "box_area_px2": describe(areas),
        "size_bands": {key: bands[key] for key in ("small", "medium", "large")},
    }


def write_audit(directory, report):
    write_json(directory / "audit.json", report)
    rows = []
    for split, info in report["splits"].items():
        row = {"split": split}
        for field in ("expected", "listed", "unique_ids", "used", "boxes",
                      "paper_total", "total_delta_observed_minus_paper"):
            row[field] = info[field]
        row.update(info["class_counts"])
        row.update({f"boxes_{size}": n for size, n in info["size_bands"].items()})
        for field in ("box_width_px", "box_height_px", "box_area_px2"):
            for stat in ("min", "median", "max"):
                row[f"{field}_{stat}"] = (info[field] or {}).get(stat)
        rows.append(row)
    write_csv(directory / "audit_summary.csv", list(rows[0]), rows)
