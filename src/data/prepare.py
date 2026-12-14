"""Audit DeepPCB and prepare the pilot, manifest and ground truth."""

import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from .audit_final import (
    CLASSES, DIMENSION, FULL_CLASS_MASK, PRD_VERSION, SCHEMA_VERSION,
    digest, image_duplicates, scan, summarize, write_audit, write_csv, write_json,
)
from .pilot import prepare_pilot, review_status

MANIFEST_FIELDS = (
    "sample_id", "group_id", "reference_path", "test_path", "annotation_path",
    "split", "width", "height",
)


def connected_units(samples, by_group):
    """Keep image duplicates together, merging whole groups when required."""
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    owners = {}
    for sample in samples:
        unit = sample.group_id if by_group else sample.sample_id
        for measure, hashes in (("file", sample.file_hashes), ("pixels", sample.pixel_hashes)):
            for checksum in hashes:
                key = (measure, checksum)
                previous = owners.setdefault(key, unit)
                parent[find(unit)] = find(previous)

    units = defaultdict(list)
    for sample in samples:
        unit = sample.group_id if by_group else sample.sample_id
        units[find(unit)].append(sample)
    return list(units.values())


def closest_partition(units, target):
    """Find the nearest validation size with every class on both sides."""
    states = {(0, 0, 0): 0}
    for index, samples in enumerate(units):
        mask = 0
        for sample in samples:
            mask |= sample.class_mask
        following = {}
        for (count, train, val), assignment in states.items():
            following.setdefault((count, train | mask, val), assignment)
            following.setdefault((count + len(samples), train, val | mask), assignment | (1 << index))
        states = following

    valid = [(abs(count - target), count, assignment)
             for (count, train, val), assignment in states.items()
             if train == val == FULL_CLASS_MASK]
    if not valid:
        return None
    bits = min(valid)[2]
    return {sample.sample_id for index, unit in enumerate(units) if bits & (1 << index)
            for sample in unit}


def partition(samples, report, config):
    test = [s for s in samples if s.original_split == "test"]
    excluded = defaultdict(set)
    for sample_id in report["cross_split_ids"]:
        excluded[sample_id].add("Same sample ID listed in official test")
    for measure, entries in report["duplicate_images"].items():
        for entry in entries:
            if any(row["split"] == "test" for row in entry["samples"]):
                for row in entry["samples"]:
                    if row["split"] == "trainval":
                        excluded[row["sample_id"]].add(f"Same image {measure} hash in official test")

    development = sorted((s for s in samples if s.original_split == "trainval"
                          and s.sample_id not in excluded), key=lambda s: s.sample_id)
    target = round(len(development) * config["validation_fraction"])
    val_ids = closest_partition(connected_units(development, by_group=True), target)
    policy = "group_preserving"
    warning = None
    if val_ids is None:
        policy = "seeded_sample_fallback"
        warning = ("No group-preserving partition contains all classes in train and val. "
                   "Shared directory groups can cause train/val leakage.")
        random.Random(config["seed"]).shuffle(development)
        val_ids = closest_partition(connected_units(development, by_group=False), target)
    if val_ids is None:
        raise ValueError("No partition can keep duplicate images together and retain all classes")

    assigned = [(s, "val" if s.sample_id in val_ids else "train") for s in development]
    assigned.sort(key=lambda entry: (entry[1], entry[0].sample_id))
    assigned.extend((s, "test") for s in test)
    final_duplicates = image_duplicates(assigned)
    for entries in final_duplicates.values():
        if any(len({s["split"] for s in e["samples"]}) > 1 for e in entries):
            raise ValueError("An identical image appears in multiple final splits")
    if len({s.sample_id for s, _ in assigned}) != len(assigned):
        raise ValueError("Sample IDs repeat in the final manifest")
    return assigned, {
        "split_policy": policy,
        "split_warning": warning,
        "target_validation_count": target,
        "excluded_development": {i: sorted(reasons) for i, reasons in sorted(excluded.items())},
    }


def write_dataset(directory, assigned, metadata, *, pilot=False, replace=True):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / ("pilot_manifest.csv" if pilot else "manifest.csv")
    gt = directory / ("pilot_gt.jsonl" if pilot else "ground_truth.jsonl")
    meta = directory / ("pilot_meta.json" if pilot else "dataset_meta.json")
    if not replace and any(path.exists() for path in (manifest, gt, meta)):
        raise FileExistsError(f"Frozen dataset files already exist in {directory}")

    rows = []
    gt_lines = []
    for sample, split in assigned:
        row = {key: getattr(sample, key) for key in MANIFEST_FIELDS[:5]}
        row.update(split=split, width=DIMENSION, height=DIMENSION)
        rows.append(row)
        gt_lines.append(json.dumps({
            "schema_version": SCHEMA_VERSION, "sample_id": sample.sample_id, "split": split,
            "width": DIMENSION, "height": DIMENSION, "is_mock": False,
            "boxes": [{"bbox": box[:4], "class_id": box[4] - 1} for box in sample.boxes],
        }, separators=(",", ":")) + "\n")

    write_csv(manifest, MANIFEST_FIELDS, rows)
    gt.write_text("".join(gt_lines), encoding="utf-8", newline="\n")
    write_json(directory / "classes.json", dict(enumerate(CLASSES)))
    metadata = dict(metadata, schema_version=SCHEMA_VERSION, prd_version=PRD_VERSION,
                    manifest_sha256=digest(manifest), ground_truth_sha256=digest(gt),
                    split_counts=dict(Counter(split for _, split in assigned)),
                    inspected_image_sha256={s.sample_id: s.file_hashes[1] for s, _ in assigned})
    write_json(meta, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true", help="Prepare reviewable candidate outputs")
    parser.add_argument("--root", type=Path, default=Path("data/raw/PCBData"))
    parser.add_argument("--archive", type=Path, default=Path("data/raw/DeepPCB.zip"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/data.json"))
    parser.add_argument("--cross-review", type=Path, default=Path("artifacts/classic/pilot_review.csv"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config_hash = digest(args.config)
    source_path = args.source or args.output / "source.json"
    args.output.mkdir(parents=True, exist_ok=True)

    samples, report = scan(args.root, args.archive, source_path, config)
    report["visual_review"] = {"status": "pending"}
    report["full_audit_complete"] = False
    write_audit(args.output, report)
    if not report["machine_checks_passed"]:
        parser.exit(1, f"Machine audit found errors. See {args.output / 'audit.json'}\n")

    assigned, split_policy = partition(samples, report, config)
    pilot, anchors = prepare_pilot(args.root, args.output, assigned)
    review = review_status(args.output, args.cross_review, pilot)
    review.update(selected=len(pilot), anchor_boxes=anchors)
    report["visual_review"] = review
    report["full_audit_complete"] = review["status"] == "passed"
    write_audit(args.output, report)
    base_meta = {
        "source_commit": report["source"]["source_commit"],
        "archive_sha256": report["source"]["archive_sha256_verified"],
        "config_sha256": config_hash,
        "visual_review": review,
        "audit_status": "passed" if report["full_audit_complete"] else "visual_review_pending",
    }
    write_dataset(args.output, pilot, dict(base_meta, status="pilot"), pilot=True)
    split_stats = {split: summarize(s for s, _ in values)
                   for split, values in groupby(assigned, key=lambda value: value[1])}
    groups = {split: set(stats["groups"]) for split, stats in split_stats.items()}
    metadata = dict(
        base_meta, **split_policy, seed=config["seed"], split_statistics=split_stats,
        official_test_list_sha256=report["splits"]["test"]["sha256"],
        official_test_expected=report["splits"]["test"]["expected"],
        official_test_used=split_stats["test"]["used"],
        official_trainval_test_group_overlap=report["cross_split_groups"],
        final_group_overlaps={f"{a}_{b}": sorted(groups[a] & groups[b])
                              for a, b in (("train", "val"), ("train", "test"), ("val", "test"))},
        audit_sha256=digest(args.output / "audit.json"),
    )

    if args.draft:
        destination = args.output / "candidate"
    elif report["full_audit_complete"]:
        destination = args.output
    else:
        parser.exit(1, "Visual review pending. Use --draft to generate candidate outputs.\n")
    result = write_dataset(destination, assigned,
                           dict(metadata, status="candidate" if args.draft else "frozen"),
                           replace=args.draft)
    print(f"{result['status']}: {result['split_counts']} in {destination}")


if __name__ == "__main__":
    main()
