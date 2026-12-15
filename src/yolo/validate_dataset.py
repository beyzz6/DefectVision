from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml


CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
MANIFEST_HEADERS = [
    "sample_id",
    "group_id",
    "reference_path",
    "test_path",
    "annotation_path",
    "split",
    "width",
    "height",
]


@dataclass(frozen=True)
class DatasetIssue:
    code: str
    message: str
    path: str | None = None
    sample_id: str | None = None
    line: int | None = None


@dataclass
class DatasetReport:
    accepted: bool
    training_ready: bool
    package_type: str
    root: str
    image_counts: dict[str, int]
    label_counts: dict[str, int]
    class_box_counts: dict[str, int]
    issues: list[DatasetIssue]
    audit_status: str | None = None
    training_allowed_by_data_audit: bool | None = None
    visual_review_status: str | None = None
    manifest_status: str = "unavailable"
    ground_truth_status: str = "unavailable"

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "training_ready": self.training_ready,
            "package_type": self.package_type,
            "root": self.root,
            "image_counts": self.image_counts,
            "label_counts": self.label_counts,
            "class_box_counts": self.class_box_counts,
            "issues": [asdict(issue) for issue in self.issues],
            "audit_status": self.audit_status,
            "training_allowed_by_data_audit": self.training_allowed_by_data_audit,
            "visual_review_status": self.visual_review_status,
            "manifest_status": self.manifest_status,
            "ground_truth_status": self.ground_truth_status,
        }


def add_issue(
    issues: list[DatasetIssue],
    code: str,
    message: str,
    path: Path | None = None,
    sample_id: str | None = None,
    line: int | None = None,
) -> None:
    issues.append(DatasetIssue(code, message, str(path) if path else None, sample_id, line))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_yaml(path: Path, issues: list[DatasetIssue]) -> dict[str, Any] | None:
    if not path.is_file():
        add_issue(issues, "missing_data_yaml", "data.yaml is missing", path)
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except (yaml.YAMLError, UnicodeDecodeError, OSError) as exc:
        add_issue(issues, "invalid_data_yaml", f"Cannot read data.yaml: {exc}", path)
        return None
    if not isinstance(data, dict):
        add_issue(issues, "invalid_data_yaml", "data.yaml root must be a mapping", path)
        return None
    return data


def validate_names(data: dict[str, Any], issues: list[DatasetIssue]) -> None:
    names = data.get("names")
    if isinstance(names, list):
        parsed_names = names
    elif isinstance(names, dict):
        indexes: dict[int, str] = {}
        for key, name in names.items():
            if isinstance(key, bool):
                add_issue(issues, "invalid_names_index", "Names indexes must be integer indexes")
                continue
            if isinstance(key, int):
                index = key
            elif isinstance(key, str) and key.isdigit():
                index = int(key)
            else:
                add_issue(issues, "invalid_names_index", f"Invalid names index: {key}")
                continue
            if index < 0 or index > 5:
                add_issue(issues, "invalid_names_index", f"Names index must be 0-5: {index}")
            if index in indexes:
                add_issue(issues, "duplicate_names_index", f"Duplicate names index: {index}")
            else:
                indexes[index] = str(name)
        if set(indexes) != set(range(6)):
            add_issue(issues, "invalid_names_index", "Names indexes must be exactly 0,1,2,3,4,5")
            return
        parsed_names = [indexes[index] for index in range(6)]
    else:
        add_issue(issues, "invalid_names", "names must be a list or indexed dictionary")
        return
    if len(parsed_names) != 6:
        add_issue(issues, "invalid_class_count", f"Expected 6 classes, found {len(parsed_names)}")
    if parsed_names != CLASS_NAMES:
        add_issue(issues, "invalid_class_order", f"Expected class order {CLASS_NAMES}, found {parsed_names}")


def required_splits(dataset: str) -> tuple[str, ...]:
    return SPLITS if dataset == "full" else ("train", "val")


def validate_data_yaml(root: Path, dataset: str, issues: list[DatasetIssue]) -> dict[str, Any] | None:
    data = read_yaml(root / "data.yaml", issues)
    if data is None:
        return None
    validate_names(data, issues)

    nc = data.get("nc")
    if "nc" in data:
        if isinstance(nc, bool) or not isinstance(nc, int) or nc != 6:
            add_issue(issues, "invalid_nc", "nc must be integer 6")

    data_root = root.resolve()
    if "path" in data:
        configured_root = data["path"]
        if not isinstance(configured_root, str) or not configured_root.strip():
            add_issue(issues, "invalid_data_path", "data.yaml path must be a non-empty string")
        else:
            raw_root = Path(configured_root)
            data_root = (raw_root if raw_root.is_absolute() else root / raw_root).resolve()
            try:
                data_root.relative_to(root.resolve())
            except ValueError:
                add_issue(issues, "data_path_outside_package", f"data.yaml path points outside package: {data_root}")
                data_root = root.resolve()
            if not data_root.is_dir():
                add_issue(issues, "invalid_data_path", f"Configured data root does not exist: {data_root}")
                data_root = root.resolve()

    configured: dict[str, Path] = {}
    for split in required_splits(dataset):
        value = data.get(split)
        if not isinstance(value, str) or not value.strip():
            add_issue(issues, "missing_split_path", f"Missing or invalid '{split}' path")
            continue
        raw = Path(value)
        resolved = (raw if raw.is_absolute() else data_root / raw).resolve()
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            add_issue(issues, "split_path_outside_package", f"{split} path points outside package: {resolved}")
            continue
        if not resolved.is_dir():
            add_issue(issues, "missing_split_directory", f"Configured {split} directory does not exist: {resolved}")
            continue
        configured[split] = resolved

    if dataset != "full" and "test" in data:
        add_issue(issues, f"{dataset}_test_path", "Package must not define a test split")

    for split, resolved in configured.items():
        expected = (root / "images" / split).resolve()
        if resolved != expected:
            add_issue(issues, "wrong_split_directory", f"{split} path must resolve to {expected}, found {resolved}")

    resolved_splits = list(configured.values())
    if len(set(resolved_splits)) != len(resolved_splits):
        add_issue(issues, "duplicate_split_directory", "Different splits point to the same directory")
    return data


def read_csv_rows(path: Path, issues: list[DatasetIssue], kind: str) -> tuple[list[str] | None, list[tuple[int, dict[str, str]]]]:
    if not path.is_file():
        add_issue(issues, f"missing_{kind}", f"{path.name} is missing", path)
        return None, []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = reader.fieldnames
            rows = [(line, row) for line, row in enumerate(reader, start=2)]
    except (csv.Error, UnicodeDecodeError, OSError) as exc:
        add_issue(issues, f"invalid_{kind}", f"Cannot read {path.name}: {exc}", path)
        return None, []
    if headers is None:
        add_issue(issues, f"invalid_{kind}_headers", f"{path.name} has no header", path)
        return None, []
    return headers, rows


def validate_id_map(root: Path, dataset: str, issues: list[DatasetIssue]) -> dict[str, tuple[str, str]]:
    path = root / "id_map.csv"
    headers, rows = read_csv_rows(path, issues, "id_map")
    if headers is None:
        return {}
    if headers != ["sample_id", "stem", "split"]:
        add_issue(issues, "invalid_id_map_headers", "id_map.csv headers must be sample_id,stem,split", path)
    if not rows:
        add_issue(issues, "empty_id_map", "id_map.csv contains no data rows", path)
        return {}

    ids: dict[str, tuple[str, str]] = {}
    stems: dict[tuple[str, str], str] = {}
    for line, row in rows:
        sample_id = (row.get("sample_id") or "").strip()
        stem = (row.get("stem") or "").strip()
        split = (row.get("split") or "").strip()
        if not sample_id or not stem or split not in SPLITS:
            add_issue(issues, "invalid_id_map_row", "Empty or invalid id_map row", path, sample_id or None, line)
            continue
        if dataset != "full" and split == "test":
            add_issue(issues, f"{dataset}_test_id", "Package id_map must not contain test records", path, sample_id, line)
        if sample_id in ids:
            add_issue(issues, "duplicate_id_map_id", f"Duplicate sample_id '{sample_id}'", path, sample_id, line)
            continue
        key = (split, stem)
        if key in stems:
            add_issue(issues, "duplicate_id_map_stem", f"Duplicate stem '{stem}' in split '{split}'", path, sample_id, line)
            continue
        if stem in {previous_stem for _, previous_stem in ids.values()}:
            add_issue(issues, "duplicate_id_map_stem", f"Stem '{stem}' appears more than once in the package", path, sample_id, line)
            continue
        ids[sample_id] = (stem, split)
        stems[key] = sample_id
    return ids


def metadata_dirs(root: Path) -> list[Path]:
    repo = Path(__file__).resolve().parents[2]
    if root.resolve().parent == repo / "data" / "processed":
        return [repo / "artifacts" / "data", root.parent]
    return [root.parent]


def validate_manifest(
    manifest: Path, issues: list[DatasetIssue]
) -> dict[str, tuple[str, str]] | None:
    if not manifest.is_file():
        add_issue(
            issues,
            "external_manifest_unavailable",
            f"{manifest.name} is not present; external manifest validation could not be performed",
            manifest,
        )
        return None
    headers, rows = read_csv_rows(manifest, issues, "manifest")
    if headers is None:
        return None
    if headers != MANIFEST_HEADERS:
        add_issue(issues, "invalid_manifest_headers", "Manifest headers do not match the PRD contract", manifest)
    if not rows:
        add_issue(issues, "empty_manifest", "Manifest contains no data rows", manifest)
        return {}

    manifest_rows: dict[str, tuple[str, str]] = {}
    for line, row in rows:
        sample_id = (row.get("sample_id") or "").strip()
        group_id = (row.get("group_id") or "").strip()
        split = (row.get("split") or "").strip()
        test_path = (row.get("test_path") or "").strip()
        if not sample_id or not group_id or not test_path or split not in SPLITS:
            add_issue(issues, "invalid_manifest_row", "Missing or invalid manifest row", manifest, sample_id or None, line)
            continue
        if sample_id in manifest_rows:
            add_issue(issues, "duplicate_manifest_id", f"Duplicate manifest sample_id '{sample_id}'", manifest, sample_id, line)
            continue
        manifest_rows[sample_id] = (split, test_path)
    return manifest_rows


def list_package_files(root: Path, split: str, issues: list[DatasetIssue]) -> tuple[list[Path], list[Path], dict[str, list[Path]]]:
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    if not image_dir.is_dir():
        add_issue(issues, "missing_split_directory", f"Missing image directory: {image_dir}", image_dir)
        images: list[Path] = []
    else:
        images = sorted(
            (path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: path.name.lower(),
        )
    if not label_dir.is_dir():
        add_issue(issues, "missing_split_directory", f"Missing label directory: {label_dir}", label_dir)
        labels: list[Path] = []
    else:
        labels = sorted(
            (path for path in label_dir.iterdir() if path.is_file() and path.suffix.lower() == ".txt"),
            key=lambda path: path.name.lower(),
        )
    return images, labels, {}


def validate_label(
    label_path: Path,
    stem: str,
    issues: list[DatasetIssue],
    class_counts: dict[str, int],
    split: str | None = None,
    split_class_counts: dict[str, dict[str, int]] | None = None,
) -> None:
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except (UnicodeDecodeError, OSError) as exc:
        add_issue(issues, "invalid_label", f"Cannot read label: {exc}", label_path, stem)
        return
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            add_issue(issues, "invalid_field_count", "YOLO label must contain exactly 5 fields", label_path, stem, line_number)
            continue
        try:
            class_id = int(fields[0])
        except ValueError:
            add_issue(issues, "invalid_class_id", "class_id must be an integer", label_path, stem, line_number)
            continue
        if class_id not in range(6):
            add_issue(issues, "invalid_class_id", "class_id must be in range 0-5", label_path, stem, line_number)
            continue
        try:
            cx, cy, box_width, box_height = (float(value) for value in fields[1:])
        except ValueError:
            add_issue(issues, "invalid_coordinate", "Coordinates must be numeric", label_path, stem, line_number)
            continue
        values = (cx, cy, box_width, box_height)
        if not all(math.isfinite(value) for value in values):
            add_issue(issues, "non_finite_coordinate", "Coordinates must be finite", label_path, stem, line_number)
            continue
        if not all(0.0 <= value <= 1.0 for value in values):
            add_issue(issues, "out_of_range_coordinate", "Normalized coordinates must be in [0,1]", label_path, stem, line_number)
        if box_width <= 0.0 or box_height <= 0.0:
            add_issue(issues, "invalid_box_size", "Box width and height must be positive", label_path, stem, line_number)
            continue
        epsilon = 1e-6
        x1, x2 = cx - box_width / 2.0, cx + box_width / 2.0
        y1, y2 = cy - box_height / 2.0, cy + box_height / 2.0
        if x1 < -epsilon or x2 > 1.0 + epsilon or y1 < -epsilon or y2 > 1.0 + epsilon:
            add_issue(issues, "box_out_of_bounds", "Box extends outside the normalized image", label_path, stem, line_number)
            continue
        class_counts[CLASS_NAMES[class_id]] += 1
        if split is not None and split_class_counts is not None:
            split_class_counts[split][CLASS_NAMES[class_id]] += 1


def validate_images_and_labels(
    root: Path,
    dataset: str,
    issues: list[DatasetIssue],
) -> tuple[
    dict[str, int],
    dict[str, int],
    dict[str, int],
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, dict[str, int]],
]:
    image_counts = {split: 0 for split in SPLITS}
    label_counts = {split: 0 for split in SPLITS}
    class_counts = {name: 0 for name in CLASS_NAMES}
    split_class_counts = {
        split: {name: 0 for name in CLASS_NAMES}
        for split in ("train", "val", "test")
    }
    image_stems: dict[str, set[str]] = {split: set() for split in SPLITS}
    label_stems: dict[str, set[str]] = {split: set() for split in SPLITS}
    all_image_stems: dict[str, str] = {}

    if dataset != "full":
        for test_dir in (root / "images" / "test", root / "labels" / "test"):
            if test_dir.exists():
                add_issue(issues, f"{dataset}_test_images", "Package contains test data", test_dir)

    for split in required_splits(dataset):
        images, labels, _ = list_package_files(root, split, issues)
        image_counts[split] = len(images)
        label_counts[split] = len(labels)

        images_by_stem: dict[str, Path] = {}
        for image_path in images:
            stem = image_path.stem
            if stem in images_by_stem:
                add_issue(
                    issues,
                    "duplicate_image_stem",
                    f"Multiple supported images share stem '{stem}' in split '{split}'",
                    image_path,
                    stem,
                )
                continue
            if stem in all_image_stems and all_image_stems[stem] != split:
                add_issue(
                    issues,
                    "duplicate_stem",
                    f"Stem '{stem}' appears in splits '{all_image_stems[stem]}' and '{split}'",
                    image_path,
                    stem,
                )
            else:
                all_image_stems[stem] = split
            images_by_stem[stem] = image_path
            image_stems[split].add(stem)

            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                add_issue(issues, "invalid_image", "Cannot decode image", image_path, stem)
            elif image.ndim not in (2, 3) or 0 in image.shape:
                add_issue(issues, "invalid_image", "Invalid image dimensions", image_path, stem)
            elif image.shape[:2] != (640, 640):
                add_issue(
                    issues,
                    "invalid_image_size",
                    f"Expected 640x640, found {image.shape[1]}x{image.shape[0]}",
                    image_path,
                    stem,
                )

        labels_by_stem: dict[str, Path] = {}
        for label_path in labels:
            stem = label_path.stem
            if stem in labels_by_stem:
                add_issue(issues, "duplicate_label_stem", f"Duplicate label stem '{stem}'", label_path, stem)
                continue
            labels_by_stem[stem] = label_path
            label_stems[split].add(stem)
            validate_label(label_path, stem, issues, class_counts, split, split_class_counts)

        for stem in sorted(set(images_by_stem) - set(labels_by_stem)):
            add_issue(issues, "missing_label", "Image has no matching label", images_by_stem[stem], stem)
        for stem in sorted(set(labels_by_stem) - set(images_by_stem)):
            add_issue(issues, "missing_image", "Label has no matching image", labels_by_stem[stem], stem)
    return image_counts, label_counts, class_counts, image_stems, label_stems, split_class_counts


def valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdefABCDEF" for char in value)


def read_export_audit(root: Path, issues: list[DatasetIssue]) -> dict[str, Any]:
    path = root / "export_audit.json"
    if not path.is_file():
        add_issue(issues, "missing_export_audit", "export_audit.json is missing", path)
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            audit = json.load(handle)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        add_issue(issues, "invalid_export_audit", f"Cannot read export_audit.json: {exc}", path)
        return {}
    if not isinstance(audit, dict) or not audit:
        add_issue(issues, "invalid_export_audit", "export_audit.json root must be a non-empty dictionary", path)
        return {}

    return audit


def validate_export_audit(
    root: Path,
    audit: dict[str, Any],
    dataset: str,
    issues: list[DatasetIssue],
    manifest_path: Path | None,
    ground_truth_path: Path | None,
    image_counts: dict[str, int],
    class_counts: dict[str, int],
    split_class_counts: dict[str, dict[str, int]],
) -> tuple[bool, str | None, bool | None, str | None, str, str]:
    path = root / "export_audit.json"
    if not audit:
        return False, None, None, None, "unavailable", "unavailable"

    pilot = dataset == "pilot"
    train_val = dataset == "yolo_train_val"
    if train_val:
        for field in ("source_manifest_sha256", "source_ground_truth_sha256"):
            if not valid_sha256(audit.get(field)):
                add_issue(issues, "invalid_source_hash", f"Invalid SHA256 for {field}", path)

    status = audit.get("status")
    training_allowed = audit.get("training_allowed_by_data_audit")
    visual_review = audit.get("visual_review")
    visual_status = visual_review.get("status") if isinstance(visual_review, dict) else None
    if train_val and visual_status != "passed":
        add_issue(issues, "visual_review_not_passed", "Visual review must be passed", path)
    if training_allowed is not True:
        add_issue(issues, "training_not_allowed", "training_allowed_by_data_audit is not true", path)
    if not pilot and status != "frozen":
        add_issue(issues, "audit_not_frozen", "Full package audit status must be 'frozen'", path)

    id_map_path = root / "id_map.csv"
    if id_map_path.is_file():
        actual = sha256_file(id_map_path)
        expected = audit.get("id_map_sha256")
        if not valid_sha256(expected):
            add_issue(issues, "invalid_audit_hash", "id_map_sha256 must be 64 hexadecimal characters", path)
        elif actual.lower() != expected.lower():
            add_issue(issues, "audit_id_map_hash_mismatch", "id_map_sha256 does not match id_map.csv", path)

    manifest_status = "unavailable"
    if train_val and "manifest_sha256" not in audit:
        add_issue(issues, "missing_manifest_hash", "Missing manifest_sha256", path)
    elif train_val or manifest_path is not None:
        expected = audit.get("manifest_sha256")
        if not valid_sha256(expected):
            add_issue(issues, "invalid_manifest_hash", "manifest_sha256 must be 64 hexadecimal characters", path)
        elif manifest_path is not None:
            actual = sha256_file(manifest_path)
            if actual.lower() != expected.lower():
                add_issue(issues, "audit_manifest_hash_mismatch", "manifest_sha256 does not match manifest", path)
            else:
                manifest_status = "available"

    split_counts = audit.get("split_counts")
    if train_val and isinstance(split_counts, dict) and set(split_counts) != set(required_splits(dataset)):
        add_issue(issues, "invalid_audit_split_counts", "Expected train and val counts", path)
    if isinstance(split_counts, dict):
        for split in required_splits(dataset):
            count = split_counts.get(split)
            if (train_val and type(count) is not int) or count != image_counts.get(split):
                add_issue(issues, "audit_split_count_mismatch", f"Audit split count differs for '{split}'", path)
    else:
        add_issue(issues, "invalid_audit_split_counts", "split_counts must be a dictionary", path)

    audit_classes = audit.get("class_counts")
    if isinstance(audit_classes, dict):
        if train_val and set(audit_classes) != set(required_splits(dataset)):
            add_issue(issues, "invalid_audit_class_counts", "Expected per-split train and val counts", path)
        if set(audit_classes) & set(SPLITS):
            for split in required_splits(dataset):
                split_counts = audit_classes.get(split)
                if not isinstance(split_counts, dict):
                    add_issue(issues, "invalid_audit_class_counts", f"Audit class_counts.{split} must be a dictionary", path)
                    continue
                if train_val and set(split_counts) != set(CLASS_NAMES):
                    add_issue(issues, "invalid_audit_class_counts", f"Unexpected classes for {split}", path)
                for name in CLASS_NAMES:
                    count = split_counts.get(name)
                    if (train_val and type(count) is not int) or count != split_class_counts[split].get(name):
                        add_issue(
                            issues,
                            "audit_class_count_mismatch",
                            f"Audit class count differs for '{split}.{name}'",
                            path,
                        )
        else:
            for name in CLASS_NAMES:
                if audit_classes.get(name) != class_counts.get(name):
                    add_issue(issues, "audit_class_count_mismatch", f"Audit class count differs for '{name}'", path)
    else:
        add_issue(issues, "invalid_audit_class_counts", "class_counts must be a dictionary", path)

    round_trip = audit.get("max_round_trip_error_px")
    limit = audit.get("round_trip_limit_px")
    if isinstance(round_trip, bool) or not isinstance(round_trip, (int, float)) or not math.isfinite(float(round_trip)):
        add_issue(issues, "invalid_round_trip_error", "max_round_trip_error_px must be a finite number", path)
    elif float(round_trip) < 0:
        add_issue(issues, "invalid_round_trip_error", "max_round_trip_error_px must not be negative", path)
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(float(limit)):
        add_issue(issues, "invalid_round_trip_limit", "round_trip_limit_px must be a finite number", path)
    elif isinstance(round_trip, (int, float)) and float(round_trip) > float(limit):
        add_issue(issues, "round_trip_limit_exceeded", "Round-trip error exceeds the audit limit", path)
    elif isinstance(round_trip, (int, float)) and float(round_trip) > 0.01:
        add_issue(issues, "round_trip_limit_exceeded", "Round-trip error exceeds 0.01 px", path)

    ground_truth_status = "unavailable"
    expected_ground_truth_hash = audit.get("ground_truth_sha256")
    if train_val and "ground_truth_sha256" not in audit:
        add_issue(issues, "missing_ground_truth_hash", "Missing ground_truth_sha256", path)
    elif (train_val or ground_truth_path is not None) and not valid_sha256(expected_ground_truth_hash):
        add_issue(issues, "invalid_ground_truth_hash", "ground_truth_sha256 must be 64 hexadecimal characters", path)
    elif ground_truth_path is None or not ground_truth_path.is_file():
        add_issue(
            issues,
            "ground_truth_unavailable",
            f"{'Pilot' if pilot else 'Full'} ground truth file is not present; ground_truth_sha256 could not be verified",
            ground_truth_path,
        )
    else:
        try:
            actual_ground_truth_hash = sha256_file(ground_truth_path)
        except OSError as exc:
            add_issue(
                issues,
                "ground_truth_unreadable",
                f"Cannot read ground truth file: {exc}",
                ground_truth_path,
            )
        else:
            if actual_ground_truth_hash.lower() != expected_ground_truth_hash.lower():
                add_issue(
                    issues,
                    "ground_truth_hash_mismatch",
                    "ground_truth_sha256 does not match the ground truth file",
                    ground_truth_path,
                )
            else:
                ground_truth_status = "available"
    return (
        status == "frozen" and training_allowed is True,
        status if isinstance(status, str) else None,
        training_allowed if isinstance(training_allowed, bool) else None,
        visual_status,
        ground_truth_status,
        manifest_status,
    )


def resolve_ground_truth(
    package_root: Path,
    pilot: bool,
    manifest_path: Path | None,
    ground_truth_path: str | Path | None,
) -> tuple[Path | None, str]:
    if ground_truth_path is not None:
        candidate = Path(ground_truth_path)
        return (candidate if candidate.is_file() else None), "available" if candidate.is_file() else "unavailable"
    search_dirs: list[Path] = []
    if manifest_path is not None:
        search_dirs.append(manifest_path.parent)
    search_dirs.extend(metadata_dirs(package_root))
    filename = "pilot_gt.jsonl" if pilot else "ground_truth.jsonl"
    for directory in search_dirs:
        candidate = directory / filename
        if candidate.is_file():
            return candidate, "available"
    return None, "unavailable"


def validate_dataset(
    root: str | Path,
    pilot: bool | None = None,
    manifest_path: str | Path | None = None,
    ground_truth_path: str | Path | None = None,
) -> DatasetReport:
    package_root = Path(root)
    if pilot is None:
        pilot = package_root.name == "yolo_pilot"
    issues: list[DatasetIssue] = []
    if not package_root.is_dir():
        add_issue(issues, "missing_package", f"Dataset package directory does not exist: {package_root}", package_root)
        return DatasetReport(False, False, "pilot" if pilot else "full", str(package_root), {}, {}, {}, issues)

    audit = read_export_audit(package_root, issues)
    dataset = "pilot" if pilot else "full"
    if not pilot and audit.get("dataset") == "yolo_train_val":
        dataset = "yolo_train_val"
    if audit and audit.get("dataset") != dataset:
        add_issue(issues, "audit_dataset_mismatch", f"Expected dataset '{dataset}'", package_root / "export_audit.json")

    validate_data_yaml(package_root, dataset, issues)
    id_map = validate_id_map(package_root, dataset, issues)
    if manifest_path is None:
        filename = "pilot_manifest.csv" if pilot else "manifest.csv"
        candidates = [directory / filename for directory in metadata_dirs(package_root)]
        resolved_manifest = next((p for p in candidates if p.is_file()), candidates[0])
    else:
        resolved_manifest = Path(manifest_path)
    manifest = validate_manifest(resolved_manifest, issues)
    image_counts, label_counts, class_counts, image_stems, label_stems, split_class_counts = validate_images_and_labels(
        package_root, dataset, issues
    )

    if manifest is not None:
        if dataset == "yolo_train_val" and any(split == "test" for split, _ in manifest.values()):
            add_issue(issues, "manifest_test_id", "Training manifest contains test records")
        manifest_ids = set(manifest)
        id_map_ids = set(id_map)
        for sample_id in sorted(id_map_ids - manifest_ids):
            add_issue(issues, "extra_id_map_id", "id_map ID is missing from manifest", sample_id=sample_id)
        for sample_id in sorted(manifest_ids - id_map_ids):
            add_issue(issues, "missing_id_map_id", "Manifest ID is missing from id_map", sample_id=sample_id)
        for sample_id in sorted(manifest_ids & id_map_ids):
            manifest_split = manifest[sample_id][0]
            id_map_split = id_map[sample_id][1]
            if manifest_split != id_map_split:
                add_issue(
                    issues,
                    "manifest_split_mismatch",
                    f"Manifest split '{manifest_split}' differs from id_map split '{id_map_split}'",
                    sample_id=sample_id,
                )
        manifest_split_counts = {split: 0 for split in SPLITS}
        for split, _ in manifest.values():
            manifest_split_counts[split] += 1
        for split in required_splits(dataset):
            if manifest_split_counts[split] != image_counts[split]:
                add_issue(
                    issues,
                    "manifest_split_count_mismatch",
                    f"Manifest count differs from package count for split '{split}'",
                )

    for split in required_splits(dataset):
        if split not in image_stems or not image_stems[split]:
            add_issue(issues, "empty_split", f"Split '{split}' has no images")
        if image_counts[split] != label_counts[split]:
            add_issue(issues, "split_image_label_count_mismatch", f"Split '{split}' image and label counts differ")

        for stem in sorted(image_stems[split] - set()):
            matching = [sample_id for sample_id, (id_stem, id_split) in id_map.items() if id_stem == stem and id_split == split]
            if len(matching) == 0:
                add_issue(issues, "missing_id_map_record", f"No id_map record for image stem '{stem}'", sample_id=stem)
            elif len(matching) > 1:
                add_issue(issues, "duplicate_id_map_record", f"Multiple id_map records for stem '{stem}'", sample_id=stem)
        for stem in sorted(set().union(*[set([item[0]]) for item in id_map.values()]) if id_map else set()):
            matching_split = {id_split for id_stem, id_split in id_map.values() if id_stem == stem}
            if stem not in image_stems[split] and stem not in label_stems[split] and split in matching_split:
                add_issue(issues, "missing_split_file", f"id_map stem '{stem}' is missing from split '{split}'", sample_id=stem)

    for sample_id, (stem, split) in id_map.items():
        if stem not in image_stems[split]:
            add_issue(issues, "missing_id_map_image", f"id_map stem '{stem}' has no image", sample_id=sample_id)
        if stem not in label_stems[split]:
            add_issue(issues, "missing_id_map_label", f"id_map stem '{stem}' has no label", sample_id=sample_id)

    resolved_ground_truth, ground_truth_hint = resolve_ground_truth(
        package_root,
        bool(pilot),
        resolved_manifest if resolved_manifest and resolved_manifest.is_file() else None,
        ground_truth_path,
    )
    audit_training_ready, audit_status, audit_training_allowed, visual_status, verified_ground_truth, manifest_status = validate_export_audit(
        package_root,
        audit,
        dataset,
        issues,
        resolved_manifest if resolved_manifest and resolved_manifest.is_file() else None,
        resolved_ground_truth,
        image_counts,
        class_counts,
        split_class_counts,
    )
    excluded_from_acceptance = {
        "external_manifest_unavailable",
        "training_not_allowed",
        "visual_review_not_passed",
        "ground_truth_unavailable",
    }
    structural_issues = [issue for issue in issues if issue.code not in excluded_from_acceptance]
    ground_truth_status = verified_ground_truth
    training_ready = (
        not structural_issues
        and audit_training_ready
        and not pilot
        and (dataset != "yolo_train_val" or visual_status == "passed")
        and manifest_status == "available"
        and ground_truth_status == "available"
    )
    return DatasetReport(
        accepted=not structural_issues,
        training_ready=training_ready,
        package_type="pilot" if pilot else "full",
        root=str(package_root),
        image_counts=image_counts,
        label_counts=label_counts,
        class_box_counts=class_counts,
        issues=issues,
        audit_status=audit_status,
        training_allowed_by_data_audit=audit_training_allowed,
        visual_review_status=visual_status,
        manifest_status=manifest_status,
        ground_truth_status=ground_truth_status,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a YOLO DeepPCB data package")
    parser.add_argument("package", nargs="?", help="YOLO package directory")
    parser.add_argument("--pilot", action="store_true", help="Validate as a pilot package")
    parser.add_argument("--full", action="store_true", help="Validate as a full package")
    parser.add_argument("--manifest", help="Optional manifest CSV path")
    parser.add_argument("--ground-truth", help="Optional ground truth JSONL path")
    args = parser.parse_args()
    if args.package is None:
        parser.print_help()
        return 0
    if args.pilot and args.full:
        parser.error("--pilot and --full cannot be used together")
    pilot = True if args.pilot else False if args.full else None
    report = validate_dataset(
        args.package,
        pilot=pilot,
        manifest_path=args.manifest,
        ground_truth_path=args.ground_truth,
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
