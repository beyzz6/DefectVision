import hashlib
import json

import cv2
import numpy as np
import pytest
import yaml

from src.yolo.validate_dataset import validate_dataset


CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]


def create_package(tmp_path, pilot=False, image_size=(640, 640), train_val=False):
    root = tmp_path / ("yolo_pilot" if pilot else "yolo")
    splits = ("train", "val") if pilot or train_val else ("train", "val", "test")
    for split in splits:
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        stem = f"{split}_001"
        image = np.full((image_size[1], image_size[0], 3), 180, dtype=np.uint8)
        cv2.imwrite(str(root / "images" / split / f"{stem}.jpg"), image)
        (root / "labels" / split / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    data = {
        "train": "images/train",
        "val": "images/val",
        "names": CLASS_NAMES,
    }
    if "test" in splits:
        data["test"] = "images/test"
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")

    with (root / "id_map.csv").open("w", encoding="utf-8", newline="") as handle:
        handle.write("sample_id,stem,split\n")
        for split in splits:
            handle.write(f"{split}_id,{split}_001,{split}\n")
    manifest_path = root.parent / ("pilot_manifest.csv" if pilot else "manifest.csv")
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("sample_id,group_id,reference_path,test_path,annotation_path,split,width,height\n")
        for split in splits:
            handle.write(f"{split}_id,{split}_group,{split}_ref.jpg,{split}_001.jpg,{split}_001.txt,{split},640,640\n")

    manifest_sha = __import__("hashlib").sha256(manifest_path.read_bytes()).hexdigest()
    id_map_sha = __import__("hashlib").sha256((root / "id_map.csv").read_bytes()).hexdigest()
    split_counts = {split: 1 for split in splits}
    audit = {
        "status": "draft" if pilot else "frozen",
        "dataset": "pilot" if pilot else "full",
        "manifest_sha256": manifest_sha,
        "ground_truth_sha256": None,
        "split_counts": split_counts,
        "class_counts": {
            split: {
                "open": 1,
                "short": 0,
                "mousebite": 0,
                "spur": 0,
                "copper": 0,
                "pin-hole": 0,
            }
            for split in splits
        },
        "id_map_sha256": id_map_sha,
        "max_round_trip_error_px": 0.005,
        "round_trip_limit_px": 0.01,
        "visual_review": None,
        "training_allowed_by_data_audit": True,
    }
    if train_val:
        gt = tmp_path / "ground_truth.jsonl"
        gt.write_text("".join(
            json.dumps({"sample_id": f"{split}_id", "split": split, "width": 640, "height": 640,
                        "schema_version": "1.0", "is_mock": False,
                        "boxes": [{"class_id": 0, "bbox": [256, 256, 384, 384]}]}) + "\n"
            for split in splits
        ), encoding="utf-8")
        audit.update(
            dataset="yolo_train_val", source_manifest_sha256="a" * 64,
            source_ground_truth_sha256="b" * 64,
            ground_truth_sha256=hashlib.sha256(gt.read_bytes()).hexdigest(),
            visual_review={"status": "passed"},
        )
    (root / "export_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    return root


def issue_codes(report):
    return {issue.code for issue in report.issues}


@pytest.fixture
def train_val(tmp_path):
    return create_package(tmp_path, train_val=True)


def test_train_val_ready(train_val):
    report = validate_dataset(train_val, pilot=False)
    assert report.accepted and report.training_ready and not report.issues
    assert report.package_type == "full"
    assert report.image_counts == report.label_counts == {"train": 1, "val": 1, "test": 0}
    assert report.manifest_status == report.ground_truth_status == "available"
    assert not validate_dataset(train_val, pilot=True).accepted


@pytest.mark.parametrize("field,value,code,accepted", [
    ("manifest_sha256", None, "missing_manifest_hash", False),
    ("ground_truth_sha256", None, "missing_ground_truth_hash", False),
    ("manifest_sha256", "z" * 64, "invalid_manifest_hash", False),
    ("ground_truth_sha256", "abc", "invalid_ground_truth_hash", False),
    ("source_manifest_sha256", "g" * 64, "invalid_source_hash", False),
    ("source_ground_truth_sha256", None, "invalid_source_hash", False),
    ("manifest_sha256", "0" * 64, "audit_manifest_hash_mismatch", False),
    ("ground_truth_sha256", "0" * 64, "ground_truth_hash_mismatch", False),
    ("id_map_sha256", "0" * 64, "audit_id_map_hash_mismatch", False),
    ("visual_review", None, "visual_review_not_passed", True),
    ("visual_review", {"status": "pending"}, "visual_review_not_passed", True),
    ("training_allowed_by_data_audit", False, "training_not_allowed", True),
    ("status", "draft", "audit_not_frozen", False),
    ("split_counts.train", 2, "audit_split_count_mismatch", False),
    ("class_counts.val.open", 2, "audit_class_count_mismatch", False),
])
def test_train_val_audit(train_val, field, value, code, accepted):
    path = train_val / "export_audit.json"
    audit = json.loads(path.read_text())
    target = audit
    *parents, key = field.split(".")
    for parent in parents:
        target = target[parent]
    if value is None:
        del target[key]
    else:
        target[key] = value
    path.write_text(json.dumps(audit))
    report = validate_dataset(train_val)
    assert report.accepted is accepted and not report.training_ready
    assert code in issue_codes(report)


def test_source_hashes_cannot_replace_delivery_hashes(train_val):
    path = train_val / "export_audit.json"
    audit = json.loads(path.read_text())
    for key in ("manifest_sha256", "ground_truth_sha256"):
        audit["source_" + key] = audit.pop(key)
    path.write_text(json.dumps(audit))
    report = validate_dataset(train_val)
    assert not report.accepted and not report.training_ready
    assert {"missing_manifest_hash", "missing_ground_truth_hash"} <= issue_codes(report)


@pytest.mark.parametrize("name,content,code", [
    ("data.yaml", "test: images/test", "yolo_train_val_test_path"),
    ("images/test/x.jpg", "x", "yolo_train_val_test_images"),
    ("labels/test/x.txt", "", "yolo_train_val_test_images"),
    ("id_map.csv", "x,x,test", "yolo_train_val_test_id"),
    ("../manifest.csv", "x,g,r,x,a,test,640,640", "manifest_test_id"),
])
def test_train_val_rejects_test_data(train_val, name, content, code):
    path = train_val / name
    path.parent.mkdir(exist_ok=True)
    with path.open("a") as stream:
        stream.write(content + "\n")
    report = validate_dataset(train_val)
    assert not report.accepted and not report.training_ready
    assert code in issue_codes(report)


def test_valid_pilot(tmp_path):
    root = create_package(tmp_path, pilot=True)
    report = validate_dataset(root)
    assert report.accepted
    assert report.package_type == "pilot"


def test_valid_full(tmp_path):
    root = create_package(tmp_path)
    report = validate_dataset(root)
    assert report.accepted
    assert report.package_type == "full"


def test_broken_yaml(tmp_path):
    root = tmp_path / "yolo"
    root.mkdir()
    (root / "data.yaml").write_text("[broken", encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_data_yaml" in issue_codes(report)


def test_wrong_class_order(tmp_path):
    root = create_package(tmp_path)
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    data["names"] = list(reversed(CLASS_NAMES))
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_class_order" in issue_codes(report)


@pytest.mark.parametrize("count", [5, 7])
def test_wrong_class_count(tmp_path, count):
    root = create_package(tmp_path)
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    data["names"] = CLASS_NAMES[:count] if count < 6 else CLASS_NAMES + ["extra"]
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_class_count" in issue_codes(report)


def test_missing_image(tmp_path):
    root = create_package(tmp_path)
    (next((root / "images" / "train").glob("*"))).unlink()
    report = validate_dataset(root)
    assert "missing_image" in issue_codes(report)


def test_missing_label(tmp_path):
    root = create_package(tmp_path)
    (next((root / "labels" / "train").glob("*"))).unlink()
    report = validate_dataset(root)
    assert "missing_label" in issue_codes(report)


def test_valid_empty_label(tmp_path):
    root = create_package(tmp_path)
    (root / "labels" / "train" / "train_001.txt").write_text("", encoding="utf-8")
    audit_path = root / "export_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["class_counts"]["train"]["open"] = 0
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert report.accepted


def test_extra_label(tmp_path):
    root = create_package(tmp_path)
    (root / "labels" / "train" / "extra.txt").write_text("", encoding="utf-8")
    report = validate_dataset(root)
    assert "missing_image" in issue_codes(report)


def test_wrong_image_size(tmp_path):
    root = create_package(tmp_path, image_size=(32, 32))
    report = validate_dataset(root)
    assert "invalid_image_size" in issue_codes(report)


def test_broken_image(tmp_path):
    root = create_package(tmp_path)
    (root / "images" / "train" / "train_001.jpg").write_bytes(b"broken")
    report = validate_dataset(root)
    assert "invalid_image" in issue_codes(report)


@pytest.mark.parametrize("label", [
    "6 0.5 0.5 0.2 0.2",
    "0 1.2 0.5 0.2 0.2",
    "0 0.5 0.5 -0.1 0.2",
    "0 0.5 0.5 0.0 0.2",
    "0 0.5 0.5 0.2",
    "0 nan 0.5 0.2 0.2",
    "0 0.5 0.5 inf 0.2",
])
def test_invalid_annotations(tmp_path, label):
    root = create_package(tmp_path)
    (root / "labels" / "train" / "train_001.txt").write_text(label + "\n", encoding="utf-8")
    report = validate_dataset(root)
    assert not report.accepted


def test_duplicate_stem(tmp_path):
    root = create_package(tmp_path)
    image = root / "images" / "train" / "train_001.jpg"
    cv2.imwrite(str(root / "images" / "val" / "train_001.jpg"), cv2.imread(str(image)))
    (root / "labels" / "val" / "train_001.txt").write_text("", encoding="utf-8")
    report = validate_dataset(root)
    assert "duplicate_stem" in issue_codes(report)


def test_duplicate_id_map(tmp_path):
    root = create_package(tmp_path)
    with (root / "id_map.csv").open("a", encoding="utf-8") as handle:
        handle.write("train_id,other,train\n")
    report = validate_dataset(root)
    assert "duplicate_id_map_id" in issue_codes(report)


def test_missing_export_audit(tmp_path):
    root = create_package(tmp_path)
    (root / "export_audit.json").unlink()
    report = validate_dataset(root)
    assert "missing_export_audit" in issue_codes(report)


def test_pilot_test_directory_rejected(tmp_path):
    root = create_package(tmp_path, pilot=True)
    (root / "images" / "test").mkdir()
    (root / "data.yaml").write_text(yaml.safe_dump({
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }), encoding="utf-8")
    report = validate_dataset(root)
    assert "pilot_test_path" in issue_codes(report) or "pilot_test_images" in issue_codes(report)


def test_header_only_id_map_regression(tmp_path):
    root = create_package(tmp_path)
    (root / "id_map.csv").write_text("sample_id,stem,split\n", encoding="utf-8")
    report = validate_dataset(root)
    assert "empty_id_map" in issue_codes(report)


def test_yaml_train_test_path_regression(tmp_path):
    root = create_package(tmp_path)
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    data["train"] = "images/test"
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    report = validate_dataset(root)
    assert "wrong_split_directory" in issue_codes(report)


def test_names_1_through_6_regression(tmp_path):
    root = create_package(tmp_path)
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    data["names"] = {index: name for index, name in enumerate(CLASS_NAMES, start=1)}
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_names_index" in issue_codes(report)


def test_missing_id_map_stem_regression(tmp_path):
    root = create_package(tmp_path)
    text = (root / "id_map.csv").read_text(encoding="utf-8")
    (root / "id_map.csv").write_text(text.replace("train_001", "does_not_exist"), encoding="utf-8")
    report = validate_dataset(root)
    assert "missing_id_map_image" in issue_codes(report)


def test_manifest_id_set_completely_different(tmp_path):
    root = create_package(tmp_path)
    manifest = root.parent / "manifest.csv"
    manifest.write_text(
        "sample_id,group_id,reference_path,test_path,annotation_path,split,width,height\n"
        "other_id,other_group,other_temp.jpg,other_test.jpg,other.txt,train,640,640\n",
        encoding="utf-8",
    )
    report = validate_dataset(root)
    assert "extra_id_map_id" in issue_codes(report)
    assert "missing_id_map_id" in issue_codes(report)


def test_pilot_id_map_test_record_regression(tmp_path):
    root = create_package(tmp_path, pilot=True)
    with (root / "id_map.csv").open("a", encoding="utf-8") as handle:
        handle.write("test_id,test_001,test\n")
    report = validate_dataset(root)
    assert "pilot_test_id" in issue_codes(report)


def test_duplicate_jpg_png_stem_regression(tmp_path):
    root = create_package(tmp_path)
    image = root / "images" / "train" / "train_001.jpg"
    cv2.imwrite(str(root / "images" / "train" / "train_001.png"), cv2.imread(str(image)))
    report = validate_dataset(root)
    assert "duplicate_image_stem" in issue_codes(report)


def test_missing_and_extra_id_map_records(tmp_path):
    root = create_package(tmp_path)
    lines = (root / "id_map.csv").read_text(encoding="utf-8").splitlines()
    (root / "id_map.csv").write_text("\n".join(lines[:2] + [lines[-1].replace("test_id", "extra_id")]) + "\n", encoding="utf-8")
    report = validate_dataset(root)
    assert "missing_id_map_id" in issue_codes(report) or "extra_id_map_id" in issue_codes(report)


def test_wrong_split_id_map_assignment(tmp_path):
    root = create_package(tmp_path)
    text = (root / "id_map.csv").read_text(encoding="utf-8")
    (root / "id_map.csv").write_text(text.replace("train_id,train_001,train", "train_id,train_001,val"), encoding="utf-8")
    report = validate_dataset(root)
    assert "manifest_split_mismatch" in issue_codes(report) or "missing_id_map_image" in issue_codes(report)


def test_duplicate_manifest_id(tmp_path):
    root = create_package(tmp_path)
    manifest = root.parent / "manifest.csv"
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(text + "train_id,duplicate,ref.jpg,test.jpg,label.txt,train,640,640\n", encoding="utf-8")
    report = validate_dataset(root)
    assert "duplicate_manifest_id" in issue_codes(report)


def test_only_test_label_in_pilot(tmp_path):
    root = create_package(tmp_path, pilot=True)
    (root / "labels" / "test").mkdir(parents=True)
    (root / "labels" / "test" / "test_001.txt").write_text("", encoding="utf-8")
    report = validate_dataset(root)
    assert "pilot_test_images" in issue_codes(report) or "missing_split_directory" in issue_codes(report)


def test_wrong_nc(tmp_path):
    root = create_package(tmp_path)
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    data["nc"] = "6"
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_nc" in issue_codes(report)


def test_same_directory_split_paths(tmp_path):
    root = create_package(tmp_path)
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    data["val"] = "images/train"
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    report = validate_dataset(root)
    assert "wrong_split_directory" in issue_codes(report) or "duplicate_split_directory" in issue_codes(report)


def test_broken_export_audit(tmp_path):
    root = create_package(tmp_path)
    (root / "export_audit.json").write_text("{broken", encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_export_audit" in issue_codes(report)


def test_wrong_audit_dataset_type(tmp_path):
    root = create_package(tmp_path)
    audit = json.loads((root / "export_audit.json").read_text(encoding="utf-8"))
    audit["dataset"] = "pilot"
    (root / "export_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "audit_dataset_mismatch" in issue_codes(report)


def test_wrong_audit_id_map_hash(tmp_path):
    root = create_package(tmp_path)
    audit = json.loads((root / "export_audit.json").read_text(encoding="utf-8"))
    audit["id_map_sha256"] = "0" * 64
    (root / "export_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "audit_id_map_hash_mismatch" in issue_codes(report)


def test_wrong_audit_manifest_hash(tmp_path):
    root = create_package(tmp_path)
    audit = json.loads((root / "export_audit.json").read_text(encoding="utf-8"))
    audit["manifest_sha256"] = "0" * 64
    (root / "export_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "audit_manifest_hash_mismatch" in issue_codes(report)


def test_wrong_audit_split_counts(tmp_path):
    root = create_package(tmp_path)
    audit = json.loads((root / "export_audit.json").read_text(encoding="utf-8"))
    audit["split_counts"]["train"] = 999
    (root / "export_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "audit_split_count_mismatch" in issue_codes(report)


@pytest.mark.parametrize("round_trip", [-0.1, float("nan"), float("inf")])
def test_invalid_round_trip(tmp_path, round_trip):
    root = create_package(tmp_path)
    audit = json.loads((root / "export_audit.json").read_text(encoding="utf-8"))
    audit["max_round_trip_error_px"] = round_trip
    (root / "export_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_round_trip_error" in issue_codes(report)


def test_training_permission_false(tmp_path):
    root = create_package(tmp_path)
    audit = json.loads((root / "export_audit.json").read_text(encoding="utf-8"))
    audit["training_allowed_by_data_audit"] = False
    (root / "export_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "training_not_allowed" in issue_codes(report)
    assert report.training_ready is False


def test_manifest_not_found(tmp_path):
    root = create_package(tmp_path)
    (root.parent / "manifest.csv").unlink()
    report = validate_dataset(root)
    assert "external_manifest_unavailable" in issue_codes(report)


def test_round_trip_limit_exceeded(tmp_path):
    root = create_package(tmp_path)
    audit = json.loads((root / "export_audit.json").read_text(encoding="utf-8"))
    audit["max_round_trip_error_px"] = 0.02
    (root / "export_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "round_trip_limit_exceeded" in issue_codes(report)


def test_full_package_must_be_frozen(tmp_path):
    root = create_package(tmp_path)
    audit = json.loads((root / "export_audit.json").read_text(encoding="utf-8"))
    audit["status"] = "draft"
    (root / "export_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "audit_not_frozen" in issue_codes(report)
    assert report.training_ready is False


def test_full_training_ready_with_verified_manifest_and_gt(tmp_path):
    root = create_package(tmp_path)
    ground_truth = root.parent / "ground_truth.jsonl"
    ground_truth.write_text('{"schema_version":"1.0"}\n', encoding="utf-8")
    audit_path = root / "export_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["ground_truth_sha256"] = __import__("hashlib").sha256(ground_truth.read_bytes()).hexdigest()
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert report.accepted
    assert report.training_ready is True
    assert report.ground_truth_status == "available"


def test_missing_ground_truth(tmp_path):
    root = create_package(tmp_path)
    audit_path = root / "export_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["ground_truth_sha256"] = "0" * 64
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "ground_truth_unavailable" in issue_codes(report)
    assert report.training_ready is False


def test_ground_truth_hash_mismatch(tmp_path):
    root = create_package(tmp_path)
    ground_truth = root.parent / "ground_truth.jsonl"
    ground_truth.write_text("ground truth\n", encoding="utf-8")
    audit_path = root / "export_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["ground_truth_sha256"] = "0" * 64
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "ground_truth_hash_mismatch" in issue_codes(report)
    assert report.training_ready is False


def test_invalid_ground_truth_hash_format(tmp_path):
    root = create_package(tmp_path)
    ground_truth = root.parent / "ground_truth.jsonl"
    ground_truth.write_text("ground truth\n", encoding="utf-8")
    audit_path = root / "export_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["ground_truth_sha256"] = "g" * 64
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_ground_truth_hash" in issue_codes(report)
    assert report.training_ready is False


def test_valid_ground_truth_hash_with_wrong_content(tmp_path):
    root = create_package(tmp_path)
    ground_truth = root.parent / "ground_truth.jsonl"
    ground_truth.write_text("wrong\n", encoding="utf-8")
    audit_path = root / "export_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["ground_truth_sha256"] = "1" * 64
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_ground_truth_hash" not in issue_codes(report)
    assert "ground_truth_hash_mismatch" in issue_codes(report)
    assert report.training_ready is False


def test_pilot_ground_truth_auto_resolution(tmp_path):
    root = create_package(tmp_path, pilot=True)
    ground_truth = root.parent / "pilot_gt.jsonl"
    ground_truth.write_text("{}", encoding="utf-8")
    audit_path = root / "export_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["ground_truth_sha256"] = __import__("hashlib").sha256(ground_truth.read_bytes()).hexdigest()
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root, pilot=True)
    assert report.ground_truth_status == "available"
    assert report.training_ready is False


def test_explicit_ground_truth_path(tmp_path):
    root = create_package(tmp_path)
    ground_truth = tmp_path / "custom_gt.jsonl"
    ground_truth.write_text("{}", encoding="utf-8")
    audit_path = root / "export_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["ground_truth_sha256"] = __import__("hashlib").sha256(ground_truth.read_bytes()).hexdigest()
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    report = validate_dataset(root, ground_truth_path=ground_truth)
    assert report.ground_truth_status == "available"


@pytest.mark.parametrize("path_value", ["missing_root", "/outside/defectvision"])
def test_invalid_yaml_path(tmp_path, path_value):
    root = create_package(tmp_path)
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    data["path"] = path_value
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_data_path" in issue_codes(report) or "data_path_outside_package" in issue_codes(report)


def test_valid_relative_yaml_path(tmp_path):
    root = create_package(tmp_path)
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    data["path"] = "."
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_data_path" not in issue_codes(report)
    assert "wrong_split_directory" not in issue_codes(report)


def test_yaml_path_field_absent(tmp_path):
    root = create_package(tmp_path)
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    data.pop("path", None)
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    report = validate_dataset(root)
    assert "invalid_data_path" not in issue_codes(report)
