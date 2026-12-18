import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from src.yolo import delivery as d


@pytest.fixture
def payload(tmp_path):
    sid = "board/001"
    row = dict(sample_id=sid, split="val", width=32, height=32)
    gt = dict(row, boxes=[], schema_version="1.0", is_mock=False)
    prediction = dict(gt, method="yolo", condition="clean", status="ok", elapsed_ms=1.0)
    image = tmp_path / "original.jpg"
    preview = tmp_path / "examples/correct_01.png"
    preview.parent.mkdir()
    for path in (image, preview):
        assert cv2.imwrite(str(path), np.zeros((32, 32, 3), dtype=np.uint8))
    before = d.sha(image)
    selected = [dict(sample_id=sid, reason="correct", status="correct", file=preview.name)]
    source = dict(manifest_sha256="1" * 64, predictions_sha256="2" * 64, ground_truth_sha256="3" * 64,
                  validation_count=20, confidence=.5, model="yolo11n", evaluation_id=d.results.EVAL,
                  split="val", is_mock=False)
    result = d._payload({sid: dict(row, group_id="board", test_path=str(image))}, {sid: gt},
                        {sid: prediction}, {sid: image}, selected, source, tmp_path)
    assert d.sha(image) == before
    return result


def _archive(root, files, refresh=True):
    if refresh:
        if files["run_meta.json"] != b"{":
            meta = json.loads(files["run_meta.json"])
            for name in d.TABLES:
                meta[Path(name).stem + "_sha256"] = hashlib.sha256(files[name]).hexdigest()
            files["run_meta.json"] = json.dumps(meta).encode()
        files["sha256.json"] = json.dumps({
            k: hashlib.sha256(v).hexdigest() for k, v in files.items() if k != "sha256.json"
        }).encode()
    path = root / "demo.zip"
    with ZipFile(path, "x") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def test_independent_loader_and_empty_boxes(payload, tmp_path, monkeypatch):
    path = tmp_path / "portable.zip"
    d._write_demo(payload, path)
    digest = d.sha(path)
    with pytest.raises(FileExistsError):
        d._write_demo(payload, path)
    assert d.sha(path) == digest
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert b"images/01.jpg" in z.read("manifest.csv")
        assert not any(n.endswith(".pt") or "\\" in n or ":" in n for n in z.namelist())
    other = tmp_path / "independent"
    other.mkdir()
    monkeypatch.chdir(other)
    with d.TemporaryDirectory() as temp:
        archive = Path(temp) / "demo.zip"
        archive.write_bytes(path.read_bytes())
        result = d.verify_demo(archive, digest)
        assert result["selection"][0]["sample_id"] == "board/001"
        assert result["source"]["manifest_sha256"] != result["manifest_sha256"]
        assert result["split"] == "val" and not result["is_mock"]
        with pytest.raises(ValueError, match="SHA256"):
            d.verify_demo(archive, "0" * 64)


@pytest.mark.parametrize("issue", [
    "duplicate", "wrong_id", "failed", "mock", "empty_file", "jsonl", "json",
    "traversal", "train", "test", "mode", "source_hash", "confidence", "image_size",
])
def test_reject_invalid_records(payload, tmp_path, issue):
    name = "predictions.jsonl"
    if issue == "duplicate":
        payload[name] *= 2
    elif issue == "wrong_id":
        payload["ground_truth.jsonl"] = payload["ground_truth.jsonl"].replace(b"001", b"002")
    elif issue == "failed":
        payload[name] = json.dumps(dict(json.loads(payload[name]), status="error", elapsed_ms=None)).encode()
    elif issue == "mock":
        payload[name] = payload[name].replace(b"false", b"true")
    elif issue == "empty_file":
        payload[name] = b""
    elif issue == "jsonl":
        payload[name] = b"{"
    elif issue == "json":
        payload["run_meta.json"] = b"{"
    elif issue == "traversal":
        payload["manifest.csv"] = payload["manifest.csv"].replace(b"images/01.jpg", b"../original.jpg")
    elif issue in ("train", "test"):
        payload["manifest.csv"] = payload["manifest.csv"].replace(b"val", issue.encode())
    elif issue == "mode":
        payload["run_meta.json"] = payload["run_meta.json"].replace(b"false", b"true")
    elif issue == "source_hash":
        meta = json.loads(payload["run_meta.json"])
        meta["source"]["manifest_sha256"] = meta["manifest_sha256"]
        payload["run_meta.json"] = json.dumps(meta).encode()
    elif issue == "confidence":
        box = dict(class_id=0, bbox=[1, 1, 4, 4], confidence=.1)
        payload[name] = json.dumps(dict(json.loads(payload[name]), boxes=[box])).encode()
    elif issue == "image_size":
        payload["images/01.jpg"] = cv2.imencode(".jpg", np.zeros((4, 4), np.uint8))[1].tobytes()
    with pytest.raises(ValueError):
        d.verify_demo(_archive(tmp_path, payload))


def test_windows_separator_in_archive(payload, tmp_path):
    path = _archive(tmp_path, payload)
    path.write_bytes(path.read_bytes().replace(b"images/01.jpg", rb"images\01.jpg"))
    with pytest.raises(ValueError, match="Unsafe"):
        d.verify_demo(path)


@pytest.mark.parametrize("entry", ["../outside.jpg", "images/../../x", "weights/best.pt", "C:/x"])
def test_unsafe_zip(payload, tmp_path, entry):
    payload[entry] = b"invalid"
    with pytest.raises(ValueError, match="Unsafe"):
        d.verify_demo(_archive(tmp_path, payload))


@pytest.mark.parametrize("change", ["remove", "alter"])
def test_inventory_detects_tampering(payload, tmp_path, change):
    if change == "remove":
        payload.pop("images/01.jpg")
    else:
        payload["predictions.jsonl"] += b" "
    with pytest.raises(ValueError, match="inventory"):
        d.verify_demo(_archive(tmp_path, payload, refresh=False))


def test_selection_is_unique_and_rejects_non_validation():
    gt = {"a": dict(split="val", is_mock=False, boxes=[])}
    rows = [dict(sample_id="a", reason="fn")] * 2
    assert d.select_examples(rows, gt) == [rows[0]]
    for key, value in (("split", "train"), ("split", "test"), ("is_mock", True)):
        with pytest.raises(ValueError):
            d.select_examples(rows, {"a": dict(gt["a"], **{key: value})})


def test_environment_isolation_and_inventory(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "collect_environment", lambda: {"interpreter": "local", "torch_version": "cpu"})
    colab, local = d.environments({"torch": "gpu", "training_args": {"data": "/private"}})
    assert colab["torch"] == "gpu" and colab["torchvision"] is colab["pyyaml"] is None
    assert local["torch_version"] == "cpu" and "interpreter" not in local and "training_args" not in colab
    path = tmp_path / "weights.pt"
    assert d._entry(path, "checkpoint")["status"] == "missing"
    path.write_bytes(b"synthetic")
    assert d._entry(path, "checkpoint", "x")["status"] == "unverified"
    assert d._entry(path, "checkpoint", d.sha(path))["status"] == "verified"
    (tmp_path / "yolo_delivery_inventory_001.json").touch()
    with pytest.raises(FileExistsError):
        d.build(tmp_path)
