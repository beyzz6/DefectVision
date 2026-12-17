import csv
import hashlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

from src.evaluation.evaluate import CLASSES
from src.yolo import benchmark as bench
from src.yolo import inference, run, smoke
from src.yolo.config import load_config
from src.yolo.metadata import write_model_meta
from src.yolo.weights import calculate_sha256


@pytest.fixture
def case(tmp_path):
    root = tmp_path / "synthetic"
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
    (root / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames: " + json.dumps(CLASSES)
    )
    manifest = tmp_path / "manifest.csv"
    mapping = root / "id_map.csv"
    ids = [f"mock/{i:02}" for i in reversed(range(30))]
    manifest.write_text("sample_id,split,width,height\nmock/tr,train,40,20\nmock/v,val,40,20\n" +
                        "".join(f"{sid},test,40,20\n" for sid in reversed(ids)))
    mapping.write_text("sample_id,stem,split\nmock/tr,mock__tr,train\nmock/v,mock__v,val\n" +
                       "".join(f"{sid},{sid.replace('/', '__')},test\n" for sid in ids))
    for i in range(30):
        path = root / f"images/test/mock__{i:02}.jpg"
        assert cv2.imwrite(str(path), np.full((20, 40, 3), i, np.uint8))
    write_model_meta(root / "export_audit.json", dict(
        dataset="full", status="frozen", is_mock=True, split_counts={"test": 30},
        id_map_sha256=calculate_sha256(mapping), manifest_sha256=calculate_sha256(manifest),
    ))
    listing = tmp_path / "ids.txt"
    listing.write_bytes(("\r\n".join(ids) + "\r\n").encode("utf-8-sig"))
    return dict(data_root=root, manifest=manifest, sample_ids=listing, ids_sha256=calculate_sha256(listing),
                experiment_id="synthetic", output_dir=tmp_path / "results", is_mock=True, package=bench.ROOT)


@pytest.mark.parametrize("issue", ["few", "extra", "empty", "duplicate", "sha", "spaces"])
def test_bad_ids(case, issue):
    path = case["sample_ids"]
    ids = path.read_text(encoding="utf-8-sig").splitlines()
    if issue == "few":
        ids.pop()
    elif issue == "extra":
        ids.append("mock/extra")
    elif issue == "duplicate":
        ids[-1] = ids[0]
    elif issue == "empty":
        ids[1] = ""
    elif issue == "spaces":
        ids[1] += " "
    path.write_bytes("\n".join(ids).encode())
    with pytest.raises(ValueError):
        bench.read_ids(path, case["ids_sha256"] if issue == "sha" else calculate_sha256(path), 30)


@pytest.mark.parametrize("issue", ["missing", "broken", "size", "mock/tr", "mock/v", "unknown",
                                   "pilot", "yolo_train_val", "manifest", "mapping", "mode"])
def test_preflight_before_model(case, issue, monkeypatch):
    root = case["data_root"]
    path = root / "images/test/mock__00.jpg"
    if issue == "missing":
        path.unlink()
    elif issue == "broken":
        path.write_bytes(b"corrupt")
    elif issue == "size":
        assert cv2.imwrite(str(path), np.zeros((10, 10), np.uint8))
    elif issue in ("pilot", "yolo_train_val", "mode"):
        audit = root / "export_audit.json"
        data = json.loads(audit.read_text())
        data.update({"is_mock": False} if issue == "mode" else {"dataset": issue})
        write_model_meta(audit, data)
    elif issue in ("manifest", "mapping"):
        with (case["manifest"] if issue == "manifest" else root / "id_map.csv").open("a") as stream:
            stream.write("\n")
    else:
        listing = case["sample_ids"]
        listing.write_bytes(listing.read_bytes().replace(b"mock/00", issue.encode()))
        case["ids_sha256"] = calculate_sha256(listing)
    predict = Mock()
    monkeypatch.setattr(smoke, "mock_predict", predict)
    with pytest.raises(ValueError):
        bench._execute(**case)
    predict.assert_not_called()
    assert not case["output_dir"].exists()


def test_mock_timing_order_and_statistics(case, monkeypatch):
    now = 0
    events = []
    read = run.read_image

    def read_image(*args):
        nonlocal now
        events.append("read")
        now += 10**9
        return read(*args)

    def predict(image):
        nonlocal now
        events.append(int(image[0, 0, 0]))
        n = len(events) - 30
        now += (1000 if n <= 5 else n - 5) * 10**6
        return []

    clock = Mock(side_effect=lambda: now)
    monkeypatch.setattr(run, "read_image", read_image)
    monkeypatch.setattr(smoke, "mock_predict", predict)
    monkeypatch.setattr(bench, "_check_threads", lambda: {"opencv": 1})
    monkeypatch.setattr(bench.time, "perf_counter_ns", clock)
    out = bench._execute(**case)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["complete"] and meta["is_mock"] is True and out.parent.name == "mock"
    assert meta["n_measurements"] == 90 and meta["n_failed"] == 0 and meta["warmup_completed"] == 5
    assert meta["sample_ids_sha256"] == hashlib.sha256(case["sample_ids"].read_bytes()).hexdigest()
    assert events == ["read"] * 30 + list(range(29, 24, -1)) + list(range(29, -1, -1)) * 3
    assert clock.call_count == 180
    assert meta["mean_ms"] == meta["median_ms"] == 45.5
    assert meta["min_ms"] == 1 and meta["max_ms"] == 90
    assert meta["fps"] == pytest.approx(1000 / 45.5)
    assert meta["std_ms"] == pytest.approx(np.std(np.arange(1, 91)))
    assert meta["p95_ms"] == pytest.approx(85.55)
    with (out / "measurements.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["sample_id"], int(row["repeat"])) for row in rows] == [
        (sid, r) for r in (1, 2, 3) for sid in meta["sample_ids"]
    ]
    before = (out / "run_meta.json").read_bytes()
    with pytest.raises(FileExistsError):
        bench._execute(**case)
    assert before == (out / "run_meta.json").read_bytes()


def test_single_model_and_adapter_boundary(monkeypatch, tmp_path):
    now = 0

    def load(*_):
        nonlocal now
        now += 10**10
        return model, None

    def predict(**kwargs):
        nonlocal now
        assert kwargs["source"].shape == (20, 40, 3) and kwargs["device"] == "cpu"
        now += 2_000_000
        return [SimpleNamespace(orig_shape=(20, 40), boxes=SimpleNamespace(
            xyxy=np.empty((0, 4)), cls=[], conf=[]))]

    def timed(function):
        def wrapper(*args):
            nonlocal now
            now += 1_000_000
            return function(*args)
        return wrapper

    model = SimpleNamespace(names=dict(enumerate(CLASSES)), task="detect", predict=Mock(side_effect=predict),
                            model=SimpleNamespace(yaml=dict(scale="n", yaml_file="yolo11n.yaml")))
    loader = Mock(side_effect=load)
    monkeypatch.setattr(inference, "load_model", loader)
    monkeypatch.setattr(inference, "inference_options", timed(inference.inference_options))
    monkeypatch.setattr(inference, "_convert", timed(inference._convert))
    monkeypatch.setattr(bench, "_check_threads", lambda: {})
    monkeypatch.setattr(bench.time, "perf_counter_ns", lambda: now)
    cfg = load_config()
    cfg["inference"]["confidence"] = 0.4
    model.predictor = SimpleNamespace(device=torch.device("cpu"), args=SimpleNamespace(batch=1))
    callback, loaded = bench._predictor(tmp_path, cfg, {"model_sha256": "1" * 64})
    images = [(str(i), np.zeros((20, 40), np.uint8)) for i in range(30)]
    rows, errors = bench._measure(images, callback, cfg["benchmark"], {"warmup_completed": 0}, loaded)
    loader.assert_called_once()
    assert model.predict.call_count == 95 and len(rows) == 90 and not errors
    assert {row[2] for row in rows} == {4.0}
    model.model.yaml["scale"] = "s"
    with pytest.raises(ValueError, match="architecture"):
        bench._predictor(tmp_path, cfg, {"model_sha256": "1" * 64})


def test_failed_measurements_not_zero(case, monkeypatch):
    calls = 0
    now = 0

    def predict(_):
        nonlocal calls, now
        calls += 1
        if calls == 6:
            raise ValueError("failed")
        if calls != 7:
            now += 5000

    monkeypatch.setattr(bench, "_check_threads", lambda: {})
    monkeypatch.setattr(bench.time, "perf_counter_ns", lambda: now)
    monkeypatch.setattr(smoke, "mock_predict", predict)
    out = bench._execute(**case)
    meta = json.loads((out / "run_meta.json").read_text())
    assert not meta["complete"] and meta["n_failed"] == 2 and meta["n_measurements"] == 88
    assert "mean_ms" not in meta and len(meta["errors"]) == 2
    with (out / "measurements.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 88 and all(float(r["elapsed_ms"]) > 0 for r in rows)


def test_thread_change_after_warmup_stops_timing(monkeypatch):
    state = dict(torch=2, torch_interop=1, opencv=1, environment=dict.fromkeys(bench.THREAD_ENV, "1"))
    monkeypatch.setattr(bench, "_thread_state", lambda: state)
    clock = Mock()
    monkeypatch.setattr(bench.time, "perf_counter_ns", clock)
    predict = Mock()
    with pytest.raises(RuntimeError, match="Single-thread"):
        bench._measure([("id", None)], predict, load_config()["benchmark"], {"warmup_completed": 0})
    assert predict.call_count == 5
    clock.assert_not_called()


def test_clean_subprocess_thread_setup():
    def settings():
        return (torch.get_num_threads(), torch.get_num_interop_threads(), cv2.getNumThreads(),
                [os.environ.get(k) for k in bench.THREAD_ENV])

    before = settings()
    result = subprocess.run([sys.executable, "-B", "-m", "src.yolo.benchmark", "--check-threads"],
                            capture_output=True, text=True, check=True)
    state = json.loads(result.stdout.splitlines()[-1])
    assert state["torch"] == state["torch_interop"] == state["opencv"] == 1
    assert state["environment"] == dict.fromkeys(bench.THREAD_ENV, "1")
    assert settings() == before


def test_isolated_mock_run(case):
    case.pop("is_mock")
    out = bench.run_benchmark(real=False, **case)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["is_mock"] and meta["complete"] and meta["n_measurements"] == 90
    assert meta["threads_initial"] == meta["threads_after_warmup"] == meta["threads_final"]
    assert not (case["output_dir"] / "real").exists()
