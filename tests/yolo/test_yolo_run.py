import json
import sys
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from app.data_loader import load_predictions
from src.evaluation import evaluate
from src.evaluation.preflight import preflight
from src.yolo import run
from src.yolo.weights import inspect_weight


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/mock/evaluation"


@pytest.fixture
def batch(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "sample_id,split,width,height,test_path\n"
        "mock/001,val,640,640,original/a_test.jpg\n"
        "mock/002,val,32,16,original/b_test.jpg\n"
        "mock/003,train,32,16,original/c_test.jpg\n", encoding="utf-8",
    )
    (tmp_path / "id_map.csv").write_text(
        "sample_id,stem,split\nmock/003,mock__003,train\n"
        "mock/002,mock__002,val\nmock/001,mock__001,val\n", encoding="utf-8",
    )
    (tmp_path / "export_audit.json").write_text('{"dataset":"yolo_train_val"}')
    (tmp_path / "data.yaml").write_text(
        "train: images/train\nval: images/val\nnc: 6\n"
        f"names: {json.dumps(evaluate.CLASSES)}\n"
    )
    (tmp_path / "images/train").mkdir(parents=True)
    folder = tmp_path / "images/val"
    folder.mkdir(parents=True)
    for stem, shape in [("mock__001", (640, 640)), ("mock__002", (16, 32))]:
        assert cv2.imwrite(str(folder / f"{stem}.jpg"), np.zeros(shape, np.uint8))
    return dict(manifest=manifest, data_root=tmp_path, split="val", experiment_id="trial",
                output_dir=tmp_path / "runs", is_mock=True, confidence=0.35)


def metadata(out):
    return json.loads((out / "run_meta.json").read_text(encoding="utf-8"))


def add_test_records(root, parts):
    if "yaml" in parts:
        (root / "images/test").mkdir()
        with (root / "data.yaml").open("a") as stream:
            stream.write("test: images/test\n")
    if "mapping" in parts:
        with (root / "id_map.csv").open("a") as stream:
            stream.write("mock/004,mock__004,test\n")
    if "manifest" in parts:
        with (root / "manifest.csv").open("a") as stream:
            stream.write("mock/004,test,32,16,original/d_test.jpg\n")


def assert_rejected(batch, monkeypatch, reason):
    loader = Mock()
    monkeypatch.setattr(run, "load_model", loader)
    batch.update(is_mock=False, model_path=batch["data_root"] / "fixture.pt")
    with pytest.raises(ValueError, match=reason):
        run.run_batch(**batch)
    loader.assert_not_called()
    assert not batch["output_dir"].exists()


@pytest.mark.parametrize(("parts", "reason"), [
    (["yaml"], "must not define a test split"),
    (["mapping"], "must not contain test records"),
    (["manifest"], "Manifest contains forbidden test"),
    (["yaml", "mapping", "manifest"], "must not define a test split"),
])
def test_forbidden_test_data_even_when_selecting_val(batch, monkeypatch, parts, reason):
    add_test_records(batch["data_root"], parts)
    assert_rejected(batch, monkeypatch, reason)


@pytest.mark.parametrize("dataset", ["pilot", "yolo_train_val"])
def test_audit_overrides_matching_test_files(batch, monkeypatch, dataset):
    root = batch["data_root"]
    (root / "export_audit.json").write_text(json.dumps({"dataset": dataset}))
    add_test_records(root, ["yaml", "mapping", "manifest"])
    batch["split"] = "test"
    assert_rejected(batch, monkeypatch, "Test split is forbidden")


@pytest.mark.parametrize("content", [None, "{", "[]", '{"dataset":"unknown"}', '{"dataset":[]}'])
def test_unusable_audit_blocks_real_run(batch, monkeypatch, content):
    audit = batch["data_root"] / "export_audit.json"
    if content is None:
        audit.unlink()
    else:
        audit.write_text(content)
    assert_rejected(batch, monkeypatch, "export_audit.json")


def test_full_package_requires_declared_test_and_accepts_clean(batch, monkeypatch):
    root = batch["data_root"]
    (root / "export_audit.json").write_text('{"dataset":"full"}')
    assert_rejected(batch.copy(), monkeypatch, "test")
    add_test_records(root, ["yaml", "mapping", "manifest"])
    assert cv2.imwrite(str(root / "images/test/mock__004.jpg"), np.zeros((16, 32), np.uint8))
    batch.update(split="test", condition="clean")
    out = run.run_batch(**batch)
    assert metadata(out)["complete"] and metadata(out)["condition"] == "clean"
    assert list(evaluate.read_jsonl(out / "predictions.jsonl")) == ["mock/004"]


@pytest.mark.parametrize("condition", ["blur", "noise", "", " ", None])
def test_invalid_condition_precedes_model_loading(batch, monkeypatch, condition):
    batch["condition"] = condition
    assert_rejected(batch, monkeypatch, "Only condition='clean'")


@pytest.mark.parametrize("condition", ["noise", ""])
def test_cli_rejects_invalid_condition(batch, monkeypatch, capsys, condition):
    monkeypatch.setattr(sys, "argv", [
        "run", "--manifest", str(batch["manifest"]), "--data-root", str(batch["data_root"]),
        "--split", "val", "--experiment-id", "cli", "--output-dir", str(batch["output_dir"]),
        "--condition", condition, "--confidence", "0.35", "--mock",
    ])
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2 and "Only condition='clean'" in capsys.readouterr().err
    assert not batch["output_dir"].exists()


def test_cli_requires_explicit_threshold(batch, monkeypatch):
    args = [
        "run", "--manifest", str(batch["manifest"]), "--data-root", str(batch["data_root"]),
        "--split", "val", "--experiment-id", "cli", "--output-dir", str(batch["output_dir"]),
        "--mock",
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2 and not batch["output_dir"].exists()
    args.extend(["--confidence", "0.9"])
    assert run.main() == 0
    out = batch["output_dir"] / "mock/cli"
    assert metadata(out)["config"]["inference"]["confidence"] == 0.9
    assert evaluate.read_jsonl(out / "predictions.jsonl")["mock/001"]["boxes"] == []


def test_delivery_and_evaluation(batch, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "load_model", Mock(side_effect=AssertionError))
    out = run.run_batch(**batch)
    run.load_model.assert_not_called()
    assert out == batch["output_dir"] / "mock/trial"
    meta = metadata(out)
    assert meta["complete"] is True and meta["n_expected"] == meta["n_processed"] == 2
    assert meta["n_errors"] == 0 and meta["prediction_kind"] == "yolo"
    assert meta["config"]["inference"]["confidence"] == 0.35
    predictions = out / "predictions.jsonl"
    records = load_predictions(predictions, "yolo", "clean")
    assert set(records) == {"mock/001", "mock/002"}
    assert records["mock/002"]["boxes"] == [] and records["mock/001"]["boxes"]
    manifest = evaluate.read_manifest(batch["manifest"])
    for record in records.values():
        assert record["elapsed_ms"] is None and record["is_mock"] is True
        evaluate.validate_record(record, manifest, meta, prediction=True)
    gt = tmp_path / "gt.jsonl"
    empty_gt = dict(schema_version="1.0", sample_id="mock/002", split="val",
                    width=32, height=16, boxes=[], is_mock=True)
    gt.write_text((FIXTURES / "ground_truth.jsonl").read_text().strip() + "\n" +
                  json.dumps(empty_gt) + "\n", encoding="utf-8")
    files = dict(manifest=batch["manifest"], ground_truth=gt, predictions=predictions,
                 errors=out / "errors.jsonl", run_meta=out / "run_meta.json",
                 method_config=out / "method_config.json")
    scratch = tmp_path / "check"
    scratch.mkdir()
    report, _, _ = preflight(files, meta, scratch)
    assert report["status"] == "ready", report["issues"]
    _, result = evaluate.evaluate(
        batch["manifest"], gt, predictions, files["run_meta"], tmp_path / "mock/evaluation",
        prediction_errors=files["errors"], method_config=files["method_config"],
    )
    assert result["is_mock"] and result["status"] == "complete"
    before = predictions.read_bytes()
    with pytest.raises(FileExistsError):
        run.run_batch(**batch)
    assert predictions.read_bytes() == before


@pytest.mark.parametrize("problem", ["missing", "corrupt", "size"])
def test_image_failure(batch, problem):
    path = batch["data_root"] / "images/val/mock__002.jpg"
    if problem == "missing":
        path.unlink()
    elif problem == "corrupt":
        path.write_bytes(b"broken")
    else:
        assert cv2.imwrite(str(path), np.zeros((8, 8), np.uint8))
    out = run.run_batch(**batch)
    meta = metadata(out)
    assert not meta["complete"] and meta["n_processed"] == meta["n_errors"] == 1
    predictions = evaluate.read_jsonl(out / "predictions.jsonl")
    assert list(predictions) == ["mock/001"]
    errors = evaluate.read_jsonl(out / "errors.jsonl")
    row = errors["mock/002"]
    assert row["boxes"] == [] and row["elapsed_ms"] is None
    evaluate.validate_prediction_error(row, evaluate.read_manifest(batch["manifest"]), meta, predictions)


@pytest.mark.parametrize("problem", ["duplicate", "id", "stem", "split", "empty", "test", "escape"])
def test_reject_invalid_delivery(batch, problem):
    manifest = batch["manifest"]
    mapping = batch["data_root"] / "id_map.csv"
    if problem == "duplicate":
        manifest.write_text(manifest.read_text() + "mock/001,val,640,640,a.jpg\n")
    elif problem in {"id", "stem", "split"}:
        replacement = {"id": "mock/004,mock__004,val", "stem": "mock/001,../a,val",
                       "split": "mock/001,mock__001,train"}[problem]
        mapping.write_text(mapping.read_text().replace("mock/001,mock__001,val", replacement))
    elif problem == "empty":
        manifest.write_text(manifest.read_text().replace(",val,", ",train,"))
    elif problem == "test":
        batch["split"] = "test"
        manifest.write_text(manifest.read_text().replace(",val,", ",test,"))
        mapping.write_text(mapping.read_text().replace(",val", ",test"))
    else:
        batch["experiment_id"] = "../escape"
    with pytest.raises(ValueError):
        run.run_batch(**batch)
    assert not batch["output_dir"].exists()


def test_missing_model_and_mode_separation(batch):
    mock_dir = run.run_batch(**batch)
    batch.update(is_mock=False, model_path=batch["data_root"] / "missing.pt")
    out = run.run_batch(**batch)
    assert out == batch["output_dir"] / "real/trial"
    assert metadata(mock_dir)["complete"]
    meta = metadata(out)
    assert meta["model_status"] == "model_unavailable" and not meta["complete"]
    assert meta["n_errors"] == 2 and meta["n_processed"] == 0
    assert not (out / "predictions.jsonl").read_bytes()
    assert set(evaluate.read_jsonl(out / "errors.jsonl")) == {"mock/001", "mock/002"}


def test_one_load_for_multiple_prediction_failures(batch, monkeypatch):
    path = batch["data_root"] / "fixture.pt"
    path.write_bytes(b"fixture")
    model = object()
    loader = Mock(return_value=(model, inspect_weight(path)))
    predict = Mock(side_effect=RuntimeError("predict failed"))
    monkeypatch.setattr(run, "load_model", loader)
    monkeypatch.setattr(run, "detect", predict)
    batch.update(is_mock=False, model_path=path)
    out = run.run_batch(**batch)
    loader.assert_called_once_with(path, None)
    assert predict.call_count == 2 and all(c.args[1] is model for c in predict.call_args_list)
    assert metadata(out)["n_errors"] == 2
    assert not (out / "predictions.jsonl").read_bytes()


def test_timing_excludes_io(batch, monkeypatch):
    row = evaluate.read_manifest(batch["manifest"])["mock/002"]
    path = batch["data_root"] / "images/val/mock__002.jpg"
    events = []
    original = run.read_image
    ticks = iter([100, 500100])
    monkeypatch.setattr(run, "read_image", lambda *args: events.append("read") or original(*args))
    monkeypatch.setattr(run.time, "perf_counter_ns", lambda: events.append("clock") or next(ticks))
    monkeypatch.setattr(run, "detect", lambda *_: events.append("detect") or [])
    record = run._prediction(row, path, object(), {}, dict(is_mock=False, method="yolo", condition="clean"))
    assert events == ["read", "clock", "detect", "clock"]
    assert record["elapsed_ms"] == 0.5 and record["boxes"] == []
