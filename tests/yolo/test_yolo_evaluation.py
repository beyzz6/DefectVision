import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.data.export_yolo import to_yolo_label
from src.yolo import evaluation as ev
from src.yolo import run
from src.yolo.config import load_config
from src.yolo.metadata import write_model_meta
from src.yolo.weights import calculate_sha256


def metrics(ids=(5, 1)):
    counts = np.zeros(6, dtype=int)
    counts[list(ids)] = 1
    matrix = torch.zeros((7, 7))
    for i in ids:
        matrix[i, i] = 1
    grid = np.linspace(0, 1, 101)
    ap = np.arange(1, len(ids) + 1) / 10
    box = SimpleNamespace(
        ap_class_index=torch.tensor(ids), map50=np.float64(ap.mean() + 0.1), map=torch.tensor(ap.mean()),
        mp=np.float32(0.5), mr=torch.tensor(0.25), p=np.full(len(ids), 0.5), r=np.full(len(ids), 0.25),
        ap50=ap + 0.1, ap=ap, px=grid, f1_curve=np.tile(1 - abs(grid - 0.6), (len(ids), 1)),
    )
    return SimpleNamespace(names=dict(enumerate(ev.CLASSES)), box=box, nt_per_class=counts,
                           confusion_matrix=SimpleNamespace(matrix=matrix))


def test_all_classes_correct_order_and_types():
    result = ev.extract_metrics(metrics(tuple(reversed(range(6)))))
    json.dumps(result, allow_nan=False)
    assert result["overall"]["map50"] == pytest.approx(0.45)
    assert result["overall"]["map50_95"] == pytest.approx(0.35)
    assert result["overall"]["precision"] == 0.5 and result["overall"]["recall"] == 0.25
    assert result["pr_confidence"] == pytest.approx(0.6)
    for i, row in enumerate(result["per_class"]):
        assert row["class_id"] == i and row["class_name"] == ev.CLASSES[i]
        assert row["ap50_95"] == pytest.approx((6 - i) / 10)
        assert row["ap50"] == pytest.approx((7 - i) / 10)
        assert row["precision"] == 0.5 and row["recall"] == 0.25


def test_sparse_classes_and_background():
    source = metrics()
    matrix = source.confusion_matrix.matrix
    matrix[5, 5], matrix[6, 5], matrix[2, 6] = 0, 1, 3
    result = ev.extract_metrics(source)
    missing = result["per_class"][0]
    assert missing["reason"] == "no_ground_truth" and missing["ap50"] is None
    assert result["per_class"][5]["ap50_95"] == 0.1
    cm = result["confusion_matrix"]
    assert cm["rows"] == "predicted" and cm["columns"] == "true"
    assert cm["labels"] == [*ev.CLASSES, "background"]
    assert cm["matrix"][6][5] == 1 and cm["matrix"][2][6] == 3
    assert cm["confidence"] == 0.25 and cm["iou"] == 0.45


def test_no_predictions_with_installed_metric_api():
    from ultralytics.utils.metrics import ConfusionMatrix, DetMetrics

    names = dict(enumerate(ev.CLASSES))
    source = DetMetrics(names=names)
    source.update_stats(dict(tp=np.zeros((0, 10), bool), conf=np.array([]), pred_cls=np.array([]),
                             target_cls=np.array([3]), target_img=np.array([3])))
    source.process(plot=False)
    source.confusion_matrix = ConfusionMatrix(names=names)
    source.confusion_matrix.matrix[6, 3] = 1
    result = ev.extract_metrics(source)
    assert result["overall"]["map50"] == result["per_class"][3]["ap50_95"] == 0
    assert result["per_class"][3]["recall"] == 0
    assert result["per_class"][0]["recall"] is None


@pytest.mark.parametrize("issue", ["order", "index", "missing", "nan", "inf", "shape", "counts", "range"])
def test_invalid_metrics(issue):
    source = metrics()
    if issue == "order":
        source.names[0] = "short"
    elif issue == "index":
        source.box.ap_class_index = [1, 1]
    elif issue == "missing":
        del source.box.mp
    elif issue == "nan":
        source.box.ap[0] = np.nan
    elif issue == "inf":
        source.box.map = np.inf
    elif issue == "shape":
        source.confusion_matrix.matrix = np.zeros((6, 6))
    elif issue == "counts":
        source.confusion_matrix.matrix[6, 5] = 1
    else:
        source.box.r[1] = 1.2
    with pytest.raises(ValueError):
        ev.extract_metrics(source)


def test_validator_uses_copy_and_separate_ap_threshold(tmp_path):
    root = tmp_path.resolve()
    image = root / "images/val/a.jpg"
    label = root / "labels/val/a.txt"
    image.parent.mkdir(parents=True)
    label.parent.mkdir(parents=True)
    image.write_bytes(b"synthetic")
    gt = dict(width=64, height=64, boxes=[dict(class_id=1, bbox=[1, 1, 3, 4])])
    label.write_text(to_yolo_label(gt["boxes"][0], 64, 64)[0] + "\n")
    cfg = load_config()
    cfg["inference"].update(confidence=0.35, iou=0.6, max_det=100)

    def validate(**kwargs):
        partial = SimpleNamespace(seen=0, dataloader=SimpleNamespace(dataset=SimpleNamespace(im_files=[])))
        with pytest.raises(ValueError, match="skipped"):
            kwargs["validator"].get_stats(partial)
        assert kwargs["plots"] and kwargs["workers"] == 0
        assert kwargs["conf"] == 0.001 and kwargs["iou"] == 0.6 and kwargs["max_det"] == 100
        assert kwargs["imgsz"] == 640 and kwargs["device"] == "cpu"
        local = Path(kwargs["data"]).parent
        assert local != root and local == Path(kwargs["project"])
        (local / "images/val/a.jpg").write_bytes(b"changed")
        (local / "labels/val.cache").touch()
        return metrics((1,))

    model = SimpleNamespace(val=Mock(side_effect=validate))
    result = ev.validate_classes(model, root, {"a": image}, {"a": gt}, cfg, "val")
    assert result["validator_options"]["conf"] != result["pr_confidence"]
    assert image.read_bytes() == b"synthetic" and not (root / "labels/val.cache").exists()
    assert not Path(model.val.call_args.kwargs["data"]).exists()
    label.write_text("")
    with pytest.raises(ValueError, match="labels"):
        ev.validate_classes(model, root, {"a": image}, {"a": gt}, cfg, "val")
    assert model.val.call_count == 1


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "best.pt"
    path.write_bytes(b"fixture")
    config = tmp_path / "source.json"
    write_model_meta(config, load_config())
    meta = tmp_path / "training.json"
    write_model_meta(meta, dict(
        work_type="full", package_type="full", model_name="yolo11n", status="completed",
        best_checkpoint="final/weights/best.pt", best_checkpoint_sha256=calculate_sha256(path),
        config_sha256=calculate_sha256(config), manifest_sha256="a" * 64, ground_truth_sha256="b" * 64,
    ))
    return path, meta, config


@pytest.mark.parametrize("issue", ["missing", "changed", "sha", "pilot", "config", "incomplete"])
def test_checkpoint_identity(checkpoint, issue):
    path, meta, config = checkpoint
    info = ev.read_object(meta)
    ev.check_checkpoint(path, meta, calculate_sha256(config))
    if issue == "missing":
        path.unlink()
    elif issue == "changed":
        path.write_bytes(b"replacement")
    elif issue == "pilot":
        info["work_type"] = "pilot"
    elif issue == "config":
        config.write_text("{}")
    elif issue == "incomplete":
        info["status"] = "running"
    write_model_meta(meta, info)
    with pytest.raises(ValueError):
        ev.check_checkpoint(path, meta, calculate_sha256(config), "0" * 64 if issue == "sha" else None)


@pytest.fixture
def archive(checkpoint, tmp_path):
    from src.yolo.thresholds import effective_config

    model, meta, config = checkpoint
    cfg = load_config(config)
    source_hash = calculate_sha256(config)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("sample_id,split,width,height\nmock/001,val,32,32\n")
    gt = tmp_path / "ground_truth.jsonl"
    record = dict(sample_id="mock/001", is_mock=False, schema_version="1.0", split="val", width=32, height=32)
    gt.write_text(json.dumps(dict(record, boxes=[dict(bbox=[1, 2, 3, 4], class_id=0)])))
    mapping = tmp_path / "id_map.csv"
    mapping.write_text("sample_id,stem,split\nmock/001,mock__001,val\n")
    hashes = dict(manifest_sha256=calculate_sha256(manifest), ground_truth_sha256=calculate_sha256(gt),
                  id_map_sha256=calculate_sha256(mapping))
    write_model_meta(meta, dict(ev.read_object(meta), **hashes))
    info, digest = ev.check_checkpoint(model, meta, source_hash)
    values = ev.candidates(cfg)
    rows = []
    (tmp_path / "config.json").write_bytes(config.read_bytes())
    identity = dict(model_sha256=digest, source_config_sha256=source_hash, id_map_sha256=hashes["id_map_sha256"],
                    source_config_canonical_sha256=ev.canonical_sha256(cfg), manifest_sha256=hashes["manifest_sha256"])
    for i, value in enumerate(values, 1):
        spec = ev.experiment(f"fixture-c{i}", "val", False, cfg)
        folder = tmp_path / "real" / spec["experiment_id"]
        folder.mkdir(parents=True)
        method = folder / "method_config.json"
        settings = effective_config(cfg, value)
        method.write_bytes(json.dumps(settings, indent=4, sort_keys=True).encode("utf-8"))
        raw = calculate_sha256(method)
        write_model_meta(folder / "run_meta.json", dict(
            **spec, **identity, complete=True, n_expected=1, n_processed=1, n_errors=0, config=settings,
            config_sha256=raw, method_config_sha256=raw,
        ))
        (folder / "errors.jsonl").touch()
        prediction = dict(record, method="yolo", condition="clean", boxes=[], elapsed_ms=0.0)
        (folder / "predictions.jsonl").write_text(json.dumps(prediction))
        rows.append(ev.score_candidate(folder, spec, cfg, ev.evaluate.read_manifest(manifest),
                                       ev.evaluate.read_jsonl(gt), identity, value))
    table = tmp_path / "threshold_candidates.csv"
    ev.evaluate.write_csv(table, list(rows[0]), rows)
    data = dict(
        **identity, experiment_id="fixture", complete=True, is_mock=False, method="yolo", model_name="yolo11n",
        condition="clean", selection_split="val", split="val", prediction_kind="yolo", comparison_iou=0.5,
        comparison_operator=">=", tie_break=ev.TIE_BREAK, selection_metric="class_agnostic_micro_f1",
        confidence_candidates=values, candidates_csv_sha256=calculate_sha256(table),
        validation_manifest_sha256=info["manifest_sha256"], ground_truth_sha256=info["ground_truth_sha256"],
        nms_iou=0.5, max_det=300, candidates=rows, selected_confidence=values[0],
        method_config_sha256=rows[0]["method_config_sha256"],
    )
    path = tmp_path / "synthetic-decision.json"
    write_model_meta(path, data)
    return path, cfg, info, digest, source_hash


def test_decision_locks_validation_identity_and_config(archive):
    path, cfg, info, digest, source_hash = archive
    data = ev.read_object(path)
    rows, values = data["candidates"], ev.candidates(cfg)
    assert ev.validate_decision(*archive)["selected_confidence"] == values[0]
    for key, value in {
        "is_mock": True, "complete": False, "selected_confidence": values[1], "model_sha256": "f" * 64,
        "source_config_sha256": "e" * 64, "method_config_sha256": "d" * 64,
        "validation_manifest_sha256": "c" * 64, "selection_split": "test", "candidates": rows[:-1],
        "id_map_sha256": "a" * 64, "ground_truth_sha256": "b" * 64,
    }.items():
        write_model_meta(path, dict(data, **{key: value}))
        with pytest.raises(ValueError):
            ev.validate_decision(*archive)
    cfg["training"]["imgsz"] = 320
    write_model_meta(path, data)
    with pytest.raises(ValueError, match="method config"):
        ev.validate_decision(*archive)


@pytest.mark.parametrize(("field", "value"), [
    ("tp", -1), ("fp", False), ("fn", 2), ("n_images", 2), ("n_errors", 0.0), ("n_errors", False),
    ("precision", 0.5), ("recall", 0.4), ("f1", 1), ("precision", np.nan), ("recall", np.inf),
    ("method_config_sha256", "0" * 64), ("confidence", 0.6), ("mean_matched_iou", 0.7),
])
def test_unselected_candidate_cannot_change(archive, field, value):
    path = archive[0]
    data = ev.read_object(path)
    data["candidates"][-1][field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        ev.validate_decision(*archive)


@pytest.mark.parametrize("file", ["predictions.jsonl", "method_config.json", "run_meta.json", "errors.jsonl"])
def test_missing_unselected_files(archive, file):
    (archive[0].parent / "real/fixture-c2" / file).unlink()
    with pytest.raises(ValueError):
        ev.validate_decision(*archive)


def test_cross_platform_decision_and_exact_method_bytes(archive, tmp_path, monkeypatch):
    path, cfg, info, digest, _ = archive
    config = tmp_path / "reformatted.json"
    config.write_bytes(json.dumps(cfg, indent=3).replace("\n", "\r\n").encode())
    locked = ev.validate_decision(path, cfg, info, digest, calculate_sha256(config), config_path=config)
    raw = (tmp_path / "real/fixture-c1/method_config.json").read_bytes()
    monkeypatch.setattr(run, "resolve_samples", lambda *_: ({"x": {}}, {}))
    monkeypatch.setattr(run, "load_model", Mock(side_effect=RuntimeError("synthetic stop")))
    folder = run.run_batch(
        manifest=tmp_path / "manifest.csv", data_root=tmp_path, split="test", experiment_id="locked",
        output_dir=tmp_path / "out", is_mock=False, config=config, model_path="fixture.pt",
        expected_sha256=digest, confidence=locked["selected_confidence"], _decision=locked, _method_bytes=raw,
    )
    assert (folder / "method_config.json").read_bytes() == raw
    assert ev.read_object(folder / "run_meta.json")["complete"] is False


def test_test_split_requires_decision_before_access(monkeypatch):
    check = Mock()
    monkeypatch.setattr(ev, "check_inputs", check)
    with pytest.raises(ValueError, match="decision"):
        ev.run_evaluation(manifest=None, ground_truth=None, data_root=None, experiment_id="locked",
                          model_path=None, training_meta=None, split="test")
    check.assert_not_called()
    monkeypatch.setattr(run, "resolve_samples", lambda *_: ({}, {}))
    with pytest.raises(ValueError, match="frozen decision"):
        run.run_batch(manifest=None, data_root=None, split="test", experiment_id="direct",
                      output_dir=None, is_mock=False, confidence=0.4)


def test_cli_requires_explicit_real_flag(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["evaluation", "--experiment-id", "x"])
    with pytest.raises(SystemExit):
        ev.cli(ev.run_evaluation, evaluation=True)
    assert "--real" in capsys.readouterr().err
