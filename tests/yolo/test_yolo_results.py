import json
import runpy
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.evaluation import evaluate
from src.yolo import results as r
from src.yolo.metadata import canonical_sha256, write_model_meta as write
from src.yolo.thresholds import image_digest, read_object
from src.yolo.training import build_training_args

fixtures = runpy.run_path(str(Path(__file__).with_name("test_yolo_evaluation.py")))
archive = fixtures["archive"]
checkpoint = fixtures["checkpoint"]


def metrics():
    cm = np.zeros((7, 7), int)
    cm[6, 0] = 1
    rows = [dict(class_id=i, class_name=name, n_gt=int(i == 0),
                 **{k: None if i else 0.0 for k in ("precision", "recall", "ap50", "ap50_95")})
            for i, name in enumerate(r.CLASSES)]
    return dict(overall=dict(map50=0., map50_95=0., precision=0., recall=0.), per_class=rows,
                pr_confidence=.4, pr_basis="synthetic",
                confusion_matrix=dict(rows="predicted", columns="true", labels=[*r.CLASSES, "background"],
                                      matrix=cm.tolist(), confidence=.25, iou=.45))


@pytest.fixture
def report(tmp_path, archive, checkpoint):
    decision, cfg, info, model_hash, source_hash = archive
    model, _, config = checkpoint
    sweep = tmp_path / "fixture"
    sweep.mkdir()
    for name in ("manifest.csv", "ground_truth.jsonl", "id_map.csv", "config.json", "threshold_candidates.csv"):
        shutil.copyfile(tmp_path / name, sweep / name)
    shutil.copytree(tmp_path / "real", sweep / "real")
    root = tmp_path
    (root / "images/train").mkdir(parents=True)
    (root / "images/val").mkdir()
    image = root / "images/val/mock__001.jpg"
    assert cv2.imwrite(str(image), np.zeros((32, 32, 3), np.uint8))
    write(root / "data.yaml", dict(train="images/train", val="images/val", names=list(r.CLASSES)))
    hashes = {k: info[k] for k in ("manifest_sha256", "ground_truth_sha256", "id_map_sha256")}
    write(root / "export_audit.json", dict(hashes, status="frozen", dataset="yolo_train_val", split_counts={"val": 1}))
    hashes["images_sha256"] = image_digest({"mock/001": image})
    locked = dict(read_object(decision), seed=cfg["training"]["seed"], **hashes)
    lock = sweep / "threshold_decision.json"
    write(lock, locked)
    train = tmp_path / "train"
    (train / "weights").mkdir(parents=True)
    shutil.copyfile(model, train / "weights/best.pt")
    (train / "source/configs").mkdir(parents=True)
    shutil.copyfile(config, train / "source/configs/yolo.json")
    args = dict(build_training_args("full", "data.yaml"), model="yolo11n.pt", mode="train", task="detect")
    write(train / "args.yaml", args)
    env = dict(run_name=train.name, gpu="synthetic", training_method="synthetic", ultralytics="8.3.202",
               instructor_approval="unconfirmed", epochs_completed=args["epochs"],
               config_sha256=source_hash, best_checkpoint_sha256=model_hash)
    write(train / "colab_run_info.json", env)
    fields = [f"{p}/{l}_loss" for p in ("train", "val") for l in ("box", "cls", "dfl")]
    fields.extend(f"metrics/{key}(B)" for key in ("mAP50", "mAP50-95", "precision", "recall"))
    r._csv(train / "results.csv", [dict(epoch=i, **dict.fromkeys(fields, .5)) for i in range(1, args["epochs"] + 1)])
    write(root / "model_meta.json", dict(
        info, training_environment=env, actual_batch=args["batch"], completed_epochs=args["epochs"],
        config_canonical_sha256=canonical_sha256(cfg), approval_status="unconfirmed", checkpoints_verified=True,
        csv_best_validation_epoch=1, csv_best_validation_map50_95=.5, best_validation_epoch=None,
        ultralytics_version=env["ultralytics"], export_audit_sha256=r.digest(root / "export_audit.json"),
        **{name + "_sha256": r.digest(train / name) for name in ("results.csv", "args.yaml")},
    ))
    folder = tmp_path / "eval"
    batch = folder / "real/eval"
    shutil.copytree(sweep / "real/fixture-c1", batch)
    prediction = batch / "predictions.jsonl"
    prediction.write_text(json.dumps(dict(read_object(prediction), status="ok")) + "\n")
    batch_meta = dict(read_object(batch / "run_meta.json"), experiment_id="eval",
                      model_name="yolo11n", weight_sha256_status="valid")
    write(batch / "run_meta.json", batch_meta)
    spec = dict(r.experiment("eval", "val", False, cfg), **hashes, model_sha256=model_hash,
                method_config_sha256=locked["method_config_sha256"])
    write(folder / "experiment.json", spec)
    options = dict(split="val", device="cpu", imgsz=args["imgsz"], iou=cfg["inference"]["iou"],
                   max_det=cfg["inference"]["max_det"], seed=args["seed"])
    write(folder / "run_meta.json", dict(
        spec, **metrics(), complete=True, model_name="yolo11n", n_expected=1, validator_options=options,
        operating_confidence=locked["selected_confidence"], decision_sha256=r.digest(lock),
        source_config_sha256=source_hash, ultralytics_version=env["ultralytics"],
    ))
    evaluate.evaluate(root / "manifest.csv", root / "ground_truth.jsonl", batch / "predictions.jsonl",
                      folder / "experiment.json", folder / "common", prediction_errors=batch / "errors.jsonl",
                      method_config=batch / "method_config.json", model=model)
    return dict(experiment_id="demo", evaluation=folder, training=train, imported=root, sweep=sweep,
                export=root, data=root, output=root / "results")


def test_report_with_successful_empty_predictions(report, monkeypatch):
    monkeypatch.setattr(r.plots, "DPI", 70)
    out = r.generate(**report)
    assert out == report["output"].resolve() / "val/demo"
    assert read_object(out / "run_meta.json")["complete"]
    for name, sha in read_object(out / "output_manifest.json").items():
        assert r.digest(out / name) == sha
    for path in out.rglob("*.png"):
        with Image.open(path) as image:
            image.verify()
    assert list((out / "examples").glob("fn_*.png"))
    assert len(list((out / "figures").glob("*.svg"))) == 13
    with pytest.raises(FileExistsError):
        r.generate(**report)


@pytest.mark.parametrize("field,value", [
    ("complete", False), ("is_mock", True), ("model_sha256", "0" * 64), ("split", "test"),
    ("operating_confidence", .9), ("method_config_sha256", "x"), ("source_config_sha256", "x"),
    ("experiment_id", "other"), ("manifest_sha256", "b"), ("ground_truth_sha256", "c"),
    ("n_expected", -1), ("decision_sha256", "other"),
])
def test_identity(report, field, value):
    path = report["evaluation"] / "run_meta.json"
    write(path, dict(read_object(path), **{field: value}))
    with pytest.raises(ValueError, match=field):
        r.generate(**report)
    assert not report["output"].exists()


@pytest.mark.parametrize("case", ["missing", "duplicate", "empty", "failed", "epoch", "summary", "per_image",
                                  "decision", "class", "nan", "inf", "bad_json", "method"])
def test_corrupt(report, case):
    folder = report["evaluation"]
    path = folder / "real/eval/predictions.jsonl"
    if case == "missing":
        path.unlink()
    elif case in ("duplicate", "empty", "failed"):
        row = read_object(path)
        if case == "failed":
            row.update(status="error", elapsed_ms=None)
        path.write_text((json.dumps(row) + "\n") * {"duplicate": 2, "empty": 0, "failed": 1}[case])
        common = folder / "common/eval/run_meta.json"
        write(common, dict(read_object(common), predictions_sha256=r.digest(path)))
    elif case in ("epoch", "nan", "inf"):
        csv = report["training"] / "results.csv"
        lines = csv.read_text().splitlines()
        if case == "epoch":
            lines.pop(1)
        else:
            lines[1] = lines[1].replace("0.5", case)
        csv.write_text("\n".join(lines))
    elif case in ("summary", "per_image"):
        (folder / "common/eval" / f"{case}.csv").write_bytes(b"wrong")
    elif case == "class":
        meta = read_object(folder / "run_meta.json")
        meta["per_class"].reverse()
        write(folder / "run_meta.json", meta)
    elif case == "method":
        write(path.parent / "method_config.json", {})
    elif case == "bad_json":
        (folder / "experiment.json").write_bytes(b"{")
    else:
        lock = report["sweep"] / "threshold_decision.json"
        write(lock, dict(read_object(lock), selected_confidence=.99))
    with pytest.raises((ValueError, FileNotFoundError)):
        r.generate(**report)
    assert not (report["output"] / "val/demo").exists()


@pytest.mark.parametrize("case", ["shape", "axis", "negative", "count", "nan", "inf", "range", "label"])
def test_metrics(case):
    meta = metrics()
    cm = meta["confusion_matrix"]
    if case == "shape":
        cm["matrix"].pop()
    elif case == "axis":
        cm.update(rows="true", columns="predicted")
    elif case == "label":
        cm["labels"].reverse()
    elif case in ("negative", "count"):
        cm["matrix"][0][0] = -1 if case == "negative" else 1
    else:
        meta["overall"]["map50"] = float(case) if case != "range" else 2
    with pytest.raises(ValueError):
        r.validate_metrics(meta, [1, 0, 0, 0, 0, 0])


@pytest.mark.parametrize("params", [dict(split="test"), dict(split="train"), dict(official_hash="a" * 64)])
def test_split_guard(params):
    with pytest.raises(ValueError):
        r.generate(experiment_id="example", **params)



def test_completed_test_split_reuses_validation_boundaries(report, monkeypatch):
    root = report["export"]
    folder = report["evaluation"]
    target = root / "stored_test"
    batch = target / "real/stored_test"
    batch.mkdir(parents=True)
    (root / "images/test").mkdir()
    sid = "synthetic/002"
    image = root / "images/test/synthetic__002.jpg"
    assert cv2.imwrite(str(image), np.ones((32, 32, 3), np.uint8))
    write(root / "data.yaml", dict(train="images/train", val="images/val", test="images/test", names=list(r.CLASSES)))
    (root / "id_map.csv").write_text("sample_id,stem,split\nsynthetic/002,synthetic__002,test\n")
    manifest = root / "manifest.csv"
    manifest.write_text("sample_id,split,width,height\nsynthetic/002,test,32,32\n")
    truth = root / "ground_truth.jsonl"
    truth.write_text(json.dumps(dict(read_object(truth), sample_id=sid, split="test",
                                     boxes=[dict(bbox=[1, 1, 31, 31], class_id=0)])))
    hashes = dict(manifest_sha256=r.digest(manifest), ground_truth_sha256=r.digest(truth),
                  id_map_sha256=r.digest(root / "id_map.csv"))
    write(root / "export_audit.json", dict(hashes, dataset="full", status="frozen", split_counts={"test": 1}))
    hashes["images_sha256"] = image_digest({sid: image})
    previous = folder / "real/eval"
    for src, dst in ((folder, target), (previous, batch)):
        updated = dict(read_object(src / "run_meta.json"), **hashes, split="test", experiment_id=target.name)
        if dst == target:
            updated["validator_options"]["split"] = "test"
        write(dst / "run_meta.json", updated)
    spec = dict(read_object(folder / "experiment.json"), **hashes, split="test", experiment_id=target.name)
    write(target / "experiment.json", spec)
    shutil.copyfile(previous / "method_config.json", batch / "method_config.json")
    pred = dict(read_object(previous / "predictions.jsonl"), split="test", sample_id=sid)
    (batch / "predictions.jsonl").write_text(json.dumps(pred))
    (batch / "errors.jsonl").touch()
    evaluate.evaluate(manifest, truth, batch / "predictions.jsonl", target / "experiment.json",
                      target / "common", prediction_errors=batch / "errors.jsonl",
                      method_config=batch / "method_config.json", model=report["training"] / "weights/best.pt")
    monkeypatch.setattr(r.plots, "DPI", 60)
    params = dict(report, split="test", evaluation=target)
    with pytest.raises(ValueError, match="manifest SHA256"):
        r.generate(**params, official_hash="0" * 64)
    out = r.generate(**params, official_hash=r.digest(manifest))
    assert out.parent.name == "test"
    assert read_object(out / "run_meta.json")["area_limits_px2"] == [4, 4]
    assert not (out / "figures/confidence_scores.png").exists()
