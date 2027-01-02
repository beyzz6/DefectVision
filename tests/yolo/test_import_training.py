import csv
import json
from types import SimpleNamespace

import pytest
import yaml

from src.evaluation.evaluate import CLASSES
from src.yolo import import_training as importer
from src.yolo.config import load_config
from src.yolo.metadata import canonical_sha256, write_model_meta
from src.yolo.thresholds import check_checkpoint, read_object
from src.yolo.weights import calculate_sha256


@pytest.fixture
def export(tmp_path):
    root = tmp_path / "synthetic"
    (root / "weights").mkdir(parents=True)
    for name in ("best", "last"):
        (root / "weights" / f"{name}.pt").write_bytes(name.encode())
    cfg = load_config()
    cfg["training"]["epochs"] = 3
    config = tmp_path / "source.json"
    config.write_bytes(json.dumps(cfg, indent=2).encode())
    args = importer.build_training_args("full", "/content/package/data.yaml", config_path=config, device="0")
    args.update(model="yolo11n.pt", task="detect", mode="train", workers=2, project="/content/results")
    (root / "args.yaml").write_text(yaml.safe_dump(args))
    (root / "results.csv").write_text("epoch,time,metrics/mAP50-95(B)\n1,1,0.1\n2,2,0.3\n3,3,0.2\n")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("sample_id,split,width,height\nmock/1,train,32,32\nmock/2,val,32,32\n")
    gt = tmp_path / "gt.jsonl"
    gt.write_text("".join(json.dumps(dict(sample_id=f"mock/{i}", schema_version="1.0", is_mock=False,
                                          split=s, width=32, height=32, boxes=[])) + "\n"
                          for i, s in enumerate(("train", "val"), 1)))
    mapping = tmp_path / "id_map.csv"
    mapping.write_text("sample_id,stem,split\nmock/1,mock__1,train\nmock/2,mock__2,val\n")
    audit = tmp_path / "export_audit.json"
    write_model_meta(audit, dict(dataset="yolo_train_val", status="frozen", split_counts=dict(train=1, val=1),
                                 manifest_sha256=calculate_sha256(manifest), ground_truth_sha256=calculate_sha256(gt),
                                 id_map_sha256=calculate_sha256(mapping)))
    return dict(training_dir=root, config=config, manifest=manifest, ground_truth=gt,
                id_map=mapping, export_audit=audit, output_dir=tmp_path / "imported")


def checkpoint(export, name):
    root = export["training_dir"]
    args = yaml.safe_load((root / "args.yaml").read_text())
    with (root / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    history = {k: [float(row[k]) for row in rows] for k in rows[0]}
    score = max(history[importer.MAP]) if name == "best" else history[importer.MAP][-1]
    return SimpleNamespace(
        task="detect", names=dict(enumerate(CLASSES)), predict=lambda: None,
        model=SimpleNamespace(yaml={"scale": "n", "yaml_file": "yolo11n.yaml"}),
        ckpt=dict(version="8.3.202", epoch=-1, optimizer=None, train_results=history, train_args=args,
                  train_metrics={importer.MAP: score, "fitness": score}),
    )


@pytest.fixture
def fake_loader(export, monkeypatch):
    models = {name: checkpoint(export, name) for name in ("best", "last")}

    def open_fixture(path):
        return models[path.stem]

    monkeypatch.setattr("src.yolo.inference._open_model", open_fixture)
    return models


def test_reported_starting_hash_is_not_local_verification(export, tmp_path):
    env = tmp_path / "colab.json"
    write_model_meta(env, {"pretrained_sha256": "a" * 64, "ultralytics": "8.3.202"})
    meta = read_object(importer.import_training(**export, environment=env))
    assert meta["reported_starting_weight_sha256"] == "a" * 64
    assert meta["starting_weight_sha256"] is None and meta["approval_status"] == "unconfirmed"
    assert meta["training_environment"] == read_object(env)
    assert meta["ultralytics_version"] == "8.3.202"


@pytest.mark.parametrize("record", [
    {"pretrained_sha256": "invalid"},
    {"ultralytics": "8.3.202", "ultralytics_version": "8.0.0"},
    {"ultralytics": "8.0.0"},
])
def test_bad_colab_record(export, tmp_path, record):
    env = tmp_path / "colab.json"
    write_model_meta(env, record)
    with pytest.raises(ValueError, match="pretrained|version"):
        importer.import_training(**export, environment=env, verify_trusted_checkpoints=True)
    assert not export["output_dir"].exists()


def test_unverified_is_not_completed_or_local_environment(export, monkeypatch):
    monkeypatch.setattr(importer, "load_model", lambda *_: pytest.fail("Unexpected model load"))
    path = importer.import_training(**export)
    meta = read_object(path)
    assert meta["status"] == "unverified" and not meta["checkpoints_verified"]
    assert meta["approval_status"] == "unconfirmed" and meta["source_commit"] is None
    assert meta["training_environment"] == {} and "gpu_name" not in meta
    assert meta["training_source"] == "ultralytics_direct" and meta["post_training_import"]
    assert meta["best_validation_epoch"] is None and meta["best_validation_map50_95"] is None
    assert meta["csv_best_validation_epoch"] == 2 and meta["validation_map50_95"] == [0.1, 0.3, 0.2]
    assert meta["runtime_args"]["workers"] == 2 and meta["starting_weight_sha256"] is None
    with pytest.raises(ValueError):
        check_checkpoint(meta["best_checkpoint"], path, meta["config_sha256"])
    with pytest.raises(FileExistsError):
        importer.import_training(**export)


def test_verified_import_and_line_endings(export, fake_loader, tmp_path):
    env = tmp_path / "environment.json"
    write_model_meta(env, {"gpu_name": "synthetic", "ultralytics_version": "8.3.202"})
    path = importer.import_training(**export, verify_trusted_checkpoints=True, source_commit="abc1234", environment=env)
    meta = read_object(path)
    assert meta["status"] == "completed" and meta["checkpoints_verified"]
    assert meta["training_environment"] == read_object(env) and meta["source_commit"] == "abc1234"
    assert meta["best_validation_epoch"] is None and meta["checkpoint_fitness"]["best"] == 0.3
    assert meta["starting_weight_path"] == "yolo11n.pt"
    for key in ("best", "last"):
        assert meta[f"{key}_checkpoint_sha256"] == calculate_sha256(export["training_dir"] / f"weights/{key}.pt")
    assert path.with_name("config.json").read_bytes() == export["config"].read_bytes()
    cfg = load_config(export["config"])
    for indent, eol in [(2, "\r\n"), (4, "\n")]:
        copy = tmp_path / "copy.json"
        copy.write_bytes(json.dumps(cfg, indent=indent).replace("\n", eol).encode())
        digest = calculate_sha256(copy)
        assert digest != meta["config_sha256"]
        assert canonical_sha256(load_config(copy)) == meta["config_canonical_sha256"]
        check_checkpoint(meta["best_checkpoint"], path, digest, config=load_config(copy))


@pytest.mark.parametrize(("section", "key", "value"), [
    ("inference", "confidence", 0.2), ("inference", "iou", 0.6),
    ("augmentation", "scale", 0.3), ("model", "weights_url", "other"),
])
def test_changed_settings_rejected(export, fake_loader, section, key, value):
    path = importer.import_training(**export, verify_trusted_checkpoints=True)
    meta = read_object(path)
    cfg = load_config(export["config"])
    target = cfg["training"]["augmentation"] if section == "augmentation" else cfg[section]
    target[key] = value
    write_model_meta(export["config"], cfg)
    with pytest.raises(ValueError, match="config"):
        check_checkpoint(meta["best_checkpoint"], path, calculate_sha256(export["config"]), config=cfg)


@pytest.mark.parametrize("change", ["epoch", "history", "args", "fitness", "version", "scale", "names"])
def test_unproven_checkpoint(export, fake_loader, change):
    model = fake_loader["best"]
    if change == "history":
        model.ckpt["train_results"]["epoch"].pop()
    elif change == "args":
        model.ckpt["train_args"]["data"] = "/pilot/data.yaml"
    elif change == "fitness":
        model.ckpt["train_metrics"]["fitness"] = 0
    elif change == "scale":
        model.model.yaml["scale"] = "s"
    elif change == "names":
        model.names = dict(enumerate(CLASSES[::-1]))
    else:
        model.ckpt[change] = 1
    with pytest.raises(ValueError):
        importer.import_training(**export, verify_trusted_checkpoints=True)
    assert not export["output_dir"].exists()


@pytest.mark.parametrize("row", ["", "2,3,0.1", "4,3,0.1", "3,1,0.4", "3,3,nan", "3,3,inf", "3,3,1.1", "3,3"])
def test_bad_history(export, row):
    path = export["training_dir"] / "results.csv"
    path.write_text(path.read_text().replace("3,3,0.2", row))
    with pytest.raises(ValueError):
        importer.import_training(**export)


@pytest.mark.parametrize("field", ["manifest", "ground_truth", "id_map"])
def test_dataset_raw_hash_required(export, field):
    path = export[field]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="hash"):
        importer.import_training(**export)


@pytest.mark.parametrize("problem", ["pilot", "best", "last", "epochs", "amp", "model", "degrees"])
def test_invalid_export(export, problem):
    root = export["training_dir"]
    if problem == "pilot":
        audit = export["export_audit"]
        write_model_meta(audit, dict(read_object(audit), dataset="pilot"))
    elif problem in ("best", "last"):
        (root / f"weights/{problem}.pt").unlink()
    else:
        path = root / "args.yaml"
        args = yaml.safe_load(path.read_text())
        args[problem] = {"epochs": 2, "amp": True, "model": "best.pt", "degrees": 5}[problem]
        path.write_text(yaml.safe_dump(args))
    with pytest.raises(ValueError):
        importer.import_training(**export)
