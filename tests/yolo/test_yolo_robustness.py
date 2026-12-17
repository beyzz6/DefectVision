import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.evaluation import evaluate
from src.evaluation.preflight import preflight
from src.robustness import run as shared
from src.yolo import inference, run
from src.yolo import robustness as adapter
from src.yolo.metadata import write_model_meta
from src.yolo.thresholds import read_object

fixtures = runpy.run_path(str(Path(__file__).with_name("test_yolo_evaluation.py")))
archive = fixtures["archive"]
checkpoint = fixtures["checkpoint"]
SID = "board/001"


def prepare(root, name, sid=SID, mock=True, output=None):
    cfg = read_object(adapter.PROTOCOL)
    row = dict(sample_id=sid, split="test", width=640, height=640)
    gt = dict(row, schema_version=evaluate.SCHEMA_VERSION, is_mock=mock,
              boxes=[dict(bbox=[10, 10, 20, 20], class_id=0)])
    row.update(group_id="board", reference_path="ref.png", annotation_path="a.txt", test_path="src.png")
    selection = dict(seed=42, sample_limit=50, eligible_ids=[sid], excluded_ids=[], selected_ids=[sid])
    return shared.prepare_condition(name, [row], {sid: gt}, selection, cfg, root, output or root / "prepared")


@pytest.fixture
def args(tmp_path):
    image = np.full((640, 640, 3), 100, np.uint8)
    image[50:70, 20:40] = 200
    assert cv2.imwrite(str(tmp_path / "src.png"), image)
    prepare(tmp_path, "clean_subset")
    return dict(input_root=tmp_path / "prepared", data_root=tmp_path, output_root=tmp_path / "out",
                experiment_id="synthetic", condition="clean_subset", real=False)


def official_row(sid=SID, split="test", **changes):
    row = dict(sample_id=sid, split=split, group_id="board", width=640, height=640,
               test_path="original/001.jpg", reference_path="ref.png", annotation_path="a.txt")
    return {**row, **changes}


@pytest.fixture
def real_args(args, archive, checkpoint, monkeypatch):
    path, cfg, info, digest, _ = archive
    model, meta, config = checkpoint
    write_model_meta(meta, dict(info, checkpoints_verified=True, ultralytics_version="8.3.202"))
    decision = dict(read_object(path), seed=cfg["training"]["seed"])
    write_model_meta(path, decision)
    gt = args["input_root"] / "clean_subset/ground_truth.jsonl"
    write_record(gt, dict(read_object(gt), is_mock=False))
    for name in ("shift3", "brightness80"):
        prepare(args["data_root"], name, mock=False)
    monkeypatch.setattr(inference, "_open_model", Mock(side_effect=AssertionError("Unexpected model load")))
    official = args["data_root"] / "official.csv"
    shared.save_manifest([official_row(), official_row("board/002")], official)
    return dict(args, real=True, condition="all", config=config, model_path=model, training_meta=meta,
                official_manifest=official, expected_official_manifest_sha256=evaluate.digest(official),
                decision=path, expected_sha256=digest,
                expected_method_sha256=decision["method_config_sha256"])


def write_record(path, record):
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def score(folder, batch, results, model=None):
    return shared.evaluate_robustness_condition(
        folder, batch / "predictions.jsonl", batch / "experiment.json", results,
        prediction_errors=batch / "errors.jsonl", method_config=batch / "method_config.json", model=model,
    )


@pytest.mark.parametrize("full", [False, True])
def test_full_pipeline(real_args, tmp_path, monkeypatch, full):
    official = real_args["official_manifest"]
    if full:
        rows = shared.load_manifest(official)
        rows.extend([official_row("board/003", "train"), official_row("mock/001", "val", width=32, height=32)])
        shared.save_manifest(rows, official)
        real_args["expected_official_manifest_sha256"] = evaluate.digest(official)
    before = official.read_bytes()
    boxes = SimpleNamespace(xyxy=[[0, 1, 20, 22], [1, 1, 4, 4]], cls=[0, 1], conf=[.9, .8])
    predict = Mock(return_value=[SimpleNamespace(orig_shape=(640, 640), boxes=boxes)])
    loader = Mock(return_value=SimpleNamespace(names=evaluate.CLASSES, predict=predict))
    monkeypatch.setattr(inference, "_open_model", loader)
    clip = Mock(wraps=shared.prepare_roi_predictions)
    monkeypatch.setattr(shared, "prepare_roi_predictions", clip)
    out = adapter.run_robustness(**real_args)
    loader.assert_called_once()
    assert predict.call_count == 3 and not clip.called
    results = tmp_path / "results"
    dirs, records = [], []
    for name, call in zip(adapter.CONDITIONS, predict.call_args_list, strict=True):
        folder, batch = real_args["input_root"] / name, out / name
        meta = read_object(batch / "run_meta.json")
        assert official.read_bytes() == before
        assert meta["official_manifest_sha256"] == evaluate.digest(official)
        assert meta["official_test_count"] == 2 and meta["n_expected"] == 1
        assert meta["manifest_sha256"] == evaluate.digest(folder / "manifest.csv")
        assert meta["decision_sha256"] == evaluate.digest(real_args["decision"])
        assert evaluate.read_manifest(folder / "manifest.csv")[SID]["test_path"] != official_row()["test_path"]
        image = cv2.imread(str(folder / "images/board/001.png"))
        assert np.array_equal(call.kwargs["source"], image)
        config = read_object(batch / "experiment.json")
        assert call.kwargs["conf"] == config["confidence"]
        assert (batch / "method_config.json").read_bytes() == (
            tmp_path / "real/fixture-c1/method_config.json"
        ).read_bytes()
        files = {p.stem: p for p in batch.iterdir() if p.name != "experiment.json"}
        files.update(manifest=folder / "manifest.csv", ground_truth=folder / "ground_truth.jsonl")
        scratch = tmp_path / name
        scratch.mkdir()
        report, _, _ = preflight(files, config, scratch)
        assert report["status"] == "ready", report
        pred = read_object(batch / "predictions.jsonl")
        assert pred["boxes"][0]["bbox"] == [0, 1, 20, 22] and pred["elapsed_ms"] >= 0
        result, meta = score(folder, batch, results, real_args["model_path"])
        dirs.append(result)
        records.append(meta)
        prepared = results / "_prepared" / config["experiment_id"]
        stats = read_object(prepared / "roi_statistics.json")
        assert stats["clipped_count"] == stats["removed_count"] == 1
        clipped = read_object(prepared / "predictions_roi.jsonl")["boxes"]
        assert len(clipped) == 1 and clipped[0]["bbox"] == [8, 8, 20, 22]
        assert read_object(batch / "predictions.jsonl") == pred
    assert clip.call_count == 3
    assert shared.validate_paired_results(records) == [SID]
    write_model_meta(tmp_path / "k1.json", {"variant": "K1"})
    for name in adapter.CONDITIONS:
        folder = real_args["input_root"] / name
        config = read_object(out / name / "experiment.json")
        classical = dict(config, experiment_id=f"K1-{name}", method="K1", prediction_kind="classical",
                         method_config_sha256=evaluate.digest(tmp_path / "k1.json"), model_sha256=None)
        write_model_meta(tmp_path / "classical.json", classical)
        pred = read_object(out / name / "predictions.jsonl")
        write_record(tmp_path / "k1.jsonl", dict(pred, method="K1", boxes=[]))
        result, _ = shared.evaluate_robustness_condition(
            folder, tmp_path / "k1.jsonl", tmp_path / "classical.json", results,
            method_config=tmp_path / "k1.json",
        )
        dirs.append(result)
    summary = shared.combine_robustness_results(dirs, tmp_path / "combined")
    assert len(summary.read_text().splitlines()) == 13


@pytest.mark.parametrize("key,value", [
    ("condition", "clean"), ("dx", 3), ("dy", 3), ("brightness_factor", .8),
    ("roi", [0, 0, 640, 640]), ("seed", 1), ("sample_limit", 51), ("selected_ids", []),
    ("selected_ids", [SID, SID]), ("selected_ids", ["other"]), ("parent_sample_id", {SID: "other"}),
    ("input_policy", {}), ("eligible_ids", []), ("excluded_ids", [SID]), ("dataset", "pilot"),
    ("is_mock", False), ("dx", False), ("selected_ids", list(map(str, range(51)))),
])
def test_metadata(args, key, value):
    path = args["input_root"] / "clean_subset/condition.json"
    data = read_object(path)
    if key == "selected_ids":
        data.update(eligible_ids=value, parent_sample_id={i: i for i in value})
    write_model_meta(path, dict(data, **{key: value}))
    with pytest.raises(ValueError):
        adapter.run_robustness(**args)


@pytest.mark.parametrize("change", ["train", "val", "missing_gt", "mock", "wrong_id", "wrong_size",
                                    "wrong_path", "escape", "outside", "windows", "reference"])
def test_bad_inputs(args, change):
    folder = args["input_root"] / "clean_subset"
    gt = folder / "ground_truth.jsonl"
    row = shared.load_manifest(folder / "manifest.csv")[0]
    if change in ("train", "val"):
        row["split"] = change
        write_record(gt, dict(read_object(gt), split=change))
    elif change == "missing_gt":
        gt.write_bytes(b"")
    elif change == "mock":
        write_record(gt, dict(read_object(gt), is_mock=False))
    elif change == "wrong_id":
        write_record(gt, dict(read_object(gt), sample_id="wrong"))
    elif change == "wrong_size":
        row["height"] = 600
    elif change == "reference":
        row["reference_path"] = "../ref.png"
    else:
        row["test_path"] = dict(wrong_path="src.png", escape="../images/board/001.png",
                                outside=(args["data_root"].parent / "001.png").as_posix(),
                                windows=r"C:\other\001.png")[change]
    shared.save_manifest([row], folder / "manifest.csv")
    with pytest.raises(ValueError):
        adapter.run_robustness(**args)


@pytest.mark.parametrize("issue", ["missing", "corrupt", "size", "predict"])
def test_incomplete(args, issue, monkeypatch):
    folder = args["input_root"] / "clean_subset"
    image = folder / "images/board/001.png"
    if issue == "missing":
        image.unlink()
    elif issue == "corrupt":
        image.write_bytes(b"bad")
    elif issue == "size":
        assert cv2.imwrite(str(image), np.zeros((32, 32), np.uint8))
    else:
        monkeypatch.setattr(run, "mock_predict", Mock(side_effect=RuntimeError("failed")))
    batch = adapter.run_robustness(**args) / "clean_subset"
    meta = read_object(batch / "run_meta.json")
    assert not meta["complete"] and meta["n_errors"] == 1 and meta["n_processed"] == 0
    assert not (batch / "predictions.jsonl").read_bytes()
    assert read_object(batch / "errors.jsonl")["status"] == "error"
    assert score(folder, batch, args["data_root"] / "results")[1]["status"] == "incomplete"


def test_relative_mock_empty_and_overwrite(args, monkeypatch):
    path = args["input_root"] / "clean_subset/manifest.csv"
    row = shared.load_manifest(path)[0]
    for key in ("reference_path", "test_path", "annotation_path"):
        row[key] = Path(row[key]).relative_to(args["data_root"]).as_posix()
    shared.save_manifest([row], path)
    before = path.read_bytes()
    monkeypatch.setattr(run, "mock_predict", lambda image: [])
    batch = adapter.run_robustness(**args) / "clean_subset"
    pred = read_object(batch / "predictions.jsonl")
    assert pred["is_mock"] and pred["elapsed_ms"] is None and pred["boxes"] == []
    assert pred["status"] == "ok" and read_object(batch / "run_meta.json")["complete"]
    with pytest.raises(FileExistsError):
        adapter.run_robustness(**args)
    assert path.read_bytes() == before and read_object(batch / "predictions.jsonl") == pred


def test_different_ids(args):
    prepare(args["data_root"], "shift3", "board/002")
    with pytest.raises(ValueError, match="Different sample"):
        adapter.run_robustness(**args)


def test_redirected_image(args, monkeypatch):
    target = args["input_root"] / "clean_subset/images/board/001.png"
    resolve = Path.resolve

    def redirected(path, *positional, **kwargs):
        if path == target:
            return args["data_root"].parent / "outside.png"
        return resolve(path, *positional, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirected)
    with pytest.raises(ValueError, match="Unsafe path"):
        adapter.run_robustness(**args)


@pytest.mark.parametrize("case, message", [
    ("missing_arg", "official-manifest"), ("missing_file", "official.csv"),
    ("missing_hash", "expected-official"), ("bad_hash", "SHA256 mismatch"),
    ("invalid_hash", "expected-official"), ("unknown", "not in official test"),
    ("train", "not in official test"), ("val", "not in official test"),
    ("conflict", "archived splits"), ("duplicate", "duplicate sample_id"),
    ("empty", "Empty official"), ("width", "official width"), ("height", "official height"),
    ("group_id", "official group_id"), ("last_condition", "brightness80: official group_id"),
])
def test_official_rejection(real_args, case, message):
    path = real_args["official_manifest"]
    rows = [official_row(), official_row("board/002")]
    if case == "missing_arg":
        real_args.pop("official_manifest")
    elif case == "missing_file":
        path.unlink()
    elif case == "missing_hash":
        real_args.pop("expected_official_manifest_sha256")
    elif case in ("bad_hash", "invalid_hash"):
        real_args["expected_official_manifest_sha256"] = ("0" if case == "bad_hash" else "z") * 64
    elif case == "last_condition":
        manifest = real_args["input_root"] / "brightness80/manifest.csv"
        shared.save_manifest([dict(shared.load_manifest(manifest)[0], group_id="other")], manifest)
    else:
        if case == "unknown":
            rows.pop(0)
        elif case in ("train", "val"):
            rows[0]["split"] = case
        elif case == "conflict":
            rows.append(official_row("mock/001"))
        elif case == "duplicate":
            rows.append(official_row())
        elif case == "empty":
            rows = [official_row(split="train")]
        else:
            rows[0][case] = "other" if case == "group_id" else 320
        shared.save_manifest(rows, path)
        real_args["expected_official_manifest_sha256"] = evaluate.digest(path)
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        adapter.run_robustness(**real_args)
    inference._open_model.assert_not_called()
    assert not real_args["output_root"].exists()


@pytest.mark.parametrize("key", ["official_manifest", "expected_official_manifest_sha256"])
def test_mock_rejects_official_inputs(args, key):
    with pytest.raises(ValueError, match="Mock mode cannot accept official"):
        adapter.run_robustness(**args, **{key: "a" * 64})
    assert not args["output_root"].exists()


@pytest.mark.parametrize("flag", ["--official-manifest", "--expected-official-manifest-sha256"])
def test_cli_requires_official_inputs(real_args, monkeypatch, capsys, flag):
    argv = ["predict", "--real"]
    for key, value in real_args.items():
        option = "--" + key.replace("_", "-")
        if key not in ("real", "config") and option != flag:
            argv.extend([option, str(value)])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        adapter.main()
    assert exc.value.code == 2 and flag in capsys.readouterr().err
    inference._open_model.assert_not_called()
    assert not real_args["output_root"].exists()


def test_archived_validation_id_cannot_be_relabelled(real_args):
    root = real_args["data_root"]
    real_args.update(input_root=root / "alternate", condition="clean_subset")
    real_args["input_root"].mkdir()
    prepare(root, "clean_subset", "mock/001", mock=False,
            output=real_args["input_root"])
    with pytest.raises(ValueError, match="archived splits"):
        adapter.run_robustness(**real_args)


@pytest.mark.parametrize("case", ["hash", "method", "missing", "mock", "confidence", "pilot",
                                  "unverified", "candidate", "changed", "mock_mode"])
def test_locks(real_args, case):
    decision = real_args["decision"]
    meta = real_args["training_meta"]
    if case == "hash":
        real_args["expected_sha256"] = "0" * 64
    elif case == "method":
        real_args["expected_method_sha256"] = "0" * 64
    elif case == "missing":
        decision.unlink()
    elif case == "mock":
        write_model_meta(decision, dict(read_object(decision), is_mock=True))
    elif case == "confidence":
        write_model_meta(decision, dict(read_object(decision), selected_confidence=.5))
    elif case == "pilot":
        write_model_meta(meta, dict(read_object(meta), work_type="pilot"))
    elif case == "unverified":
        write_model_meta(meta, dict(read_object(meta), checkpoints_verified=False))
    elif case == "candidate":
        (decision.parent / "real/fixture-c3/predictions.jsonl").write_bytes(b"")
    elif case == "changed":
        real_args["model_path"].write_bytes(b"changed")
    else:
        real_args["real"] = False
        real_args.pop("official_manifest")
        real_args.pop("expected_official_manifest_sha256")
    with pytest.raises((ValueError, FileNotFoundError)):
        adapter.run_robustness(**real_args)
    inference._open_model.assert_not_called()
    assert not real_args["output_root"].exists()


@pytest.mark.parametrize("extra", [[], ["--mock", "--real"], ["--mock", "--condition", "clean"], ["--real"]])
def test_cli(args, monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", [
        "predict", "--data-root", str(args["data_root"]), "--input-root", str(args["input_root"]),
        "--experiment-id", "cli", *extra,
    ])
    with pytest.raises(SystemExit) as exc:
        adapter.main()
    assert exc.value.code == 2
