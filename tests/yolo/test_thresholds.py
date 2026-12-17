import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.evaluation import evaluate
from src.yolo import thresholds as th
from src.yolo import run
from src.yolo.config import load_config
from src.yolo.inference import detect
from src.yolo.metadata import write_model_meta
from src.yolo.weights import calculate_sha256


@pytest.fixture
def sweep(tmp_path):
    root = tmp_path / "package"
    (root / "images/train").mkdir(parents=True)
    folder = root / "images/val"
    folder.mkdir()
    assert cv2.imwrite(str(folder / "mock__001.jpg"), np.zeros((640, 640), np.uint8))
    (root / "export_audit.json").write_text('{"dataset":"yolo_train_val"}')
    (root / "data.yaml").write_text(
        "train: images/train\nval: images/val\nnames: " + json.dumps(evaluate.CLASSES)
    )
    (root / "id_map.csv").write_text("sample_id,stem,split\nmock/001,mock__001,val\n")
    fixture = Path(__file__).resolve().parents[2] / "fixtures/mock/evaluation"
    for name in ("manifest.csv", "ground_truth.jsonl"):
        (root / name).write_bytes((fixture / name).read_bytes())
    config = root / "source.json"
    write_model_meta(config, load_config())
    return dict(manifest=root / "manifest.csv", ground_truth=root / "ground_truth.jsonl",
                data_root=root, experiment_id="synthetic", config=config, output_root=tmp_path, is_mock=True)


@pytest.mark.parametrize("values", [[], [0.5, 0.5], [-0.1], [1.2], [True], [None], [np.nan], [np.inf]])
def test_invalid_candidates(values):
    with pytest.raises(ValueError):
        th.candidates({"validation": {"confidence_candidates": values}})


@pytest.mark.parametrize(("counts", "winner"), [
    ([(1, 4, 0), (1, 0, 0)], 1),
    ([(1, 0, 1), (2, 2, 0)], 1),
    ([(0, 3, 1), (0, 1, 1)], 1),
    ([(0, 0, 0), (0, 0, 0)], 0),
    ([(10**18, 1, 0), (10**18, 0, 0)], 1),
])
def test_exact_ranking(counts, winner):
    rows = [dict(tp=t, fp=p, fn=n) for t, p, n in counts]
    assert th.select_best(rows) is rows[winner]


@pytest.mark.parametrize("split", ["train", "test"])
def test_split_before_io(split):
    with pytest.raises(ValueError, match="val"):
        th.run_sweep(manifest=None, ground_truth=None, data_root=None, experiment_id="x", split=split)


def test_mock_sweep_and_outputs(sweep, monkeypatch):
    scorer = Mock(wraps=evaluate.score_images)
    monkeypatch.setattr(evaluate, "score_images", scorer)
    before = calculate_sha256(sweep["config"])
    out = th.run_sweep(**sweep)
    decision = th.read_object(out / "threshold_decision.json")
    assert decision["is_mock"] is True and decision["complete"] is True
    assert decision["source_config_sha256"] == before == calculate_sha256(sweep["config"])
    assert decision["ground_truth_sha256"] == calculate_sha256(sweep["ground_truth"])
    values = load_config()["validation"]["confidence_candidates"]
    assert decision["selected_confidence"] == values[0]
    assert scorer.call_count == len(values)
    assert all(call.args[3:5] == (0.5, True) for call in scorer.call_args_list)
    with (out / "threshold_candidates.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [float(r["confidence"]) for r in rows] == values
    assert len({r["experiment_id"] for r in rows}) == len(values)
    for row in decision["candidates"]:
        folder = out / "mock" / row["experiment_id"]
        assert row["method_config_sha256"] == calculate_sha256(folder / "method_config.json")
        assert row["n_images"] == row["tp"] == 1 and row["n_errors"] == 0
        assert evaluate.read_jsonl(folder / "predictions.jsonl")["mock/001"]["is_mock"] is True
    with pytest.raises(FileExistsError):
        th.run_sweep(**sweep)


def test_config_candidates_and_no_match(sweep):
    config = load_config()
    config["validation"]["confidence_candidates"] = [0.95, 0.4]
    write_model_meta(sweep["config"], config)
    result = th.read_object(th.run_sweep(**sweep) / "threshold_decision.json")
    assert result["selected_confidence"] == 0.4
    assert result["candidates"][0]["mean_matched_iou"] is None


def test_adapter_to_decision_reuses_model(sweep, monkeypatch):
    calls = []

    def predict(**kwargs):
        calls.append(kwargs)
        scores = np.array([0.45, 0.3])
        keep = scores > kwargs["conf"]
        boxes = SimpleNamespace(
            xyxy=np.array([[100, 100, 120, 120], [0, 0, 10, 10]])[keep],
            cls=np.array([2, 5])[keep], conf=scores[keep],
        )
        return [SimpleNamespace(orig_shape=(640, 640), boxes=boxes)]

    model = SimpleNamespace(names=dict(enumerate(evaluate.CLASSES)), predict=predict)
    loader = Mock(return_value=(model, None))
    monkeypatch.setattr(th, "load_model", loader)

    def synthetic_batch(**kwargs):
        loaded, _ = kwargs["_model_loader"]("synthetic", None)
        cfg = th.effective_config(load_config(kwargs["config"]), kwargs["confidence"])
        monkeypatch.setattr(run, "mock_predict", lambda image: detect(image, loaded, cfg))
        return run.run_batch(**kwargs)

    monkeypatch.setattr(th, "run_batch", synthetic_batch)
    result = th.read_object(th.run_sweep(**sweep) / "threshold_decision.json")
    assert result["is_mock"] and result["selected_confidence"] == 0.35
    assert [c["conf"] for c in calls] == result["confidence_candidates"]
    assert all(c["iou"] == 0.5 and c["max_det"] == 300 for c in calls)
    assert [r["fp"] for r in result["candidates"]] == [1, 1, 0, 0]
    assert [r["fn"] for r in result["candidates"]] == [0, 0, 0, 1]
    loader.assert_called_once()


@pytest.mark.parametrize("problem", [
    "model_sha256", "manifest_sha256", "source_config_sha256", "method_config_sha256",
    "is_mock", "complete", "config", "missing", "different_id", "error", "duplicate", "changed_gt",
])
def test_inconsistent_delivery_never_selects(sweep, problem, monkeypatch):
    original = th.run_batch

    def broken(**kwargs):
        folder = original(**kwargs)
        if not kwargs["experiment_id"].endswith("-c2"):
            return folder
        meta = th.read_object(folder / "run_meta.json")
        predictions = folder / "predictions.jsonl"
        record = json.loads(predictions.read_text())
        if problem == "missing":
            predictions.write_text("")
        elif problem == "different_id":
            predictions.write_text(json.dumps(dict(record, sample_id="mock/999")))
        elif problem == "duplicate":
            predictions.write_bytes(predictions.read_bytes() * 2)
        elif problem == "error":
            predictions.write_text(json.dumps(dict(record, status="error", boxes=[])))
        elif problem == "changed_gt":
            with sweep["ground_truth"].open("a") as stream:
                stream.write("\n")
        elif problem == "config":
            meta["config"]["inference"]["iou"] = 0.8
        else:
            meta[problem] = False if problem in ("is_mock", "complete") else "a" * 64
        write_model_meta(folder / "run_meta.json", meta)
        return folder

    monkeypatch.setattr(th, "run_batch", broken)
    with pytest.raises(ValueError):
        th.run_sweep(**sweep)
    path = sweep["output_root"] / "mock/thresholds/synthetic/threshold_decision.json"
    assert th.read_object(path)["complete"] is False
    assert not path.with_name("threshold_candidates.csv").exists()


@pytest.mark.parametrize("problem", ["duplicate", "empty", "mixed", "missing_gt", "unsafe"])
def test_bad_inputs(sweep, problem):
    manifest = sweep["manifest"]
    gt = sweep["ground_truth"]
    if problem == "duplicate":
        with manifest.open("a") as stream:
            stream.write("\n" + manifest.read_text().splitlines()[1])
    elif problem == "empty":
        manifest.write_text(manifest.read_text().splitlines()[0])
    elif problem == "mixed":
        gt.write_text(json.dumps(dict(json.loads(gt.read_text()), is_mock=False)))
    elif problem == "missing_gt":
        gt.write_text("")
    else:
        sweep["experiment_id"] = "../bad"
    with pytest.raises(ValueError):
        th.run_sweep(**sweep)


def test_explicit_cli_opt_in(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["thresholds", "--split", "test"])
    with pytest.raises(SystemExit) as exc:
        th.cli(th.run_sweep)
    assert exc.value.code == 2 and "invalid choice" in capsys.readouterr().err
