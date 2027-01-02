import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.yolo.training import (
    build_training_args,
    is_cuda_oom,
    run_training,
    select_best_validation_epoch,
)
from src.yolo.weights import calculate_sha256


def test_training_args_from_config(tmp_path):
    args = build_training_args("full", tmp_path / "data.yaml")
    assert args["imgsz"] == 640
    assert args["batch"] == 8
    assert args["epochs"] == 30
    assert args["seed"] == 42
    assert args["val"] is True
    assert "split" not in args


def test_pilot_epoch_limit():
    with pytest.raises(ValueError):
        build_training_args("pilot", "data.yaml", epochs=5)


def test_test_split_is_not_used():
    args = build_training_args("full", "data.yaml")
    assert "split" not in args
    assert args["val"] is True
    assert "test" not in str(args["data"]).lower()


def test_cuda_oom_detection():
    assert is_cuda_oom(RuntimeError("CUDA out of memory"))
    assert not is_cuda_oom(RuntimeError("Invalid argument"))


def test_best_validation_selection(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text("epoch,metrics/mAP50-95\n1,0.10\n2,0.25\n", encoding="utf-8")
    selected = select_best_validation_epoch(path)
    assert selected == {"epoch": 2, "map50_95": 0.25}


@pytest.fixture
def case(tmp_path, monkeypatch, request):
    create = runpy.run_path(str(Path(__file__).with_name("test_dataset.py")))[
        "create_package"
    ]
    train_val = getattr(request, "param", "full") == "yolo_train_val"
    root = create(tmp_path, train_val=train_val)
    gt = tmp_path / "ground_truth.jsonl"
    if not train_val:
        gt.write_text("{}\n")
    audit = root / "export_audit.json"
    info = json.loads(audit.read_text())
    info.update(
        ground_truth_sha256=calculate_sha256(gt), visual_review={"status": "passed"}
    )
    audit.write_text(json.dumps(info))
    weight = tmp_path / "yolo11n.pt"
    weight.write_bytes(b"mock")
    monkeypatch.setattr(
        "src.yolo.preflight.collect_environment",
        lambda: {"ultralytics_version": "8.3.202", "cuda_available": False},
    )
    for module in ("torch", "torchvision", "ultralytics"):
        monkeypatch.setitem(
            sys.modules,
            module,
            SimpleNamespace(
                YOLO=Model,
                __version__="mock",
                cuda=SimpleNamespace(is_available=lambda: False),
            ),
        )
    return {
        "work_type": "full",
        "data_root": root,
        "output_root": tmp_path / "runs",
        "weight_path": weight,
        "manifest_path": tmp_path / "manifest.csv",
        "ground_truth_path": gt,
        "teacher_approved": True,
        "local_root": tmp_path / "work",
        "epochs": 3,
        "run_id": "example",
    }


class Model:
    def __init__(self, interrupt=False):
        self.callbacks = {}
        self.interrupt = interrupt

    def add_callback(self, key, fn):
        self.callbacks[key] = fn

    def train(self, **args):
        spec = yaml.safe_load(Path(args["data"]).read_text())
        assert "test" not in spec and not (Path(spec["path"]) / "images/test").exists()
        assert (Path(spec["path"]) / "images/train/train_001.jpg").is_file()
        self.save_dir = Path(args["project"]) / args["name"]
        self.trainer = self
        weights = self.save_dir / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        (self.save_dir / "args.yaml").write_text("epochs: 3")
        rows = self.save_dir / "results.csv"
        if not args["resume"]:
            rows.write_text("epoch,metrics/mAP50-95(B)\n")
        for i in range(1 if args["resume"] else 0, 3):
            self.epoch = i
            self.callbacks["on_train_epoch_start"](self)
            self.fitness = [0.1, 0.5, 0.2][i]
            self.best_fitness = max(0.1, self.fitness) if i < 2 else 0.5
            self.metrics = {"metrics/mAP50-95(B)": self.fitness}
            with rows.open("a") as f:
                f.write(f"{i + 1},{self.fitness}\n")
            (weights / "last.pt").write_bytes(bytes([i]))
            if i < 2:
                (weights / "best.pt").write_bytes(bytes([i]))
            self.callbacks["on_model_save"](self)
            if self.interrupt:
                raise KeyboardInterrupt


@pytest.mark.parametrize("case", ["full", "yolo_train_val"], indirect=True)
def test_training_blocked_when_preflight_fails(case):
    case.pop("teacher_approved")
    result = run_training(**case, model_loader=lambda path: pytest.fail("loaded"))
    assert result["status"] == "failed"
    assert result["preflight"]["issues"] == ["Instructor approval is required for full training"]
    assert not case["output_root"].exists()


def test_end_to_end_mock_training(case):
    result = run_training(**case, model_loader=lambda p: Model())
    path = Path(result["metadata"])
    data = json.loads(path.read_text())
    assert data["status"] == "completed"
    assert data["best_validation_epoch"] == 2
    assert data["completed_epochs"] == 3
    assert data["first_three_mean_seconds"] >= 0
    assert (path.parent / data["best_checkpoint"]).read_bytes() == bytes([1])
    with pytest.raises(ValueError):
        run_training(**case, resume=True)


def test_mock_training_oom_fallback(case):
    batches = []

    class Fallback(Model):
        def train(self, **kwargs):
            batches.append(kwargs["batch"])
            if len(batches) == 1:
                raise RuntimeError("CUDA out of memory")
            super().train(**kwargs)

    result = run_training(**case, model_loader=lambda p: Fallback())
    assert batches == [8, 4]
    assert json.loads(Path(result["metadata"]).read_text())["actual_batch"] == 4


@pytest.mark.parametrize("broken", [True, False])
@pytest.mark.parametrize("case", ["full", "yolo_train_val"], indirect=True)
def test_resume_after_interruption(case, broken):
    with pytest.raises(KeyboardInterrupt):
        run_training(**case, model_loader=lambda p: Model(True))
    path = case["output_root"] / "full/example/model_meta.json"
    info = json.loads(path.read_text())
    assert info["status"] == "interrupted"
    assert info["manifest_sha256"] == calculate_sha256(case["manifest_path"])
    assert info["ground_truth_sha256"] == calculate_sha256(case["ground_truth_path"])
    last = path.parent / info["last_checkpoint"]
    if broken:
        last.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="checkpoint_hash_mismatch"):
            run_training(**case, resume=True)
    else:
        loaded = []
        run_training(
            **case,
            resume=True,
            model_loader=lambda p: loaded.append(Path(p)) or Model(),
        )
        assert loaded == [last]
        assert json.loads(path.read_text())["completed_epochs"] == 3


@pytest.mark.parametrize(
    "error,expected", [("CUDA out of memory", 2), ("invalid data", 1)]
)
def test_retry_limit(case, error, expected):
    calls = []

    class Broken(Model):
        def train(self, **kw):
            calls.append(kw["batch"])
            raise RuntimeError(error)

    with pytest.raises(RuntimeError, match=error):
        run_training(**case, model_loader=lambda p: Broken())
    assert len(calls) == expected
    assert (
        json.loads((case["output_root"] / "full/example/model_meta.json").read_text())[
            "status"
        ]
        == "failed"
    )


def test_missing_outputs(case):
    class Empty(Model):
        def train(self, **kwargs):
            self.trainer = SimpleNamespace(save_dir=case["output_root"])

    with pytest.raises(ValueError, match="Incomplete"):
        run_training(**case, model_loader=lambda p: Empty())


def test_repeated_run(case):
    run_training(**case, model_loader=lambda p: Model())
    assert (
        run_training(**case, model_loader=lambda p: pytest.fail())["status"] == "failed"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("manifest_path", "missing"),
        ("ground_truth_path", "missing"),
        ("expected_weight_sha256", "0" * 64),
        ("device", "cuda:0"),
    ],
)
def test_block_before_load(case, field, value):
    case[field] = value
    assert (
        run_training(**case, model_loader=lambda p: pytest.fail())["status"] == "failed"
    )


def test_pending_visual_review(case):
    path = case["data_root"] / "export_audit.json"
    audit = json.loads(path.read_text())
    audit["visual_review"]["status"] = "pending"
    path.write_text(json.dumps(audit))
    assert (
        run_training(**case, model_loader=lambda p: pytest.fail())["status"] == "failed"
    )


def test_missing_copy_preserves_saved_file(case, monkeypatch):
    import shutil

    from src.yolo.checkpoints import persist_checkpoint

    dest = case["data_root"].parent / "old.pt"
    dest.write_bytes(b"safe")

    def fail(*args):
        raise OSError("copy failed")

    monkeypatch.setattr(shutil, "copy2", fail)
    assert persist_checkpoint(case["weight_path"], dest)["status"] == "failed"
    assert dest.read_bytes() == b"safe"
