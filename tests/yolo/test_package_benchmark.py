import json
import os
import runpy
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from src.yolo import package_benchmark as package
from src.yolo.metadata import write_model_meta

fixtures = runpy.run_path(str(Path(__file__).with_name("test_yolo_evaluation.py")))
archive = fixtures["archive"]
checkpoint = fixtures["checkpoint"]


@pytest.fixture
def inputs(archive, checkpoint, tmp_path):
    decision, cfg, info, digest, _ = archive
    model, meta, config = checkpoint
    write_model_meta(meta, dict(info, checkpoints_verified=True, ultralytics_version="8.3.202",
                               best_checkpoint="Z:/absent/training/best.pt"))
    write_model_meta(decision, dict(package.read_object(decision), seed=cfg["training"]["seed"]))
    return dict(config=config, model_path=model, training_meta=meta, decision=decision,
                expected_sha256=digest, output=tmp_path / "bundle.zip")


@pytest.fixture
def extracted(inputs, tmp_path):
    output = package.build_package(**inputs)
    root = tmp_path / "moved" / "portable package"
    with zipfile.ZipFile(output) as bundle:
        assert bundle.testzip() is None
        bundle.extractall(root)
    return root


def test_standalone_verification(extracted, inputs):
    cfg, locked = package.verify_package(extracted)
    assert cfg["inference"]["confidence"] == locked["selected_confidence"]
    names = package.read_object(extracted / "package.json")["files"]
    assert len([n for n in names if n.endswith("predictions.jsonl")]) == len(locked["candidates"])
    assert not any(n.endswith(("last.pt", ".png", ".jpg", ".pyc")) or ".venv" in n for n in names)
    assert not any(n.startswith(("src/classical/", "src/robustness/", "app/", "docs/prd/")) for n in names)
    with pytest.raises(ValueError, match="new"):
        package.build_package(**inputs)
    for name in ("model_path", "decision", "training_meta", "config"):
        inputs[name].unlink()
    shutil.rmtree(inputs["decision"].parent / "real")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-B", "-m", "src.yolo.package_benchmark", "verify", "--root", "."],
        cwd=extracted, capture_output=True, text=True, check=True, env=env,
    )
    assert json.loads(result.stdout)["verified"] is True
    subprocess.run(
        [sys.executable, "-B", "-c",
         "from pathlib import Path; from src.yolo import benchmark, inference, run; "
         "assert benchmark.ROOT == Path.cwd(); assert callable(inference.detect) and callable(run.read_image)"],
        cwd=extracted, env=env, check=True,
    )


@pytest.mark.parametrize("issue", ["missing", "changed", "inventory", "config", "checkpoint", "prediction"])
def test_package_integrity(extracted, issue):
    index = extracted / "package.json"
    record = package.read_object(index)
    if issue == "missing":
        (extracted / "src/yolo/inference.py").unlink()
    elif issue == "changed":
        (extracted / "requirements/yolo.txt").write_text("altered")
    elif issue == "inventory":
        del record["files"]["src/yolo/benchmark.py"]
        write_model_meta(index, record)
    else:
        name = {"config": "model/config.json", "checkpoint": "model/best.pt",
                "prediction": "validation/real/fixture-c2/predictions.jsonl"}[issue]
        (extracted / name).write_bytes(b"changed")
    with pytest.raises(ValueError):
        package.verify_package(extracted)


@pytest.mark.parametrize("issue", ["confidence", "mock", "pilot", "sha", "verified", "missing", "config"])
def test_reject_before_packaging(inputs, issue):
    decision, meta = inputs["decision"], inputs["training_meta"]
    if issue == "confidence":
        write_model_meta(decision, dict(package.read_object(decision), selected_confidence=0.7))
    elif issue == "mock":
        write_model_meta(decision, dict(package.read_object(decision), is_mock=True))
    elif issue == "pilot":
        write_model_meta(meta, dict(package.read_object(meta), work_type="pilot"))
    elif issue == "verified":
        write_model_meta(meta, dict(package.read_object(meta), checkpoints_verified=False))
    elif issue == "sha":
        inputs["expected_sha256"] = "a" * 64
    elif issue == "missing":
        inputs["model_path"].unlink()
    else:
        cfg = package.read_object(inputs["config"])
        cfg["inference"]["iou"] = 0.2
        write_model_meta(inputs["config"], cfg)
    with pytest.raises(ValueError):
        package.build_package(**inputs)
    assert not inputs["output"].exists()
