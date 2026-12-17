import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.evaluation.evaluate import CLASSES
from src.yolo import inference
from src.yolo.config import ConfigError, load_config
from src.yolo.weights import calculate_sha256


@pytest.fixture
def config():
    cfg = load_config()
    cfg["inference"]["confidence"] = 0.35
    return cfg


@pytest.fixture
def model():
    boxes = SimpleNamespace(
        xyxy=torch.tensor([[0, 0.25, 900, 320]], requires_grad=True),
        cls=torch.tensor([2.0]), conf=torch.tensor([0.875]),
    )
    result = SimpleNamespace(orig_shape=(320, 900), boxes=boxes)
    return SimpleNamespace(names=dict(enumerate(CLASSES)), predict=Mock(return_value=[result]))


@pytest.fixture
def image():
    return np.full((320, 900, 3), [11, 22, 33], dtype=np.uint8)


def test_weight_checks_precede_loader(tmp_path, monkeypatch, model):
    path = tmp_path / "best.pt"
    loader = Mock(return_value=model)
    monkeypatch.setattr(inference, "_open_model", loader)
    with pytest.raises(inference.ModelUnavailableError, match="model_unavailable"):
        inference.load_model(path)
    path.touch()
    with pytest.raises(ValueError, match="empty"):
        inference.load_model(path)
    path.write_bytes(b"fixture")
    for digest, reason in [("bad", "invalid_expected_hash"), ("0" * 64, "hash_mismatch")]:
        with pytest.raises(ValueError, match=reason):
            inference.load_model(path, digest)
    loader.assert_not_called()
    loaded, weight = inference.load_model(path, calculate_sha256(path))
    assert loaded is model and weight.status == "valid"
    loader.assert_called_once_with(path.resolve())
    loader.side_effect = EOFError("corrupt")
    with pytest.raises(RuntimeError, match="corrupt"):
        inference.load_model(path)


@pytest.mark.parametrize("names", [CLASSES[::-1], ["coco"] * 80])
def test_wrong_checkpoint_classes(tmp_path, monkeypatch, model, names):
    path = tmp_path / "bad.pt"
    path.write_bytes(b"fixture")
    model.names = names
    monkeypatch.setattr(inference, "_open_model", lambda _: model)
    with pytest.raises(ValueError, match="PCB classes"):
        inference.load_model(path)


@pytest.mark.parametrize("gray", [False, True])
def test_original_coordinates_color_and_options(image, model, config, gray):
    if gray:
        image = image[:, :, 1]
    before = image.copy()
    boxes = inference.detect(image, model, config)
    assert json.loads(json.dumps(boxes, allow_nan=False)) == [
        {"bbox": [0.0, 0.25, 900.0, 320.0], "class_id": 2, "confidence": 0.875}
    ]
    assert type(boxes[0]["class_id"]) is int
    kwargs = model.predict.call_args.kwargs.copy()
    source = kwargs.pop("source")
    assert source.shape == (320, 900, 3)
    assert source[0, 0].tolist() == ([22] * 3 if gray else [11, 22, 33])
    source[:] = 0
    np.testing.assert_array_equal(image, before)
    assert kwargs == dict(device="cpu", imgsz=640, iou=0.5, conf=0.35,
                          max_det=300, verbose=False, save=False)


def test_multiple_empty_and_unavailable(image, model, config):
    result = model.predict.return_value[0]
    result.boxes = SimpleNamespace(xyxy=np.array([[1, 2, 3, 4]] * 2),
                                   cls=[0, 5], conf=[0.7, 1])
    assert [b["class_id"] for b in inference.detect(image, model, config)] == [0, 5]
    result.boxes = SimpleNamespace(xyxy=np.empty((0, 4)), cls=[], conf=[])
    assert inference.detect(image, model, config) == []
    with pytest.raises(inference.ModelUnavailableError):
        inference.detect(image, None, config)
    with pytest.raises(ValueError, match="predict"):
        inference.detect(image, object(), config)
    result.orig_shape = (640, 640)
    with pytest.raises(ValueError, match="orig_shape"):
        inference.detect(image, model, config)
    model.predict.return_value = []
    with pytest.raises(ValueError, match="one result"):
        inference.detect(image, model, config)


@pytest.mark.parametrize("bad", [
    None, np.zeros((2, 3)), *[np.zeros(shape, np.uint8) for shape in
                              [(0, 2), (2, 0), (2,), (2, 2, 1), (2, 2, 4), (1, 2, 2, 3)]],
])
def test_invalid_input(bad, model, config):
    with pytest.raises(ValueError):
        inference.detect(bad, model, config)
    model.predict.assert_not_called()


def test_invalid_config(image, model, config):
    for invalid in [None, {}, load_config()]:
        with pytest.raises(ConfigError):
            inference.detect(image, model, invalid)
    for value in [False, -1, 1.1, np.nan, np.inf]:
        config["inference"]["confidence"] = value
        with pytest.raises(ConfigError, match="confidence"):
            inference.detect(image, model, config)
    model.predict.assert_not_called()


@pytest.mark.parametrize(("field", "value"), [
    ("cls", [-1]), ("cls", [6]), ("cls", [2.5]), ("cls", [np.nan]),
    ("conf", [np.nan]), ("conf", [np.inf]), ("conf", [1.01]), ("conf", [-0.1]),
    ("conf", []), ("cls", [[1]]), ("xyxy", [[1, 2, 3]]),
    ("xyxy", [[-1, 0, 2, 2]]), ("xyxy", [[0, 0, 901, 320]]),
    ("xyxy", [[0, 0, 1, 321]]), ("xyxy", [[2, 0, 1, 2]]),
    ("xyxy", [[1, 2, 3, 2]]), ("xyxy", [[np.nan, 1, 2, 3]]),
    ("xyxy", [[0, 0, np.inf, 5]]),
])
def test_invalid_results(image, model, config, field, value):
    setattr(model.predict.return_value[0].boxes, field, value)
    with pytest.raises(ValueError):
        inference.detect(image, model, config)
