import numpy as np
import pytest

from src.yolo.smoke import create_synthetic_pcb, mock_predict, run_mock_smoke, run_real_weight_smoke


def test_synthetic_size():
    bgr, gray = create_synthetic_pcb()
    assert bgr.shape == (640, 640, 3)
    assert gray.shape == (640, 640)


def test_synthetic_dtype():
    bgr, gray = create_synthetic_pcb()
    assert bgr.dtype == np.uint8
    assert gray.dtype == np.uint8


def test_deterministic():
    first = create_synthetic_pcb(seed=7)
    second = create_synthetic_pcb(seed=7)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_bgr_and_gray():
    bgr, gray = create_synthetic_pcb()
    assert bgr.ndim == 3
    assert gray.ndim == 2


def test_mock_prediction():
    bgr, _ = create_synthetic_pcb()
    assert len(mock_predict(bgr)) == 1


def test_empty_prediction():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    assert mock_predict(image) == []


def test_missing_real_weight(tmp_path):
    result = run_real_weight_smoke(tmp_path / "missing.pt")
    assert result["status"] == "model_unavailable"
    assert result["model_tested"] is False


def test_mock_is_not_real():
    result = run_mock_smoke()
    assert result["is_mock"] is True
    assert result["model_tested"] is False

def test_mock_contract():
    result = run_mock_smoke()
    prediction = result["predictions"][0]
    assert prediction["bbox"] == [100, 100, 120, 120]
    assert prediction["class_id"] == 0
    assert prediction["confidence"] == 0.8
    assert prediction["is_mock"] is True


def test_invalid_real_weight_extension(tmp_path):
    from src.yolo.smoke import run_real_weight_smoke
    path = tmp_path / "weight.bin"
    path.write_bytes(b"weight")
    result = run_real_weight_smoke(path)
    assert result["status"] == "invalid_weight"
    assert result["model_tested"] is False


def test_fake_callable_does_not_verify_model(tmp_path):
    from src.yolo.smoke import run_real_weight_smoke
    path = tmp_path / "weight.pt"
    path.write_bytes(b"weight")
    result = run_real_weight_smoke(path, lambda image: [])
    assert result["status"] == "real_weight_smoke_deferred"
    assert result["model_tested"] is False


@pytest.mark.parametrize("image", [
    np.zeros((640, 640), dtype=np.uint8),
    np.zeros((640, 640, 1), dtype=np.uint8),
    np.zeros((640, 640, 3), dtype=np.float32),
])
def test_invalid_mock_image(image):
    with pytest.raises(ValueError):
        mock_predict(image)
