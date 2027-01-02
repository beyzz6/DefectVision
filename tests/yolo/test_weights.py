import hashlib

from src.yolo.weights import calculate_sha256, inspect_weight


def test_valid_sha256(tmp_path):
    path = tmp_path / "weight.pt"
    path.write_bytes(b"weight")
    expected = hashlib.sha256(b"weight").hexdigest()
    assert inspect_weight(path, expected).status == "valid"


def test_invalid_sha256(tmp_path):
    path = tmp_path / "weight.pt"
    path.write_bytes(b"weight")
    assert inspect_weight(path, "0" * 64).status == "hash_mismatch"


def test_missing_file(tmp_path):
    assert inspect_weight(tmp_path / "missing.pt").status == "model_unavailable"


def test_empty_file(tmp_path):
    path = tmp_path / "weight.pt"
    path.touch()
    assert inspect_weight(path).status == "empty"


def test_calculate_sha256(tmp_path):
    path = tmp_path / "weight.pt"
    path.write_bytes(b"abc")
    assert calculate_sha256(path) == hashlib.sha256(b"abc").hexdigest()


def test_hash_computed_without_reference(tmp_path):
    path = tmp_path / "weight.pt"
    path.write_bytes(b"weight")
    status = inspect_weight(path)
    assert status.status == "hash_computed_unverified"


def test_invalid_hex_reference(tmp_path):
    path = tmp_path / "weight.pt"
    path.write_bytes(b"weight")
    status = inspect_weight(path, "g" * 64)
    assert status.status == "invalid_expected_hash"


def test_invalid_chunk_size(tmp_path):
    path = tmp_path / "weight.pt"
    path.write_bytes(b"weight")
    try:
        calculate_sha256(path, 0)
    except ValueError:
        return
    raise AssertionError("Expected invalid chunk_size")
