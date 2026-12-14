import json
from src.yolo.checkpoints import sha256_file

from src.yolo.checkpoints import persist_checkpoint, validate_checkpoint


def test_persist_checkpoint(tmp_path):
    source = tmp_path / "last.pt"
    source.write_bytes(b"checkpoint")
    destination = tmp_path / "saved" / "last.pt"
    result = persist_checkpoint(source, destination)
    assert result["status"] == "copied"
    assert destination.read_bytes() == b"checkpoint"


def test_empty_checkpoint_rejected(tmp_path):
    source = tmp_path / "last.pt"
    source.touch()
    try:
        persist_checkpoint(source, tmp_path / "saved.pt")
    except ValueError:
        return
    raise AssertionError("empty checkpoint accepted")


def test_valid_resume(tmp_path):
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(b"checkpoint")
    metadata = tmp_path / "model_meta.json"
    metadata.write_text(json.dumps({
        "status": "interrupted",
        "work_type": "full",
        "manifest_sha256": "manifest",
        "config_sha256": "config",
        "last_checkpoint_sha256": sha256_file(checkpoint),
    }), encoding="utf-8")
    result = validate_checkpoint(checkpoint, work_type="full", manifest_hash="manifest", config_hash="config", metadata_path=metadata)
    assert result["valid"] is True


def test_completed_run_cannot_resume(tmp_path):
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(b"checkpoint")
    metadata = tmp_path / "model_meta.json"
    metadata.write_text(json.dumps({"status": "completed", "work_type": "full"}), encoding="utf-8")
    result = validate_checkpoint(checkpoint, work_type="full", manifest_hash="manifest", config_hash="config", metadata_path=metadata)
    assert result["reason"] == "run_already_completed"


def test_checkpoint_hash_mismatch(tmp_path):
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(b"checkpoint")
    metadata = tmp_path / "model_meta.json"
    metadata.write_text(json.dumps({
        "status": "interrupted",
        "work_type": "full",
        "manifest_sha256": "manifest",
        "config_sha256": "config",
        "last_checkpoint_sha256": "0" * 64,
    }), encoding="utf-8")
    result = validate_checkpoint(
        checkpoint,
        work_type="full",
        manifest_hash="manifest",
        config_hash="config",
        metadata_path=metadata,
    )
    assert result["reason"] == "checkpoint_hash_mismatch"
