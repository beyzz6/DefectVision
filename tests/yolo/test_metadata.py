import json

from src.yolo.metadata import create_model_meta, write_model_meta


def test_metadata_json(tmp_path):
    meta = create_model_meta(
        run_id="run-1",
        work_type="full",
        status="planned",
        seed=42,
        image_size=640,
        target_epochs=30,
    )
    path = tmp_path / "model_meta.json"
    write_model_meta(path, meta)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["status"] == "planned"
    assert loaded["seed"] == 42
    assert loaded["best_validation_map50_95"] is None


def test_invalid_status():
    try:
        create_model_meta(status="success")
    except ValueError:
        return
    raise AssertionError("Invalid status accepted")
