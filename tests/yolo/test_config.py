import json

import pytest

from src.yolo.config import ConfigError, load_config, validate_config


def test_valid_config():
    config = load_config()
    assert config["model"]["name"] == "yolo11n"
    assert config["inference"]["confidence"] is None


def test_missing_field(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model": {}}), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_invalid_value():
    config = load_config()
    config["inference"]["iou"] = 1.5
    with pytest.raises(ConfigError):
        validate_config(config)


def test_broken_json(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_confidence_starts_null():
    config = load_config()
    assert config["inference"]["confidence"] is None


def test_missing_confidence_is_distinct_from_null():
    config = load_config()
    del config["inference"]["confidence"]
    with pytest.raises(ConfigError, match="missing"):
        validate_config(config)
