from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import load_config


@dataclass(frozen=True)
class WeightStatus:
    status: str
    path: Path
    sha256: str | None = None
    model_name: str | None = None
    source_url: str | None = None


def inspect_weight(weight_path: str | Path, expected_sha256: str | None = None) -> WeightStatus:
    path = Path(weight_path)
    try:
        if not path.exists():
            return WeightStatus(status="model_unavailable", path=path)
        if not path.is_file():
            return WeightStatus(status="model_unavailable", path=path)
        if path.stat().st_size == 0:
            return WeightStatus(status="empty", path=path)
        actual = calculate_sha256(path)
    except PermissionError as exc:
        raise PermissionError(f"Cannot read weight file: {path}") from exc
    except OSError as exc:
        raise OSError(f"Cannot inspect weight file: {path}: {exc}") from exc

    if expected_sha256 is None:
        return WeightStatus(status="hash_computed_unverified", path=path, sha256=actual)
    if expected_sha256 is not None:
        if len(expected_sha256) != 64 or any(char not in "0123456789abcdefABCDEF" for char in expected_sha256):
            return WeightStatus(status="invalid_expected_hash", path=path, sha256=actual)
        if actual.lower() != expected_sha256.lower():
            return WeightStatus(status="hash_mismatch", path=path, sha256=actual)
    return WeightStatus(status="valid", path=path, sha256=actual)


def calculate_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Weight file not found: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def get_model_source(config: dict[str, Any] | None = None) -> WeightStatus:
    config = config or load_config()
    model = config["model"]
    path = Path(model["pretrained_weights"])
    status = inspect_weight(path)
    return WeightStatus(
        status=status.status,
        path=status.path,
        sha256=status.sha256,
        model_name=model["name"],
        source_url=model["weights_url"],
    )
