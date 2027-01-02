"""Manifest üzerinden klasik çıkarım. python -m src.classical.run --help"""

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np

from .detector import _validate_config, detect_with_stats


FIELDS = "sample_id,group_id,reference_path,test_path,annotation_path,split,width,height".split(",")
SPLITS = ("train", "val", "test")


def _manifest(data, split):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), strict=True)
    if reader.fieldnames != FIELDS:
        raise ValueError(f"Beklenen manifest başlığı: {','.join(FIELDS)}")
    seen = set()
    selected = []
    for row in reader:
        if None in row or any(not v or v.strip() != v for v in row.values()):
            raise ValueError(f"Geçersiz manifest satırı: {reader.line_num}")
        sid = row["sample_id"]
        if sid in seen:
            raise ValueError(f"Yinelenen sample_id: {sid}")
        seen.add(sid)
        if row["split"] not in SPLITS:
            raise ValueError(f"{sid}: geçersiz split")
        for key in ("width", "height"):
            if not row[key].isascii() or not row[key].isdigit() or int(row[key]) < 1:
                raise ValueError(f"{sid}: geçersiz {key}")
            row[key] = int(row[key])
        for key in ("reference_path", "test_path", "annotation_path"):
            path = row[key]
            if ("\\" in path or PureWindowsPath(path).anchor or ":" in path
                    or any(part in ("", ".", "..") for part in path.split("/"))):
                raise ValueError(f"{sid}: {key} göreli POSIX yolu olmalıdır")
        if row["split"] == split:
            selected.append(row)
    if not selected:
        raise ValueError(f"Manifestte {split} kaydı bulunamadı.")
    return selected


def _read_image(root, row, key):
    name = row[key]
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"{key}: dosya bulunamadı veya veri kökü dışında: {name}")
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"{key}: görüntü okunamadı: {name}")
    expected = (row["height"], row["width"])
    if image.shape[:2] != expected:
        raise ValueError(f"{key}: boyut {image.shape[:2]}, beklenen {expected}")
    return image


def _git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL,
            encoding="utf-8", errors="replace"
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _ram_bytes():
    if os.name == "nt":
        import ctypes
        kb = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)):
            return kb.value * 1024
    elif hasattr(os, "sysconf"):
        try:
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            pass
    return None


def _save_stages(folder, index, number, sid, stages, failures):
    for key, image in stages.items():
        if image is None:
            continue
        filename = f"{number:06d}_{key}.png"
        try:
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise OSError(f"PNG oluşturulamadı: {key}")
            (folder / filename).write_bytes(encoded.tobytes())
            index.append([sid, key, f"stages/{filename}"])
        except (OSError, ValueError, cv2.error) as exc:
            failures.append({"sample_id": sid, "stage": key, "error": str(exc)})


def run_batch(*, manifest, config, data_root, split, experiment_id, condition,
              is_mock, output_dir, stage_ids=()):
    """Yeni bir deney dizini oluştur ve yolunu döndür."""
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", experiment_id) or experiment_id.endswith("."):
        raise ValueError("Geçersiz deney ID")
    if type(is_mock) is not bool or not condition.strip():
        raise ValueError("is_mock bool ve condition dolu olmalıdır.")
    manifest_data = Path(manifest).read_bytes()
    config_data = Path(config).read_bytes()
    rows = _manifest(manifest_data, split)
    cfg = json.loads(config_data)
    _validate_config(cfg)
    selected = set(stage_ids)
    unknown = selected.difference(row["sample_id"] for row in rows)
    if unknown:
        raise ValueError(f"Seçilen split içinde bulunmayan stage ID: {sorted(unknown)}")
    root = Path(data_root).resolve()
    out = Path(output_dir) / ("mock" if is_mock else "real") / experiment_id
    dirty = _git("status", "--porcelain", "--", "detector.py", "run.py")
    meta = {
        "experiment_id": experiment_id, "condition": condition, "split": split,
        "method": cfg["variant"], "is_mock": is_mock, "config": cfg,
        "data_root": root.as_posix(), "started_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
        "config_sha256": hashlib.sha256(config_data).hexdigest(),
        "commit_sha": _git("rev-parse", "HEAD"),
        "code_dirty": None if dirty is None else bool(dirty),
        "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
        "hardware": {"cpu": platform.processor() or platform.machine(), "ram_bytes": _ram_bytes(),
                     "logical_cpus": os.cpu_count(), "opencv_threads": cv2.getNumThreads()},
        "timing_scope": "batch detect only, no I/O, no warm-up, not CPU benchmark",
        "n_expected": len(rows), "n_processed": 0, "n_errors": 0, "complete": False,
        "n_clipped_predictions": 0, "n_stage_errors": 0,
    }
    out.mkdir(parents=True, exist_ok=False)
    meta_path = out / "run_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    folder = out / "stages"
    stage_errors = []
    index = []
    try:
        folder.mkdir()
    except OSError as exc:
        stage_errors.append({"sample_id": None, "stage": "directory", "error": str(exc)})
    with (
        (out / "predictions.jsonl").open("x", encoding="utf-8") as predictions,
        (out / "errors.jsonl").open("x", encoding="utf-8") as errors,
    ):
        for number, row in enumerate(rows, 1):
            sid = row["sample_id"]
            try:
                reference = _read_image(root, row, "reference_path")
                inspected = _read_image(root, row, "test_path")
                start = time.perf_counter()
                boxes, stages, clipped = detect_with_stats(reference, inspected, cfg)
                elapsed = (time.perf_counter() - start) * 1000
            except (OSError, ValueError, TypeError, cv2.error) as exc:
                errors.write(json.dumps({"sample_id": sid, "error": str(exc)}, ensure_ascii=False) + "\n")
                meta["n_errors"] += 1
                continue
            prediction = {
                "schema_version": "1.0", "sample_id": sid, "split": split,
                "method": cfg["variant"], "condition": condition,
                "width": row["width"], "height": row["height"], "boxes": boxes,
                "elapsed_ms": None if is_mock else elapsed, "is_mock": is_mock,
            }
            predictions.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            meta["n_processed"] += 1
            meta["n_clipped_predictions"] += clipped
            if sid in selected and folder.is_dir():
                _save_stages(folder, index, number, sid, stages, stage_errors)
    if folder.is_dir():
        try:
            with (folder / "stage_index.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["sample_id", "stage", "path"])
                writer.writerows(index)
        except (OSError, csv.Error) as exc:
            stage_errors.append({"sample_id": None, "stage": "stage_index", "error": str(exc)})
    with (out / "stage_errors.jsonl").open("x", encoding="utf-8") as stream:
        for failure in stage_errors:
            stream.write(json.dumps(failure, ensure_ascii=False) + "\n")
    meta["n_stage_errors"] = len(stage_errors)
    meta["complete"] = meta["n_processed"] == len(rows)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "config", "data-root", "experiment-id", "condition", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--split", required=True, choices=SPLITS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", dest="is_mock", action="store_true")
    mode.add_argument("--real", dest="is_mock", action="store_false")
    parser.add_argument("--stage-id", dest="stage_ids", action="append", default=[])
    try:
        out = run_batch(**vars(parser.parse_args()))
    except (ValueError, TypeError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(out)
    return 0 if json.loads((out / "run_meta.json").read_bytes())["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
