"""Klasik CPU ölçümü. ID dosyasında her satırda bir sample_id bulunur."""

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .detector import _validate_config, detect
from .run import SPLITS, _git, _manifest, _ram_bytes, _read_image


def _load_pairs(root, rows, ids):
    by_id = {row["sample_id"]: row for row in rows}
    if not ids or any(not sid or sid.strip() != sid for sid in ids):
        raise ValueError("Her satırda bir sample_id olmalıdır.")
    if len(set(ids)) != len(ids):
        raise ValueError("Yinelenen sample_id")
    missing = [sid for sid in ids if sid not in by_id]
    if missing:
        raise ValueError(f"Seçilen split içinde bulunamayan ID: {missing}")
    pairs = []
    for sid in ids:
        row = by_id[sid]
        try:
            ref = _read_image(root, row, "reference_path")
            img = _read_image(root, row, "test_path")
        except (ValueError, OSError, cv2.error) as exc:
            raise ValueError(f"{sid}: {exc}") from exc
        pairs.append((sid, ref, img))
    return pairs


def _measure(pairs, cfg, warmup, repeats):
    # Isınma sayısı deney geneli içindir. Her çağrı bir görüntü çifti işler.
    for i in range(warmup):
        _, ref, img = pairs[i % len(pairs)]
        detect(ref, img, cfg)
    results = []
    for repeat in range(1, repeats + 1):
        for sid, ref, img in pairs:
            start = time.perf_counter()
            result = detect(ref, img, cfg)
            elapsed_ms = (time.perf_counter() - start) * 1000
            del result
            results.append((sid, repeat, elapsed_ms))
    return results


def run_benchmark(*, manifest, data_root, config, sample_ids, split, experiment_id,
                  is_mock, output_dir="artifacts/classic/benchmark", warmup=5,
                  repeats=3, threads=None):
    """Tek config ve sabit ID dosyası için ölçümleri yeni bir dizine yaz."""
    for key, value, minimum in (("warmup", warmup, 0), ("repeats", repeats, 1),
                                ("threads", threads, 1)):
        if key == "threads" and value is None:
            continue
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} en az {minimum} olan bir tamsayı olmalıdır.")
    if type(is_mock) is not bool:
        raise ValueError("is_mock bool olmalıdır.")
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", experiment_id) or experiment_id.endswith("."):
        raise ValueError("Geçersiz deney ID")
    out = Path(output_dir) / ("mock" if is_mock else "real") / experiment_id
    if out.exists():
        raise FileExistsError(out)

    manifest_data = Path(manifest).read_bytes()
    config_data = Path(config).read_bytes()
    id_data = Path(sample_ids).read_bytes()
    ids = id_data.decode("utf-8-sig").splitlines()
    cfg = json.loads(config_data)
    _validate_config(cfg)
    rows = _manifest(manifest_data, split)
    pairs = _load_pairs(Path(data_root).resolve(), rows, ids)
    dirty = _git("status", "--porcelain")
    meta = {
        "experiment_id": experiment_id, "is_mock": is_mock, "split": split,
        "method": cfg["variant"], "config": cfg, "sample_ids": ids,
        "manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
        "config_sha256": hashlib.sha256(config_data).hexdigest(),
        "sample_ids_sha256": hashlib.sha256(id_data).hexdigest(),
        "commit_sha": _git("rev-parse", "HEAD"),
        "code_dirty": None if dirty is None else bool(dirty),
        "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
        "hardware": {"cpu": platform.processor() or platform.machine(), "ram_bytes": _ram_bytes(),
                     "logical_cpus": os.cpu_count()},
        "threads_requested": threads, "batch_size": 1, "warmup": warmup, "repeats": repeats,
        "n_images": len(ids), "timing_scope": "CPU detect only, in-memory pairs, no I/O",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    previous = cv2.getNumThreads()
    try:
        if threads is not None:
            cv2.setNumThreads(threads)
        meta["hardware"]["opencv_threads"] = cv2.getNumThreads()
        results = _measure(pairs, cfg, warmup, repeats)
    finally:
        if threads is not None:
            cv2.setNumThreads(previous)

    times = [row[2] for row in results]
    meta.update(n_measurements=len(times), mean_ms=statistics.mean(times),
                median_ms=statistics.median(times))
    out.mkdir(parents=True, exist_ok=False)
    with (out / "measurements.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "repeat", "elapsed_ms"])
        writer.writerows(results)
    with (out / "run_meta.json").open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=2)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "data-root", "config", "sample-ids", "experiment-id"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output-dir", default="artifacts/classic/benchmark")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, help="OpenCV iş parçacığı sayısı")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", dest="is_mock", action="store_true")
    mode.add_argument("--real", dest="is_mock", action="store_false")
    try:
        out = run_benchmark(**vars(parser.parse_args()))
    except (ValueError, TypeError, OSError, csv.Error, cv2.error) as exc:
        parser.error(str(exc))
    print(out)


if __name__ == "__main__":
    main()
