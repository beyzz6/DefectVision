"""Sabit sentetik çiftlerle klasik yöntemleri karşılaştır. Tüm çıktılar mock."""

import argparse
import csv
import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .detector import detect
from .run import _git


ROOT = Path("artifacts/classic/mock")
DEFAULT_ID = "synthetic-comparison-v1"


def scenarios():
    """40 satır × 60 sütun. Beklenen sayı, çizilen kusurların sayısıdır."""
    blank = np.zeros((40, 60), dtype=np.uint8)
    thin = blank.copy()
    thin[10, 20:25] = 255
    yield "thin", 1, blank, thin

    noise = blank.copy()
    noise[5, 5] = noise[12, 23] = noise[30, 40] = 255
    yield "noise", 0, blank, noise

    hole = blank.copy()
    hole[10:17, 20:27] = 255
    hole[13, 23] = 0
    yield "hole", 1, blank, hole

    neighbors = blank.copy()
    neighbors[10:15, 20:25] = neighbors[10:15, 26:31] = 255
    yield "neighbors", 2, blank, neighbors

    trace = blank.copy()
    trace[9:15, 3:55] = 255
    broken = trace.copy()
    broken[9:15, 21:29] = 0
    yield "broken_trace", 1, trace, broken


def candidates():
    # Bu sabit deney, gerçek doğrulama ayarlarından bağımsızdır.
    base = dict(variant="K1", threshold=30, min_area=5, connectivity=8,
                padding=0, grayscale=True, gaussian_enabled=False,
                gaussian_kernel=[3, 3], gaussian_sigma=0, morphology_enabled=False,
                morphology_operation=None, morphology_kernel=[3, 3], roi=None)
    yield "K1", base
    yield "K2", dict(base, variant="K2", gaussian_enabled=True)
    for op in ("opening", "closing"):
        yield f"K3-{op.title()}", dict(base, variant="K3", morphology_enabled=True,
                                      morphology_operation=op)


def save_png(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"PNG oluşturulamadı: {path}")
    path.write_bytes(data.tobytes())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, records):
    with path.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")


def run_candidate(folder, cfg, pairs, summary):
    stages_dir = folder / "stages"
    stages_dir.mkdir(parents=True)
    (folder / "overlays").mkdir()
    write_json(folder / "config.json", cfg)
    predictions = []
    with (stages_dir / "stage_index.csv").open("x", newline="", encoding="utf-8") as stream:
        index = csv.writer(stream)
        index.writerow(["sample_id", "stage", "path"])
        for name, expected, ref, img in pairs:
            sid = f"mock/{name}"
            boxes, stages = detect(ref, img, cfg)
            mask = stages["cleaned"] if stages["cleaned"] is not None else stages["binary"]
            summary.writerow([name, cfg["variant"], cfg["morphology_operation"], expected,
                              len(boxes), int(np.count_nonzero(mask)), "true"])
            predictions.append({
                "schema_version": "1.0", "sample_id": sid, "split": "val",
                "method": cfg["variant"], "condition": "clean",
                "width": img.shape[1], "height": img.shape[0], "boxes": boxes,
                "elapsed_ms": None, "is_mock": True,
            })
            for stage, image in stages.items():
                if image is not None:
                    path = stages_dir / f"{name}_{stage}.png"
                    save_png(path, image)
                    index.writerow([sid, stage, path.relative_to(folder).as_posix()])
            overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            for box in boxes:
                x1, y1, x2, y2 = box["bbox"]
                # OpenCV çizimde son pikseli dahil eder.
                cv2.rectangle(overlay, (x1, y1), (x2 - 1, y2 - 1), (0, 0, 255), 1)
            save_png(folder / "overlays" / f"{name}.png", overlay)
    write_jsonl(folder / "predictions.jsonl", predictions)
    return predictions


def run_experiment(experiment_id=DEFAULT_ID):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", experiment_id):
        raise ValueError("Deney ID yalnızca harf, rakam, alt çizgi ve tire içerebilir.")
    out = ROOT / experiment_id
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "inputs"
    inputs.mkdir()
    pairs = list(scenarios())
    for name, _, ref, img in pairs:
        save_png(inputs / f"{name}_reference.png", ref)
        save_png(inputs / f"{name}_test.png", img)

    dirty = _git("status", "--porcelain")
    meta = {
        "experiment_id": experiment_id, "is_mock": True,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "commit_sha": _git("rev-parse", "HEAD"), "code_dirty": None if dirty is None else bool(dirty),
        "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__), Path(__file__).with_name("detector.py"))},
        "n_scenarios": len(pairs), "candidates": {},
        "aggregate_id_format": "mock-{candidate}/{scenario}",
        "foreground_pixels": "nonzero pixels before area filtering (cleaned if present, else binary)",
    }
    aggregate = []
    with (out / "summary.csv").open("x", newline="", encoding="utf-8") as stream:
        summary = csv.writer(stream)
        summary.writerow(["scenario", "variant", "morphology_operation", "expected_defect_count",
                          "predicted_box_count", "foreground_pixels", "is_mock"])
        for label, cfg in candidates():
            folder = out / label
            predictions = run_candidate(folder, cfg, pairs, summary)
            meta["candidates"][label] = {
                "experiment_id": f"{experiment_id}-{label}", "is_mock": True,
                "config": f"{label}/config.json", "predictions": f"{label}/predictions.jsonl",
                "config_sha256": hashlib.sha256((folder / "config.json").read_bytes()).hexdigest(),
            }
            for pred in predictions:
                scenario = pred["sample_id"].split("/", 1)[1]
                aggregate.append(dict(pred, sample_id=f"mock-{label}/{scenario}"))
    write_jsonl(out / "predictions.jsonl", aggregate)
    meta["n_predictions"] = len(aggregate)
    write_json(out / "run_meta.json", meta)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", default=DEFAULT_ID)
    try:
        print(run_experiment(parser.parse_args().experiment_id))
    except (OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))
