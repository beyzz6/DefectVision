"""Data sources for supplementary classical experiments."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/classic"
V5 = BASE / "advanced_opt_v5"

EXPERIMENTS = {}

for method in ("K1", "K2", "K3T15"):
    EXPERIMENTS[method] = {
        "summary": BASE / (
            f"postopt_v1/evaluation/"
            f"postopt-test-{method}-eval-v1/summary.csv"
        ),
        "predictions": BASE / (
            f"postopt_v1/real/"
            f"postopt-test-{method}-v1/predictions.jsonl"
        ),
        "config": BASE / f"postopt_v1/configs/{method}.json",
    }

EXPERIMENTS["K1-Advanced-V3"] = {
    "summary": BASE / (
        "advanced_opt_v3/evaluation/"
        "advanced-K1-test-v1/summary.csv"
    ),
    "predictions": BASE / (
        "advanced_opt_v3/real/"
        "advanced-K1-test-v1/predictions.jsonl"
    ),
    "config": BASE / (
        "advanced_opt_v3/configs/K1-Advanced.json"
    ),
}

EXPERIMENTS["K1-Advanced-V5"] = {
    "summary": V5 / (
        "evaluation/advanced-K1-test-v5/summary.csv"
    ),
    "predictions": V5 / (
        "real/advanced-K1-test-v5/predictions.jsonl"
    ),
    "config": V5 / "configs/K1-Advanced-V5.json",
}

MANIFEST = BASE / "frozen_input_v1/manifest.csv"
GROUND_TRUTH = BASE / "frozen_input_v1/ground_truth.jsonl"
FINAL = BASE / "final_benchmark_robustness_v1"
CPU = FINAL / "cpu_summary.csv"
ROBUSTNESS = FINAL / "robustness_summary.csv"
TRAINVAL = BASE / "trainval_cv_supplement_v1"
SUMMARY_CACHE = ROOT / "artifacts/ui_delivery/final_summaries_v1"
SUMMARY_HASH = {
    "K1": "9e93cab15c639100deac87987aa419861f59390d853f689d5d31ad331bba3382",
    "K2": "dc347bc8d9150658c10cfb9cb79bc63082f55338c28585d6f63bdcf9a397920b",
    "K3T15": "7f974e06121404de1befda956afa600799ed39c7e661550e1c6b2442632a196b",
    "K1-Advanced-V3": "a90d430630efcaea793339aec85ccde227991828252fc2fec2a77ba80996a437",
    "K1-Advanced-V5": "43851af9ea8b0b2219547550f27db1a0a17110e2c4d39bffce83c463a97cca42",
}

LABELS = {
    "K1": "K1",
    "K2": "K2",
    "K3T15": "K3",
    "K1-Advanced-V3": "Advanced V3",
    "K1-Advanced-V5": "Advanced V5",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    result = {}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            sid = row["sample_id"]
            if sid in result:
                raise ValueError(f"Duplicate sample: {sid}")
            result[sid] = row
    return result


def load_config(method):
    """Bind the displayed profile to its archived run, including V3 and V5."""
    profile = EXPERIMENTS[method]
    directory = profile["predictions"].parent
    meta = json.loads((directory / "run_meta.json").read_bytes())
    raw = profile["config"].read_bytes()
    config = json.loads(raw)
    if (hashlib.sha256(raw).hexdigest() != meta["config_sha256"]
            or config != meta["config"] or config["variant"] != meta["method"]
            or meta["experiment_id"] != directory.name
            or not meta["complete"] or meta["is_mock"] or meta["n_errors"]
            or meta["n_processed"] != 500 or meta["split"] != "test"
            or meta["condition"] != "clean"):
        raise ValueError(f"{LABELS[method]} için temiz test kaydı doğrulanamadı.")
    return config


def load_test_summary():
    result = []

    for method, paths in EXPERIMENTS.items():
        config = load_config(method)
        path = SUMMARY_CACHE / (method + ".csv")
        if not path.is_file():
            path = paths["summary"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != SUMMARY_HASH[method]:
            raise ValueError(f"{LABELS[method]} değerlendirme özeti doğrulanamadı.")
        for row in read_csv(path):
            if (row["status"] != "complete" or row["is_mock"].lower() != "false"
                    or row["split"] != "test" or row["condition"] != "clean"
                    or row["method"] != config["variant"]
                    or int(row["n_images"]) != 500 or int(row["n_gt"]) != 3140):
                raise ValueError(f"{LABELS[method]} test kapsamı uyuşmuyor.")
            result.append(dict(row, method=method))

    return result


def load_predictions(method):
    config = load_config(method)
    data = read_jsonl(EXPERIMENTS[method]["predictions"])
    if any(r["method"] != config["variant"] or r["split"] != "test"
           or r["is_mock"] or r["condition"] != "clean" for r in data.values()):
        raise ValueError(f"{LABELS[method]} için temiz test kaydı bekleniyor.")
    return data


def validate_sources():
    ids = {
        row["sample_id"]
        for row in read_csv(MANIFEST)
        if row["split"] == "test"
    }

    assert len(ids) == 500

    for method, paths in EXPERIMENTS.items():
        for path in (paths["config"], paths["predictions"]):
            assert path.is_file(), str(path)

        predictions = load_predictions(method)

        assert set(predictions) == ids, method

        print(f"{method}: 500/500 predictions OK")

    rows = load_test_summary()

    assert len(rows) == 10

    for row in rows:
        if float(row["iou_threshold"]) == 0.5:
            print(
                row["method"],
                f'F1={float(row["f1"]):.2%}',
                f'Precision={float(row["precision"]):.2%}',
                f'Recall={float(row["recall"]):.2%}',
            )

    assert len(read_csv(CPU)) == 5
    assert len(read_csv(ROBUSTNESS)) == 15

    print("ALL OPTIMIZED DATA SOURCES VERIFIED")


if __name__ == "__main__":
    validate_sources()
