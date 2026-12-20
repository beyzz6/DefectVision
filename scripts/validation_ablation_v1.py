"""Post-hoc V5 validation ablation. Run once from the repository root, with python -B."""
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.classical.run import run_batch
from src.evaluation.evaluate import evaluate, THRESHOLDS

CLASSIC = Path("artifacts/classic")
V5 = CLASSIC / "advanced_opt_v5"
FREEZE = V5 / "freeze.json"
BASE = V5 / "configs/K1-Advanced-V5.json"
PREVIOUS = V5 / "real/advanced-K1-val-v5-fixed/predictions.jsonl"
MANIFEST = CLASSIC / "validation_input/manifest.csv"
GT = MANIFEST.with_name("ground_truth.jsonl")
DATA = Path("data/raw/PCBData")
OUT = CLASSIC / "ablation_v1"
SCRIPT = Path(__file__).resolve().relative_to(ROOT)
SOURCES = [Path(p) for p in (
    "src/classical/detector.py", "src/classical/run.py",
    "src/evaluation/evaluate.py", "src/evaluation/matching.py",
)]
EXPECTED = dict(tp=1001, fp=86, fn=184, precision=0.920883164673413,
                recall=0.8447257383966245, f1=0.8811619718309859)
CHANGES = {
    "A0": {},
    "A1": {"difference_mode": "absolute"},
    "A2": {"hysteresis_low": None},
    "A3": {"min_component_density": None},
    "A4": {"max_padded_side": None, "max_padded_aspect": None},
    "A5": {"max_area": None},
    "A6": {"padding": 0},
    "A7": {"min_area": 1},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def create(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(records, ids):
    indexed = {r["sample_id"]: r for r in records}
    require(len(records) == len(indexed) == 200 and set(indexed) == ids, "Invalid ID scope")
    return indexed


def predictions(path, ids):
    records = index(list(map(json.loads, path.read_bytes().splitlines())), ids)
    for record in records.values():
        require(record["split"] == "val" and record["method"] == "K1"
                and record["condition"] == "clean" and record["is_mock"] is False
                and math.isfinite(record["elapsed_ms"]) and record["elapsed_ms"] >= 0,
                f"Invalid prediction in {path}")
    return {sid: row["boxes"] for sid, row in records.items()}


def preflight():
    frozen = read(FREEZE)
    require(frozen["winner"] == "K1-Advanced-V5" and frozen["selection_split"] == "val"
            and frozen["validation_metrics"] == EXPECTED, "Unexpected freeze")
    expected = {Path(k.replace(chr(92), "/")): v for k, v in frozen["hashes"].items()}
    files = SOURCES + [MANIFEST, GT, BASE, PREVIOUS]
    for path in files:
        require(sha(path) == expected[path], f"Frozen hash mismatch: {path}")
    require(tuple(THRESHOLDS) == ((0.50, True), (0.33, False)), "Threshold drift")
    manifest = rows(MANIFEST)
    require(all(r["split"] in ("train", "val") for r in manifest), "Unexpected split")
    val = [r for r in manifest if r["split"] == "val"]
    ids = {r["sample_id"] for r in val}
    index(val, ids)
    labels = [x for x in map(json.loads, GT.read_bytes().splitlines()) if x["split"] == "val"]
    index(labels, ids)
    require(sum(len(x["boxes"]) for x in labels) == 1185, "Unexpected GT count")
    images = []
    for row in val:
        for field in ("reference_path", "test_path"):
            path = DATA / row[field]
            require(path.resolve().is_relative_to(DATA.resolve()) and path.is_file(), str(path))
            images.append(path)
    require(len(set(images)) == 400, "Duplicate image path")
    hashes = {p.as_posix(): sha(p) for p in files + [FREEZE, SCRIPT] + images}
    return ids, predictions(PREVIOUS, ids), hashes


def check_batch(folder, config, ids, reference, label):
    meta = read(folder / "run_meta.json")
    require(meta["complete"] and meta["n_processed"] == meta["n_expected"] == 200
            and meta["n_errors"] == meta["n_stage_errors"] == 0
            and meta["hardware"]["opencv_threads"] == 1
            and meta["config"] == read(config) and meta["config_sha256"] == sha(config)
            and meta["manifest_sha256"] == sha(MANIFEST)
            and not (folder / "errors.jsonl").stat().st_size, f"{label} batch failed")
    boxes = predictions(folder / "predictions.jsonl", ids)
    if label == "A0":
        for sid in sorted(ids):
            require(boxes[sid] == reference[sid], f"A0 box mismatch: {sid}")
    return sum(map(len, boxes.values()))


def check_eval(folder, label, ids, n_pred):
    meta = read(folder / "run_meta.json")
    require(meta["status"] == "complete" and meta["n_errors"] == 0
            and meta["n_measured_images"] == meta["n_requested_images"] == 200
            and set(meta["measured_ids"]) == ids and not (folder / "errors.jsonl").stat().st_size
            and meta["ground_truth_sha256"] == sha(GT) and meta["manifest_sha256"] == sha(MANIFEST)
            and meta["evaluator_sha256"] == sha(SOURCES[2]) and meta["matching_sha256"] == sha(SOURCES[3]),
            f"{label} evaluation failed")
    summaries = rows(folder / "summary.csv")
    require(len(summaries) == 2, "Missing threshold")
    for row, (threshold, inclusive) in zip(summaries, THRESHOLDS):
        rule = ">=0.50" if inclusive else ">0.33"
        path = folder if inclusive else folder / "iou_gt_0_33"
        images = index(rows(path / "per_image.csv"), ids)
        classes = rows(path / "per_class_recall.csv")
        require(float(row["iou_threshold"]) == threshold and row["status"] == "complete"
                and row["split"] == "val" and row["is_mock"] == "False"
                and int(row["n_images"]) == 200 and int(row["n_gt"]) == 1185
                and int(row["n_pred"]) == n_pred, f"{label} invalid summary")
        for key in ("tp", "fp", "fn"):
            require(sum(int(x[key]) for x in images.values()) == int(row[key]), key)
        require(len(classes) == 6 and len({r["class_id"] for r in classes}) == 6
                and sum(int(r["n_gt"]) for r in classes) == 1185
                and sum(int(r["tp"]) for r in classes) == int(row["tp"])
                and sum(int(r["fn"]) for r in classes) == int(row["fn"]), "Class totals")
        if label == "A0" and inclusive:
            for key, value in EXPECTED.items():
                require(float(row[key]) == value, f"A0 {key} mismatch: {row[key]}")
        yield rule, row, classes


def write_csv(path, data):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def main():
    require(Path.cwd() == ROOT and not OUT.exists(), "Run from root, output must not exist")
    cv2.setNumThreads(1)
    ids, reference, hashes = preflight()
    base = read(BASE)
    configs = {}
    plan = {}
    for label, delta in CHANGES.items():
        cfg = dict(base, **delta)
        require({k for k in cfg if cfg[k] != base[k]} == set(delta), label)
        data = encode(cfg) if delta else BASE.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        evaluation = dict(experiment_id=label, method="K1", condition="clean", split="val",
                          prediction_kind="classical", is_mock=False, seed=42,
                          manifest_sha256=sha(MANIFEST), method_config_sha256=digest)
        configs[label] = data
        plan[label] = dict(changes=delta, config=cfg, config_sha256=digest, evaluation=evaluation)
    OUT.mkdir()
    plan_path = OUT / "experiment_plan.json"
    create(plan_path, encode(dict(
        scope="post-hoc validation ablation only; Advanced V5 remains fixed",
        created=datetime.now(timezone.utc).isoformat(), inputs_sha256=hashes,
        method="class-agnostic greedy one-to-one, micro", iou=[">=0.50", ">0.33"],
        opencv=cv2.__version__, threads=1, numpy=np.__version__, python=sys.version,
        timing="batch detect only; not CPU benchmark", a0_expected=EXPECTED, experiments=plan)))
    plan_hash = sha(plan_path)
    summaries, per_class, audit, baseline = [], [], {}, {}
    for label, spec in plan.items():
        path = OUT / "configs" / (label + ".json")
        path.parent.mkdir(exist_ok=True)
        create(path, configs[label])
        require(sha(path) == spec["config_sha256"], label)
        folder = run_batch(manifest=MANIFEST, config=path, data_root=DATA, split="val",
                           experiment_id=label, condition="clean", is_mock=False, output_dir=OUT)
        create(folder / "method_config.json", configs[label])
        n_pred = check_batch(folder, path, ids, reference, label)
        ep = folder / "evaluation_config.json"
        create(ep, encode(spec["evaluation"]))
        scored, meta = evaluate(MANIFEST, GT, folder / "predictions.jsonl", ep, OUT / "evaluation",
                                prediction_errors=folder / "errors.jsonl", method_config=path)
        require(meta["predictions_sha256"] == sha(folder / "predictions.jsonl"), label)
        for rule, row, classes in check_eval(scored, label, ids, n_pred):
            if label == "A0":
                baseline[rule] = float(row["f1"])
            delta = 100 * (float(row["f1"]) - baseline[rule])
            summaries.append(dict(experiment=label, iou_rule=rule, delta_f1_pp=delta, **row))
            per_class.extend(dict(experiment=label, iou_rule=rule, **r) for r in classes)
        audit[label] = dict(images=200, gt_boxes=1185, errors=0, config_sha256=sha(path),
                            predictions_sha256=meta["predictions_sha256"])
        print(label, "verified", flush=True)

    require(len(audit) == 8 and len(summaries) == 16 and len(per_class) == 96, "Incomplete study")
    for label in plan:
        folder = OUT / "real" / label
        config = folder / "method_config.json"
        require(sha(config) == plan[label]["config_sha256"], label)
        n = check_batch(folder, config, ids, reference, label)
        require(sha(folder / "predictions.jsonl") == audit[label]["predictions_sha256"], label)
        list(check_eval(OUT / "evaluation" / label, label, ids, n))
    require(sha(plan_path) == plan_hash and preflight()[2] == hashes, "Input drift")
    write_csv(OUT / "ablation_summary.csv", summaries)
    write_csv(OUT / "ablation_per_class.csv", per_class)
    create(OUT / "final_audit.json", encode(dict(
        status="complete", experiment_plan_sha256=plan_hash, all_inputs_unchanged=True,
        val_only=True, validation_image_paths_hashed=400, opencv_threads=cv2.getNumThreads(),
        a0_identical_ordered_box_lists=200, a0_exact_primary_metrics=EXPECTED,
        timing="batch only, no benchmark", experiments=audit)))
    sums = {p.relative_to(OUT).as_posix(): sha(p) for p in sorted(OUT.rglob("*")) if p.is_file()}
    create(OUT / "SHA256SUMS.txt", "".join(f"{v}  {k}\n" for k, v in sums.items()).encode())
    for line in (OUT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(sha(OUT / name) == digest, name)
    print("ID   IoU       TP     FP    FN     P%     R%     F1%    dF1 pp    mean ms")
    for r in summaries:
        print(f"{r['experiment']}  {r['iou_rule']:6} {r['tp']:>5} {r['fp']:>6} {r['fn']:>5}"
              f" {100*float(r['precision']):6.2f} {100*float(r['recall']):6.2f}"
              f" {100*float(r['f1']):7.3f} {r['delta_f1_pp']:+9.3f} {float(r['mean_ms']):9.3f}")
    print("SHA256 verified:", len(sums))


if __name__ == "__main__":
    main()
