"""Export archived clean, ROI and shared CPU results without running the detector."""

import argparse
import json
import math
import zipfile
from hashlib import sha256
from pathlib import Path

from . import delivery as d, error_analysis as errors, official, results as r
from .thresholds import read_object
from .weights import calculate_sha256 as sha

REPORT = Path("reports/results/yolo")
TEST = "yolo11n_test_001"
TEST_REPORT = "yolo11n_test_results_001"


def verify_outputs(folder):
    index = read_object(folder / "output_manifest.json")
    meta = read_object(folder / "run_meta.json")
    if set(index) != set(meta["outputs"]) | {"run_meta.json"}:
        raise ValueError("Incomplete output manifest")
    for name, expected in index.items():
        path = folder / name
        if (not path.resolve().is_relative_to(folder.resolve()) or path.resolve() != path.absolute()
                or sha(path) != expected):
            raise ValueError(f"Invalid archived output: {name}")
    return meta


def check_score(score):
    tp, fp, fn = (score[k] for k in ("tp", "fp", "fn"))
    if any(type(n) is not int or n < 0 for n in (tp, fp, fn)) or not min(tp + fp, tp + fn):
        raise ValueError("Invalid detection counts")
    r._require(score, n_gt=tp + fn, n_pred=tp + fp)
    for key, value in (("precision", tp / (tp + fp)), ("recall", tp / (tp + fn)),
                       ("f1", 2 * tp / (2 * tp + fp + fn))):
        if not math.isclose(score[key], value, rel_tol=1e-12):
            raise ValueError(key)


def check_counts(score, classes, sizes):
    check_score(score)
    for rows in (classes, sizes):
        for key in ("n_gt", "tp", "fn"):
            if sum(row[key] for row in rows) != score[key]:
                raise ValueError(f"Inconsistent group {key}")
    if sum(row["fp_by_predicted_class"] for row in classes) != score["fp"]:
        raise ValueError("Inconsistent FP")


def collect(split, training, limits):
    cfg, info, decision, _, epochs = training
    val = split == "val"
    folder = d.REPORT if val else d.BASE / "results/test" / TEST_REPORT
    run = d.EVALUATION if val else d.EVALUATION.parent / TEST
    data = d.DATA if val else official.ROOT / "full"
    export = d.EXPORT if val else data
    hashes = read_object(official.REPORTS / "test_delivery_2026-12-18.json")["full_data"]
    archive = verify_outputs(folder)
    meta, gt, predictions, _, scores = r._evaluation(
        run, data, export, split, None if val else hashes["manifest_sha256"], cfg, info, decision,
        sha(official.DECISION), sha(d.TRAINING / "source/configs/yolo.json"),
    )
    if not val:
        r._require(meta, ground_truth_sha256=hashes["ground_truth_sha256"])
    locks = {k: v for k, v in meta.items() if k.endswith("_sha256")}
    r._require(archive, complete=True, is_mock=False, split=split, experiment_id=folder.name,
               training_id=r.TRAIN, validation_decision_id=r.SWEEP, evaluation_id=run.name,
               operating_confidence=decision["selected_confidence"], area_limits_px2=limits, **locks)
    pred_hash = sha(run / "real" / run.name / "predictions.jsonl")
    r._require(archive["source_sha256"], **{"batch/predictions.jsonl": pred_hash,
                                          "evaluation/run_meta.json": sha(run / "run_meta.json")})
    events, classes, sizes = errors.analyze(gt, predictions, limits, scores[0])
    r.validate_metrics(meta, [row["n_gt"] for row in classes])
    check_counts(scores[0], classes, sizes)
    tables = folder / "tables"
    for name, rows in (("common", scores), ("events", events), ("epochs", epochs),
                       ("confidence", decision["candidates"]), ("class_errors", classes),
                       ("size_errors", sizes), ("classified_per_class", meta["per_class"])):
        r._compare_csv(tables / (name + ".csv"), rows)
    local = read_object(tables / "classified.json")
    r._require(meta, **local)
    cm = local["confusion_matrix"]
    summary = {k: archive[k] for k in ("experiment_id", "split", "evaluation_id", "training_id",
               "validation_decision_id", "approval_status", "operating_confidence", "area_limits_px2",
               "area_method", "complete", "is_mock")}
    mismatch = sum(row["class_mismatch"] for row in classes)
    summary.update(locks, predictions_sha256=pred_hash, output_manifest_sha256=sha(folder / "output_manifest.json"),
                   common=scores, classified=dict(meta["overall"], pr_confidence=meta["pr_confidence"],
                                                  pr_basis=meta["pr_basis"]),
                   matrix_settings={k: cm[k] for k in ("confidence", "iou", "rows", "columns")},
                   positional_matches=dict(correct_class=scores[0]["tp"] - mismatch, class_mismatch=mismatch))
    return summary, meta["per_class"], classes, sizes


def comparison(val, test):
    rows = []
    for a, b in zip(val["common"], test["common"], strict=True):
        r._require(b, operator=a["operator"], iou_threshold=a["iou_threshold"])
        protocol = f"common_iou{a['operator']}{a['iou_threshold']}"
        for k in ("n_images", "n_gt", "n_pred", "tp", "fp", "fn", "precision", "recall", "f1", "mean_matched_iou"):
            rows.append(dict(protocol=protocol, metric=k, val=a[k], test=b[k], test_minus_val=b[k] - a[k]))
    for k in ("map50", "map50_95", "precision", "recall", "pr_confidence"):
        x, y = val["classified"][k], test["classified"][k]
        rows.append(dict(protocol="ultralytics", metric=k, val=x, test=y, test_minus_val=y - x))
    return rows


def export(output):
    training = r._training(d.TRAINING, d.IMPORTED, d.SWEEP)
    r._require(training[2], model_sha256=official.MODEL, method_config_sha256=official.METHOD)
    truth = r.evaluate.read_jsonl(d.SWEEP / "ground_truth.jsonl")
    limits = errors.validation_limits({i: row for i, row in truth.items() if row["split"] == "val"})
    val = collect("val", training, limits)[0]
    test, classified, classes, sizes = collect("test", training, limits)
    tables = {"val_test_comparison": comparison(val, test), "test_per_class": classified,
              "test_size_analysis": sizes, "test_error_analysis": classes}
    output.mkdir(parents=True, exist_ok=True)
    paths = {name: output / f"yolo11n_{name}.csv" for name in tables}
    summary = output / (TEST_REPORT + ".json")
    for path in (*paths.values(), summary):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    for name, path in paths.items():
        r._csv(path, tables[name])
    test["tables_sha256"] = {path.name: sha(path) for path in paths.values()}
    with summary.open("x", encoding="utf-8") as stream:
        json.dump(test, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


ROI_ARCHIVE = "05367c8af215c5ea3adca5d93cfc93955ef3f3c9c3ed68bdf3208682aa58857a"
RUN = "yolo11n_robust_001"


def roi_scores(groups):
    rows = []
    if [(s["operator"], s["iou_threshold"]) for s in groups["clean_subset"]] != [(">=", 0.5), (">", 0.33)]:
        raise ValueError("Incomplete ROI protocols")
    for name in official.rob.CONDITIONS:
        for base, score in zip(groups["clean_subset"], groups[name], strict=True):
            r._require(score, condition=name, operator=base["operator"], iou_threshold=base["iou_threshold"])
            check_score(score)
            rows.append(dict(score, f1_delta_pp=100 * (score["f1"] - base["f1"])))
    return rows


def roi_condition(root, delivery, name, ids, protocol):
    exp = f"{RUN}-{name}"
    common = root / exp
    prepared = root / "_prepared" / exp
    local = d.BASE / "real/robustness" / RUN / name
    source = official.ROOT / "robustness" / name
    meta = json.loads((common / "run_meta.json").read_bytes())
    stats = json.loads((prepared / "roi_statistics.json").read_bytes())
    config = (root / (exp + "_experiment.json")).read_bytes()
    spec = json.loads(config)
    original = local / "predictions.jsonl"
    clipped = prepared / "predictions_roi.jsonl"
    for file in ("predictions.jsonl", "errors.jsonl", "experiment.json", "run_meta.json", "method_config.json"):
        if delivery.read(f"{name}/{file}") != (local / file).read_bytes():
            raise ValueError(f"Delivery mismatch: {name}/{file}")
    if spec != read_object(local / "experiment.json") or (common / "errors.jsonl").read_bytes():
        raise ValueError("Experiment or errors mismatch")
    r._require(spec, experiment_id=exp, method="yolo", condition=name, split="test", is_mock=False,
               seed=42, confidence=0.5, model_sha256=official.MODEL, method_config_sha256=official.METHOD,
               decision_sha256=sha(official.DECISION), manifest_sha256=sha(source / "manifest.csv"),
               official_manifest_sha256=sha(official.ROOT / "full/manifest.csv"))
    r._require(meta, **spec)
    r._require(meta, status="complete", n_errors=0, n_failed_images=0, n_measured_images=50,
               config_sha256=sha256(config).hexdigest(), ground_truth_sha256=sha(source / "ground_truth.jsonl"),
               predictions_sha256=sha256(clipped.read_bytes()).hexdigest(),
               evaluator_sha256=sha(Path("src/evaluation/evaluate.py")),
               matching_sha256=sha(Path("src/evaluation/matching.py")))
    batch = read_object(local / "run_meta.json")
    r._require(batch, **spec)
    r._require(spec, method_config_sha256=sha(local / "method_config.json"),
               source_config_sha256=sha(Path("configs/yolo.json")))
    if (local / "errors.jsonl").read_bytes():
        raise ValueError("Local prediction errors")
    r._require(batch, complete=True, is_mock=False, n_processed=50, n_errors=0,
               condition_sha256=sha(source / "condition.json"), config_sha256=sha(local / "method_config.json"))
    r._require(read_object(source / "condition.json"), roi=protocol["roi"], seed=42, **protocol["conditions"][name])
    gt = r.evaluate.read_jsonl(source / "ground_truth.jsonl")
    before = r.evaluate.read_jsonl(original)
    after = r.evaluate.read_jsonl(clipped)
    for scope in (gt, before, after, meta["measured_ids"], stats["selected_ids"], batch["selected_ids"]):
        if len(scope) != 50 or set(scope) != ids:
            raise ValueError("Unexpected ROI IDs")
    changed = sum(a != b for sid in ids for a, b in zip(before[sid]["boxes"], after[sid]["boxes"], strict=True))
    r._require(stats, condition=name, method="yolo", is_mock=False, roi=protocol["roi"], error_images=0,
               processed_images=50, removed_count=0, clipped_count=changed,
               input_count=sum(len(row["boxes"]) for row in before.values()),
               output_count=sum(len(row["boxes"]) for row in after.values()),
               original_predictions_sha256=sha(original), clipped_predictions_sha256=meta["predictions_sha256"])
    if any(not official.rob.is_bbox_inside_roi(box["bbox"], protocol["roi"])
           for row in after.values() for box in row["boxes"]):
        raise ValueError("Prediction outside ROI")
    scores = r.replay(common, spec, gt, after)
    evidence = {k: v for k, v in stats.items() if k != "selected_ids"}
    evidence.update(experiment_id=exp, manifest_sha256=meta["manifest_sha256"],
                    ground_truth_sha256=meta["ground_truth_sha256"], condition_sha256=batch["condition_sha256"])
    return scores, evidence


def export_roi(archive, output, chart):
    summary = output / "yolo11n_robustness_results_001.json"
    table = output / "yolo11n_robustness_comparison.csv"
    for path in (summary, table, chart):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    if sha(archive) != ROI_ARCHIVE:
        raise ValueError("Unexpected ROI archive SHA256")
    protocol = read_object(official.rob.PROTOCOL)
    r._require(protocol, seed=42, roi=[8, 8, 632, 632], sample_limit=50)
    ids = set(read_object(official.REPORTS / "robustness_inputs_2026-12-18.json")["selected_ids"])
    delivery = d.DELIVERY / (RUN + ".zip")
    groups, evidence = {}, {}
    with zipfile.ZipFile(archive) as bundle, zipfile.ZipFile(delivery) as sent:
        if bundle.testzip() or sent.testzip() or len(set(bundle.namelist())) != len(bundle.namelist()):
            raise ValueError("Invalid ZIP")
        root = zipfile.Path(bundle) / "evaluations_real_2c9c2feb"
        for name in official.rob.CONDITIONS:
            groups[name], evidence[name] = roi_condition(root, sent, name, ids, protocol)
    rows = roi_scores(groups)
    output.mkdir(parents=True, exist_ok=True)
    r._csv(table, rows)
    record = dict(archive_sha256=ROI_ARCHIVE, delivery_sha256=sha(delivery), protocol=protocol,
                  model_sha256=official.MODEL, method_config_sha256=official.METHOD, confidence=0.5,
                  decision_sha256=sha(official.DECISION), table_sha256=sha(table), evidence=evidence, scores=rows)
    summary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    main = [row for row in rows if row["operator"] == ">="]
    fig = r.plots._figure("YOLO11n ile dayanıklılık değerlendirmesi",
                          "Aynı 50 test görüntüsü   •   ROI   •   IoU ≥ 0,50   •   Güven eşiği 0,50", 11, 6)
    labels = ["Temiz alt küme", "3 piksel kaydırma", "Parlaklık × 0,80"]
    labels = [labels[0] + "\nReferans"] + [
        f"{label}\nF1 farkı {row['f1_delta_pp']:+.2f} yüzde puan".replace(".", ",")
        for label, row in zip(labels[1:], main[1:], strict=True)]
    r.plots._bars(fig, labels, {label: [row[key] for row in main] for label, key in
                  (("Kesinlik", "precision"), ("Duyarlılık", "recall"), ("Mikro F1", "f1"))}, percent=True)
    r.plots._save(fig, chart, False)


def check_cpu_rows(rows, stats, images, calls):
    methods = {row["method"]: row for row in rows}
    if len(methods) != len(rows) or set(methods) != {"K1", "K2", "K3-Closing", "YOLO11n"}:
        raise ValueError("Incomplete or duplicate CPU methods")
    for row in rows:
        r._require(row, n_images=images, n_measurements=calls)
        for key in ("mean_ms", "median_ms", "fps_from_mean"):
            if not math.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(key)
        if not math.isclose(row["fps_from_mean"], 1000 / row["mean_ms"], rel_tol=1e-12):
            raise ValueError("Inconsistent FPS")
    yolo = methods["YOLO11n"]
    r._require(stats, mean_ms=yolo["mean_ms"], median_ms=yolo["median_ms"], fps=yolo["fps_from_mean"])
    if not (0 < stats["min_ms"] <= stats["median_ms"] <= stats["p95_ms"] <= stats["max_ms"]
            and stats["min_ms"] <= stats["mean_ms"] <= stats["max_ms"] and stats["std_ms"] >= 0):
        raise ValueError("Invalid latency distribution")
    return yolo["mean_ms"] / methods["K3-Closing"]["mean_ms"]


def export_cpu(output):
    team = official.REPORTS
    audit = team / "yolo_cpu_check_2026-12-18.json"
    table = team / "cpu_comparison_2026-12-18.csv"
    ids = team / "benchmark_test_ids.txt"
    record = read_object(audit)
    test = read_object(REPORT / (TEST_REPORT + ".json"))
    cfg = read_object(Path("configs/yolo.json"))["benchmark"]
    count = cfg["sample_count"]
    calls = count * cfg["repeats"]
    # Git may check out the published LF list with CRLF on Windows.
    canonical = ids.read_bytes().replace(b"\r\n", b"\n")
    names = canonical.decode("utf-8").splitlines()
    if len(names) != count or len(set(names)) != count or not all(names):
        raise ValueError("Invalid benchmark IDs")
    r._require(record, status="passed", id_and_repeat_order_checked=True, zero_failures=True,
               image_hashes_checked=count, ids_sha256=sha256(canonical).hexdigest(),
               model_sha256=official.MODEL, method_config_sha256=official.METHOD,
               manifest_sha256=test["manifest_sha256"], id_map_sha256=test["id_map_sha256"])
    r._require(record["protocol"], threads=1, batch=cfg["batch"], warmup=cfg["warmup"],
               repeats=cfg["repeats"], image_count=count, measured_calls_per_method=calls,
               image_order_identical=True)
    ratio = check_cpu_rows(record["comparison"], record["statistics"], count, calls)
    r._require(record, yolo_mean_ms_divided_by_selected_classical_mean_ms=ratio)
    r._compare_csv(table, record["comparison"])
    for key in ("measurements_sha256", "run_meta_sha256"):
        if len(bytes.fromhex(record[key])) != 32:
            raise ValueError(key)
    env = record["shared_environment"]
    if not env["cpu"] or env["ram_bytes"] <= 0:
        raise ValueError("Incomplete CPU environment")
    result = dict(method="YOLO11n", raw_measurements_recomputed=False,
                  sources_sha256_lf={p.as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                     for p in (audit, table, ids)}, team_audit=record)
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "yolo11n_cpu_results_001.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--roi-archive", type=Path)
    mode.add_argument("--cpu", action="store_true")
    parser.add_argument("--chart", type=Path, default=d.DELIVERY / "yolo11n_robustness_001.png")
    args = parser.parse_args()
    if args.cpu:
        export_cpu(args.output)
    elif args.roi_archive:
        export_roi(args.roi_archive, args.output, args.chart)
    else:
        export(args.output)
