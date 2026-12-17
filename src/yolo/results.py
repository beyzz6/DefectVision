"""Verify archived YOLO runs and render technical results without model inference."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from src.evaluation import evaluate
from src.evaluation.evaluate import CLASSES, digest

from . import error_analysis as errors
from . import plots
from .config import load_config
from .evaluation import validate_decision
from .import_training import MAP, _arguments, _results
from .metadata import canonical_sha256, utc_now, write_model_meta
from .run import read_image
from .thresholds import check_checkpoint, check_inputs, effective_config, experiment, image_digest, read_object
from .validate_dataset import valid_sha256

BASE = Path("artifacts/yolo")
TRAIN = "yolo11n_full_001"
SWEEP = "yolo11n_val_sweep_001"
EVAL = "yolo11n_val_eval_001"


def _require(record, **expected):
    for key, value in expected.items():
        if key not in record or type(record[key]) is not type(value) or record[key] != value:
            raise ValueError(f"Missing or inconsistent {key}")


def _metric(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"Invalid metric: {value}")
    return value


def validate_metrics(meta, counts):
    canonical_sha256(meta)
    rows = meta["per_class"]
    if len(rows) != len(CLASSES):
        raise ValueError("Incomplete per_class")
    for i, (name, row) in enumerate(zip(CLASSES, rows, strict=True)):
        _require(row, class_id=i, class_name=name, n_gt=counts[i])
        for field in ("precision", "recall", "ap50", "ap50_95"):
            if counts[i]:
                _metric(row[field])
            elif row[field] is not None:
                raise ValueError("Metrics without GT")
    _metric(meta["pr_confidence"])
    for field, source in (("precision", "precision"), ("recall", "recall"),
                          ("map50", "ap50"), ("map50_95", "ap50_95")):
        values = [r[source] for r in rows if r["n_gt"]]
        if not values or not math.isclose(_metric(meta["overall"][field]), sum(values) / len(values)):
            raise ValueError(f"Inconsistent overall {field}")
    cm = meta["confusion_matrix"]
    _require(cm, rows="predicted", columns="true", labels=[*CLASSES, "background"], confidence=0.25, iou=0.45)
    matrix = cm["matrix"]
    n = len(CLASSES) + 1
    if (len(matrix) != n or any(len(row) != n or any(type(v) is not int or v < 0 for v in row)
                               for row in matrix) or matrix[-1][-1]
            or [sum(col) for col in zip(*matrix)][:-1] != counts):
        raise ValueError("Invalid confusion matrix")


def _compare_csv(path, rows):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows]
        if reader.fieldnames != list(rows[0]) or list(reader) != expected:
            raise ValueError(f"Stored evaluator results disagree: {path}")


def replay(common, spec, gt, predictions):
    if not gt or gt.keys() != predictions.keys():
        raise ValueError("Missing or extra predictions")
    evaluate.require_valid_rows(predictions, gt, spec, prediction=True)
    if any(row.get("status") != "ok" for row in predictions.values()):
        raise ValueError("Failed prediction")
    summaries = []
    for threshold, inclusive in evaluate.THRESHOLDS:
        summary, images, classes = evaluate.score_images(
            list(gt), gt, predictions, threshold, inclusive, spec, "complete"
        )
        folder = common if inclusive else common / "iou_gt_0_33"
        _compare_csv(folder / "per_image.csv", images)
        _compare_csv(folder / "per_class_recall.csv", classes)
        summaries.append(summary)
    _compare_csv(common / "summary.csv", summaries)
    return [dict({k: v for k, v in row.items() if not k.endswith("_ms")},
                 operator=">=" if inclusive else ">")
            for row, (_, inclusive) in zip(summaries, evaluate.THRESHOLDS, strict=True)]


def _training(folder, imported, sweep):
    config = folder / "source/configs/yolo.json"
    cfg = load_config(config)
    source = digest(config)
    info, model = check_checkpoint(folder / "weights/best.pt", imported / "model_meta.json",
                                   source, config=cfg)
    args, _ = _arguments(folder / "args.yaml", config, cfg)
    history = _results(folder / "results.csv", args["epochs"])
    for part in ("train", "val"):
        for loss in ("box", "cls", "dfl"):
            if min(history[f"{part}/{loss}_loss"]) < 0:
                raise ValueError("Negative loss")
    for key in ("precision", "recall", "mAP50", "mAP50-95"):
        if f"metrics/{key}(B)" not in history:
            raise ValueError(f"Missing training metric {key}")
    best = history[MAP].index(max(history[MAP])) + 1
    env = read_object(folder / "colab_run_info.json")
    _require(info, checkpoints_verified=True, completed_epochs=args["epochs"], actual_batch=args["batch"],
             config_canonical_sha256=canonical_sha256(cfg), csv_best_validation_epoch=best,
             csv_best_validation_map50_95=max(history[MAP]), training_environment=env,
             **{name + "_sha256": digest(folder / name) for name in ("results.csv", "args.yaml")})
    _require(env, run_name=folder.name, best_checkpoint_sha256=model, ultralytics=info["ultralytics_version"],
             epochs_completed=args["epochs"], config_sha256=source, instructor_approval=info["approval_status"])
    decision = validate_decision(sweep / "threshold_decision.json", cfg, info, model, source, config_path=config)
    _require(decision, experiment_id=sweep.name, seed=args["seed"])
    summary = dict(training_id=folder.name, model=info["model_name"], epochs=args["epochs"],
                   batch=args["batch"], seed=args["seed"], imgsz=args["imgsz"], gpu=env["gpu"],
                   ultralytics_version=env["ultralytics"], approval_status=info["approval_status"],
                   starting_weights=cfg["model"]["pretrained_weights"], method=env["training_method"],
                   csv_best_validation_epoch=best, csv_best_validation_map50_95=max(history[MAP]),
                   best_validation_epoch=info["best_validation_epoch"])
    epochs = [dict(zip(history, row, strict=True)) for row in zip(*history.values(), strict=True)]
    return cfg, info, decision, summary, epochs


def _evaluation(folder, data, export, split, official_hash, cfg, info, decision, decision_hash, source):
    spec = experiment(folder.name, split, False, cfg)
    meta = read_object(folder / "run_meta.json")
    _require(meta, **spec, complete=True)
    batch, common = folder / "real" / folder.name, folder / "common" / folder.name
    manifest, truth = data / "manifest.csv", data / "ground_truth.jsonl"
    audit = read_object(export / "export_audit.json")
    if split == "test":
        if not valid_sha256(official_hash) or digest(manifest) != official_hash.lower():
            raise ValueError("Test requires an independently verified manifest SHA256")
        _require(audit, dataset="full")
    else:
        _require(info, export_audit_sha256=digest(export / "export_audit.json"))
        _require(audit, dataset="yolo_train_val")
    if audit.get("is_mock", False) is not False:
        raise ValueError("Mock export")
    scope, paths, truth_rows, hashes = check_inputs(export.resolve(), manifest, truth, split, spec)
    gt = {sid: truth_rows[sid] for sid in scope}
    if split == "val":
        _require(decision, **hashes)
    count = len(gt)
    method = batch / "method_config.json"
    confidence = decision["selected_confidence"]
    settings = effective_config(cfg, confidence)
    if canonical_sha256(read_object(method)) != canonical_sha256(settings):
        raise ValueError("Invalid effective config")
    identity = dict(spec, model_sha256=decision["model_sha256"],
                    method_config_sha256=decision["method_config_sha256"])
    locks = dict(identity, **hashes)
    _require(evaluate.read_config(folder / "experiment.json"), **locks)
    _require(meta, **locks, complete=True, n_expected=count, model_name=info["model_name"],
             decision_sha256=decision_hash, source_config_sha256=source, operating_confidence=confidence,
             ultralytics_version=info["ultralytics_version"])
    _require(meta["validator_options"], split=split, device="cpu", imgsz=cfg["training"]["imgsz"],
             max_det=cfg["inference"]["max_det"], iou=cfg["inference"]["iou"], seed=spec["seed"])
    _require(read_object(batch / "run_meta.json"), **identity, complete=True, n_expected=count,
             n_processed=count, n_errors=0, config=settings, config_sha256=digest(method),
             source_config_sha256=source, source_config_canonical_sha256=canonical_sha256(cfg),
             manifest_sha256=hashes["manifest_sha256"], id_map_sha256=hashes["id_map_sha256"],
             model_name=info["model_name"], weight_sha256_status="valid")
    _require(decision, method_config_sha256=digest(method))
    _require(read_object(common / "run_meta.json"), **locks, status="complete", n_errors=0,
             n_failed_images=0, failed_ids=[], measured_ids=list(gt), n_measured_images=count,
             n_split_images=count, n_requested_images=count, config_sha256=digest(folder / "experiment.json"),
             predictions_sha256=digest(batch / "predictions.jsonl"),
             prediction_errors_sha256=digest(batch / "errors.jsonl"))
    if any(evaluate.read_jsonl(p / "errors.jsonl") for p in (batch, common)):
        raise ValueError("Archived errors")
    predictions = evaluate.read_jsonl(batch / "predictions.jsonl")
    summaries = replay(common, spec, gt, predictions)
    if split == "val":
        selected = next(row for row in decision["candidates"] if row["confidence"] == confidence)
        _require(summaries[0], **{key: selected[key] for key in ("tp", "fp", "fn", "n_images")})
    if any(b["confidence"] < confidence for r in predictions.values() for b in r["boxes"]):
        raise ValueError("Prediction below decision threshold")
    return meta, gt, predictions, paths, summaries


def _csv(path, rows):
    evaluate.write_csv(path, list(rows[0]), rows)


def _render(out, meta, training, epochs, decision, summaries, gt, predictions, paths, limits, sources):
    events, classes, sizes = errors.analyze(gt, predictions, limits, summaries[0])
    validate_metrics(meta, [r["n_gt"] for r in classes])
    figures, examples, tables = (out / name for name in ("figures", "examples", "tables"))
    for folder in (figures, examples, tables):
        folder.mkdir()
    local = {k: meta[k] for k in ("overall", "pr_confidence", "pr_basis", "validator_options", "confusion_matrix")}
    write_model_meta(tables / "classified.json", local)
    write_model_meta(tables / "training.json", training)
    cm = local["confusion_matrix"]
    matrix = [dict(predicted=label, **dict(zip(cm["labels"], row, strict=True)))
              for label, row in zip(cm["labels"], cm["matrix"], strict=True)]
    for name, rows in (("epochs", epochs), ("confidence", decision["candidates"]), ("common", summaries),
                       ("classified_per_class", meta["per_class"]), ("confusion_matrix", matrix),
                       ("size_errors", sizes), ("class_errors", classes), ("events", events)):
        _csv(tables / f"{name}.csv", rows)
    chart_sources = plots.charts(figures, meta, epochs, decision, classes, sizes, limits)
    index = []
    for number, (reason, focus, rows) in enumerate(errors.examples(events), 1):
        sid = focus["sample_id"]
        image = read_image(paths[sid], gt[sid])
        stem = f"{reason}_{number:02d}"
        plots.example(examples, stem, image, gt[sid]["boxes"], predictions[sid]["boxes"],
                      reason, focus, rows, meta)
        index.append(dict(file=stem + ".png", detail=stem + "_detail.png",
                          reason=errors.REASONS[reason], **focus))
    _csv(tables / "examples_index.csv", index)
    if image_digest(paths) != meta["images_sha256"]:
        raise ValueError("Image inputs changed during rendering")
    return dict(chart_sources=chart_sources, source_sha256=sources, area_limits_px2=limits,
                area_method="validation GT, linear P33/P67, upper bound inclusive",
                evaluation_id=meta["experiment_id"], validation_decision_id=decision["experiment_id"],
                training_id=training["training_id"], approval_status=training["approval_status"],
                operating_confidence=meta["operating_confidence"], pr_confidence=meta["pr_confidence"],
                common_protocols=evaluate.THRESHOLDS, dpi=plots.DPI,
                **{k: v for k, v in meta.items() if k.endswith("_sha256")})


def generate(*, experiment_id, split="val", evaluation=None, training=BASE / "training" / TRAIN,
             imported=BASE / "imported" / TRAIN, sweep=BASE / "real/thresholds" / SWEEP,
             data=Path("artifacts/data"), export=Path("data/processed/yolo"),
             output=BASE / "results", official_hash=None):
    if split not in ("val", "test") or (split == "test" and (not evaluation or not valid_sha256(official_hash))):
        raise ValueError("Explicit test evaluation and official manifest SHA256 required")
    if split == "val" and official_hash is not None:
        raise ValueError("Unexpected test lock for validation")
    evaluate.validate_config(dict(experiment_id=experiment_id, split=split, method="yolo",
                                  prediction_kind="yolo", seed=0, is_mock=False, condition="clean"))
    dest = Path(output).resolve() / split / experiment_id
    if dest.exists() or dest.resolve() != dest:
        raise FileExistsError(dest)
    folder = Path(evaluation or BASE / "real/evaluation" / EVAL).resolve()
    training, imported, sweep, data, export = map(Path, (training, imported, sweep, data, export))
    cfg, info, decision, summary, epochs = _training(training, imported, sweep)
    config = training / "source/configs/yolo.json"
    meta, gt, pred, paths, scores = _evaluation(
        folder, data, export, split, official_hash, cfg, info, decision,
        digest(sweep / "threshold_decision.json"), digest(config),
    )
    validation = {k: v for k, v in evaluate.read_jsonl(sweep / "ground_truth.jsonl").items()
                  if v["split"] == "val"}
    archived = evaluate.read_manifest(sweep / "manifest.csv")
    if split == "test" and gt.keys() & {k for k, v in archived.items() if v["split"] != "test"}:
        raise ValueError("Test IDs overlap training or validation")
    limits = errors.validation_limits(validation)
    sources = {}
    files = {
        "training": (training, ["results.csv", "args.yaml", "colab_run_info.json", "source/configs/yolo.json"]),
        "import": (imported, ["model_meta.json"]), "data": (data, ["manifest.csv", "ground_truth.jsonl"]),
        "export": (export, ["export_audit.json", "id_map.csv", "data.yaml"]),
        "sweep": (sweep, ["threshold_decision.json", "threshold_candidates.csv", "config.json",
                          "manifest.csv", "ground_truth.jsonl", "id_map.csv"]),
        "evaluation": (folder, ["run_meta.json", "experiment.json"]),
        "batch": (folder / "real" / folder.name,
                  ["run_meta.json", "predictions.jsonl", "errors.jsonl", "method_config.json"]),
        "common": (folder / "common" / folder.name,
                   ["run_meta.json", "summary.csv", "errors.jsonl", "per_class_recall.csv", "per_image.csv",
                    "iou_gt_0_33/per_image.csv", "iou_gt_0_33/per_class_recall.csv"]),
    }
    for role, (root, names) in files.items():
        sources.update({f"{role}/{name}": digest(root / name) for name in names})
    summary.update(train_images=sum(r["split"] == "train" for r in archived.values()),
                   validation_images=len(validation), config_sha256=info["config_sha256"],
                   config_canonical_sha256=canonical_sha256(cfg))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        details = _render(stage, meta, summary, epochs, decision, scores, gt, pred, paths, limits, sources)
        for role, (root, names) in files.items():
            for name in names:
                if sources[f"{role}/{name}"] != digest(root / name):
                    raise ValueError(f"Source changed while rendering: {role}/{name}")
        outputs = {p.relative_to(stage).as_posix(): digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        report = dict(details, experiment_id=experiment_id, split=split, is_mock=False, complete=True,
                      outputs=list(outputs), created_at=utc_now())
        write_model_meta(stage / "run_meta.json", report)
        outputs["run_meta.json"] = digest(stage / "run_meta.json")
        write_model_meta(stage / "output_manifest.json", outputs)
        stage.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description="Render verified YOLO results from stored detections",
                                     allow_abbrev=False)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--official-hash", help="Independent test manifest SHA256, test only")
    for name in ("evaluation", "training", "imported", "sweep", "data", "export", "output"):
        parser.add_argument("--" + name, type=Path, default=argparse.SUPPRESS)
    try:
        print(generate(**vars(parser.parse_args())))
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
