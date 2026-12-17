from __future__ import annotations

import csv
import shutil
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from src.data.export_yolo import to_yolo_label
from src.evaluation import evaluate
from src.evaluation.evaluate import CLASSES

from .config import DEFAULT_CONFIG_PATH, load_config
from .inference import _array, load_model
from .metadata import canonical_sha256, utc_now, write_model_meta
from .run import run_batch
from .thresholds import (
    OUTPUT, TIE_BREAK, candidates, check_checkpoint, check_inputs, cli,
    experiment, image_digest, output_folder, read_object, score_candidate, select_best,
)
from .weights import calculate_sha256


def _values(value, shape, *, counts=False):
    array = _array(value)
    if array.shape != shape or (array < 0).any():
        raise ValueError(f"Invalid metric values or shape, expected {shape}")
    if counts:
        if not np.equal(array, np.floor(array)).all():
            raise ValueError("Expected integral counts")
        return array.astype(int)
    if (array > 1).any():
        raise ValueError("Metrics must be in [0, 1]")
    return array


def extract_metrics(metrics):
    from ultralytics.utils.metrics import smooth

    names = dict(enumerate(CLASSES))
    if getattr(metrics, "names", None) != names:
        raise ValueError("Unexpected validator class order")
    n = len(names)
    counts = _values(getattr(metrics, "nt_per_class", None), (n,), counts=True)
    cm = getattr(metrics, "confusion_matrix", None)
    if getattr(cm, "names", names) != names:
        raise ValueError("Unexpected confusion matrix class order")
    matrix = _values(getattr(cm, "matrix", None), (n + 1, n + 1), counts=True)
    if matrix[-1, -1] or not np.array_equal(matrix[:, :n].sum(axis=0), counts):
        raise ValueError("Confusion matrix disagrees with ground truth counts")
    box = getattr(metrics, "box", None)
    size = int(np.count_nonzero(counts))
    indices = _values(getattr(box, "ap_class_index", None), (size,), counts=True)
    if sorted(indices.tolist()) != np.flatnonzero(counts).tolist():
        raise ValueError("Invalid ap_class_index")
    overall = dict(map50=None, map50_95=None, precision=None, recall=None)
    classes = [
        dict(class_id=i, class_name=name, n_gt=int(counts[i]), reason="no_ground_truth",
             ap50=None, ap50_95=None, precision=None, recall=None)
        for i, name in names.items()
    ]
    pr_confidence = None
    if size:
        for key, attr in zip(overall, ("map50", "map", "mp", "mr"), strict=True):
            overall[key] = float(_values(getattr(box, attr, None), ()))
        scores = {
            key: _values(getattr(box, attr, None), (size,))
            for key, attr in (("ap50", "ap50"), ("ap50_95", "ap"), ("precision", "p"), ("recall", "r"))
        }
        for pos, i in enumerate(indices):
            classes[i].update({k: float(v[pos]) for k, v in scores.items()}, reason=None)
        grid = _array(getattr(box, "px", None))
        if grid.ndim != 1 or not grid.size:
            raise ValueError("Missing confidence grid")
        curves = _values(getattr(box, "f1_curve", None), (size, grid.size))
        pr_confidence = float(_values(grid, grid.shape)[smooth(curves.mean(0), 0.1).argmax()])
    return {
        "overall": overall, "per_class": classes, "reason": None if size else "no_ground_truth",
        "pr_confidence": pr_confidence, "pr_basis": "Ultralytics smoothed mean F1 maximum at IoU 0.50",
        "confusion_matrix": {
            "matrix": matrix.tolist(), "rows": "predicted", "columns": "true",
            "labels": [*CLASSES, "background"], "confidence": 0.25, "iou": 0.45,
        },
    }


def validate_decision(path, cfg, info, model_hash, config_hash, *, config_path=None):
    decision = read_object(path)
    canonical_sha256(decision)
    base = Path(path).resolve().parent
    if config_hash != decision.get("source_config_sha256") and (
        not config_path or calculate_sha256(config_path) != config_hash
        or canonical_sha256(load_config(config_path)) != canonical_sha256(cfg)
    ):
        raise ValueError("Invalid source config identity")
    if canonical_sha256(cfg) != decision.get("source_config_canonical_sha256"):
        raise ValueError("Source or method config changed")
    values = candidates(cfg)
    expected = {
        "complete": True, "is_mock": False, "method": "yolo", "model_name": cfg["model"]["name"],
        "condition": "clean", "selection_split": "val", "split": "val", "prediction_kind": "yolo",
        "comparison_iou": 0.5, "comparison_operator": ">=", "tie_break": TIE_BREAK,
        "selection_metric": "class_agnostic_micro_f1", "confidence_candidates": values,
        "model_sha256": model_hash, "manifest_sha256": info.get("manifest_sha256"),
        "id_map_sha256": info.get("id_map_sha256"),
        "validation_manifest_sha256": info.get("manifest_sha256"),
        "ground_truth_sha256": info.get("ground_truth_sha256"),
        "nms_iou": cfg["inference"]["iou"], "max_det": cfg["inference"]["max_det"],
    }
    if any(type(decision.get(k)) is not type(v) or decision[k] != v for k, v in expected.items()):
        raise ValueError("Invalid, mock or mismatched validation decision")
    for name, key in (("manifest.csv", "manifest_sha256"), ("ground_truth.jsonl", "ground_truth_sha256"),
                      ("id_map.csv", "id_map_sha256"), ("config.json", "source_config_sha256"),
                      ("threshold_candidates.csv", "candidates_csv_sha256")):
        source = base / name
        if (source.resolve() != source or not source.is_file()
                or calculate_sha256(source) != decision.get(key)):
            raise ValueError(f"Missing or changed selection file: {name}")
    if canonical_sha256(load_config(base / "config.json")) != canonical_sha256(cfg):
        raise ValueError("Archived config differs")
    scope = {k: v for k, v in evaluate.read_manifest(base / "manifest.csv").items() if v["split"] == "val"}
    truth = evaluate.read_jsonl(base / "ground_truth.jsonl")
    if not scope or {sid for sid, r in truth.items() if r.get("split") == "val"} != scope.keys():
        raise ValueError("Invalid archived validation scope")
    for sid in scope:
        evaluate.validate_record(truth[sid], scope, decision)
    rows = decision.get("candidates")
    if not isinstance(rows, list) or len(rows) != len(values):
        raise ValueError("Incomplete candidate comparison")
    with (base / "threshold_candidates.csv").open(encoding="utf-8", newline="") as stream:
        table = list(csv.DictReader(stream))
    if len(table) != len(rows):
        raise ValueError("Incomplete candidate CSV")
    identity = {key: decision[key] for key in (
        "manifest_sha256", "id_map_sha256", "model_sha256", "source_config_sha256",
        "source_config_canonical_sha256",
    )}
    n_gt = sum(len(truth[sid]["boxes"]) for sid in scope)
    experiment(decision.get("experiment_id"), "val", False, cfg)
    for i, (row, value) in enumerate(zip(rows, values, strict=True)):
        if (not isinstance(row, dict) or any(type(row.get(k)) is not int or row[k] < 0
                for k in ("tp", "fp", "fn", "n_errors", "n_images"))
                or row["tp"] + row["fn"] != n_gt or row["n_images"] != len(scope) or row["n_errors"]):
            raise ValueError("Invalid candidate in decision")
        spec = experiment(f"{decision['experiment_id']}-c{i + 1}", "val", False, cfg)
        folder = base / "real" / spec["experiment_id"]
        if folder.resolve() != folder:
            raise ValueError("Invalid candidate path")
        try:
            replay = score_candidate(folder, spec, cfg, scope, truth, identity, value)
        except (OSError, KeyError, TypeError) as exc:
            raise ValueError("Missing or corrupt candidate files") from exc
        if (canonical_sha256(row) != canonical_sha256(replay)
                or table[i] != {k: "" if v is None else str(v) for k, v in replay.items()}):
            raise ValueError("Candidate differs from archived evaluation")
    best = select_best(rows)
    confidence = decision.get("selected_confidence")
    if (confidence != best["confidence"] or type(confidence) is bool
            or decision.get("method_config_sha256") != best["method_config_sha256"]):
        raise ValueError("Selected confidence or method config changed")
    return decision


def _stage(root, local, paths, truth, split):
    images = local / "images" / split
    labels = local / "labels" / split
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for sid, path in paths.items():
        label = root / "labels" / split / (path.stem + ".txt")
        gt = truth[sid]
        expected = [to_yolo_label(b, gt["width"], gt["height"])[0] for b in gt["boxes"]]
        if label.resolve() != label or label.read_text(encoding="ascii").splitlines() != expected:
            raise ValueError(f"Export labels differ from ground truth: {sid}")
        shutil.copyfile(path, images / path.name)
        shutil.copyfile(label, labels / label.name)
    data = local / "data.yaml"
    spec = {"path": str(local), "train": f"images/{split}", "val": f"images/{split}",
            split: f"images/{split}", "names": list(CLASSES)}
    data.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return data


def validate_classes(model, root, paths, truth, cfg, split):
    release = version("ultralytics")
    if release != "8.3.202":
        raise ValueError(f"Unsupported validator version: {release}")
    from ultralytics.models.yolo.detect.val import DetectionValidator

    class CheckedValidator(DetectionValidator):
        def get_stats(self):
            files = self.dataloader.dataset.im_files
            if (self.seen != len(paths) or len(files) != len(paths)
                    or {Path(p).name for p in files} != {p.name for p in paths.values()}):
                raise ValueError("Validator skipped or substituted images")
            return super().get_stats()

    options = dict(
        split=split, conf=0.001, iou=cfg["inference"]["iou"], max_det=cfg["inference"]["max_det"],
        imgsz=cfg["training"]["imgsz"], device="cpu", batch=cfg["training"]["batch"], workers=0,
        rect=True, half=False, augment=False, agnostic_nms=False, single_cls=False,
        plots=True, save_json=False, save_txt=False, cache=False, seed=cfg["training"]["seed"],
    )
    with TemporaryDirectory() as tmp:
        local = Path(tmp).resolve()
        data = _stage(root, local, paths, truth, split)
        metrics = model.val(validator=CheckedValidator, data=str(data), project=str(local),
                            name="validation", **options)
        result = extract_metrics(metrics)
        counts = [0] * len(CLASSES)
        for sid in paths:
            for box in truth[sid]["boxes"]:
                counts[box["class_id"]] += 1
        if counts != [row["n_gt"] for row in result["per_class"]]:
            raise ValueError("Validator did not evaluate all ground truth labels")
    return dict(result, validator_options=options, ultralytics_version=release)


def run_evaluation(
    *, manifest, ground_truth, data_root, experiment_id, model_path, training_meta,
    split="val", config=DEFAULT_CONFIG_PATH, decision=None, expected_sha256=None, output_root=OUTPUT,
):
    if split not in ("val", "test") or (split == "test" and not decision):
        raise ValueError("Use val or test with a frozen validation decision for test")
    cfg = load_config(config)
    spec = experiment(experiment_id, split, False, cfg)
    source_hash = calculate_sha256(config)
    info, model_hash = check_checkpoint(model_path, training_meta, source_hash, expected_sha256, config=cfg)
    locked = validate_decision(decision, cfg, info, model_hash, source_hash, config_path=config) if decision else None
    root = Path(data_root).resolve()
    scope, paths, truth, hashes = check_inputs(root, manifest, ground_truth, split, spec)
    if split == "val" and any(info.get(k) != hashes[k] for k in
                              ("manifest_sha256", "ground_truth_sha256", "id_map_sha256")):
        raise ValueError("Validation inputs differ from training")
    if split == "val" and locked and locked.get("images_sha256") != hashes["images_sha256"]:
        raise ValueError("Validation images differ from the decision")
    out = output_folder(output_root, "evaluation", spec)
    report = out / "run_meta.json"
    meta = {
        **spec, **hashes, "model_sha256": model_hash, "model_name": cfg["model"]["name"],
        "source_config_sha256": source_hash, "complete": False, "n_expected": len(scope),
        "operating_confidence": locked["selected_confidence"] if locked else None,
        "decision_sha256": calculate_sha256(decision) if decision else None,
    }
    write_model_meta(report, meta)
    model, weight = load_model(model_path, model_hash)
    if locked:
        meta["method_config_sha256"] = locked["method_config_sha256"]
        best = select_best(locked["candidates"])
        method = Path(decision).parent / "real" / best["experiment_id"] / "method_config.json"
        batch = run_batch(
            manifest=manifest, data_root=root, split=split, experiment_id=experiment_id,
            output_dir=out, is_mock=False, config=config, model_path=model_path,
            expected_sha256=model_hash, confidence=meta["operating_confidence"],
            _model_loader=lambda *_: (model, weight), _decision=locked, _method_bytes=method.read_bytes(),
        )
        if not read_object(batch / "run_meta.json").get("complete"):
            raise ValueError("Incomplete operating point predictions")
        exp = out / "experiment.json"
        write_model_meta(exp, {**spec, **hashes, "model_sha256": model_hash,
                               "method_config_sha256": meta["method_config_sha256"]})
        _, scored = evaluate.evaluate(
            Path(manifest), Path(ground_truth), batch / "predictions.jsonl", exp, out / "common",
            prediction_errors=batch / "errors.jsonl", method_config=batch / "method_config.json",
            model=Path(model_path),
        )
        if scored["status"] != "complete":
            raise ValueError("Incomplete common evaluation")
    metrics = validate_classes(model, root, paths, truth, cfg, split)
    if (image_digest(paths) != hashes["images_sha256"] or calculate_sha256(model_path) != model_hash
            or calculate_sha256(config) != source_hash or calculate_sha256(manifest) != hashes["manifest_sha256"]
            or calculate_sha256(ground_truth) != hashes["ground_truth_sha256"]):
        raise ValueError("Evaluation inputs changed")
    write_model_meta(report, dict(meta, **metrics, complete=True, created_at=utc_now()))
    return out


if __name__ == "__main__":
    cli(run_evaluation, evaluation=True)
