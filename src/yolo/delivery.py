"""Build and independently check a portable, validation-only YOLO sample."""

import argparse
import hashlib
import json
import platform
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from app import data_loader as ui
from app.visualization import draw_comparison
from src.evaluation import evaluate

from . import error_analysis, results
from .environment import collect_environment
from .metadata import utc_now
from .package_benchmark import CANDIDATE
from .thresholds import image_digest, read_object
from .validate_dataset import valid_sha256
from .weights import calculate_sha256 as sha, get_model_source

BASE = results.BASE
TRAINING = BASE / "training" / results.TRAIN
IMPORTED = BASE / "imported" / results.TRAIN
SWEEP = BASE / "real/thresholds" / results.SWEEP
EVALUATION = BASE / "real/evaluation" / results.EVAL
REPORT = BASE / "results/val/yolo11n_val_results_001"
DATA = Path("artifacts/data")
EXPORT = Path("data/processed/yolo")
DELIVERY = BASE / "delivery"
BENCHMARK = BASE / "benchmark_packages/yolo11n_cpu_001.zip"
SPEC = dict(split="val", is_mock=False, condition="clean", method="yolo", prediction_kind="yolo")
TABLES = ("manifest.csv", "ground_truth.jsonl", "predictions.jsonl", "errors.jsonl")
README = """# YOLO11n validation örnekleri

ZIP'i boş bir klasöre açın. previews/ altında doğrudan açılabilen karşılaştırmalar var.
Numaralar run_meta.json içindeki selection sırasını izler. Bunlar seçilmiş örneklerdir.
Alt küme için başarı metriği hesaplanmadı. Tahminler kayıtlıdır, ağırlık gerekmez.

Arayüzde Gerçek sonuçlar ve clean koşulunu seçin. Veri kökü olarak açılan klasörü,
Manifest CSV, Ground truth JSONL, YOLO tahmin JSONL ve Run metadata JSON için
sırasıyla manifest.csv, ground_truth.jsonl, predictions.jsonl ve run_meta.json
dosyalarının tam yollarını girin. Diğer dosya alanlarını boş bırakın.

Örnek seçicinin get_sample_ids(manifest, split="val") kullanması gerekir.
Yalnız test seçen sürümde liste boş kalır. Split değerlerini değiştirmeyin.
Referans ve ham anotasyon dosyaları sağlanmadığı için ilgili alanlar boştur.
Gerçek kutular ground_truth.jsonl içindedir. Referans panelini boşken atlayın.
"""


def _checked_report(meta, gt, pred, primary):
    files = read_object(REPORT / "output_manifest.json")
    report = read_object(REPORT / "run_meta.json")
    results._require(report, complete=True, is_mock=False, split="val", experiment_id=REPORT.name,
                     evaluation_id=EVALUATION.name, validation_decision_id=SWEEP.name,
                     training_id=TRAINING.name, operating_confidence=meta["operating_confidence"],
                     **{k: v for k, v in meta.items() if k.endswith("_sha256")})
    if set(files) != set(report["outputs"]) | {"run_meta.json"}:
        raise ValueError("Incomplete results manifest")
    for name, digest in files.items():
        if not re.fullmatch(r"(?:(?:figures|examples|tables)/)?[\w-]+\.(?:csv|json|png|svg)", name):
            raise ValueError("Unsafe results path")
        path = REPORT / name
        if path.resolve() != path.absolute() or sha(path) != digest:
            raise ValueError(f"Changed result: {name}")
    sources = report["source_sha256"]
    results._require(sources, **{
        "batch/predictions.jsonl": sha(EVALUATION / "real" / EVALUATION.name / "predictions.jsonl"),
        "evaluation/run_meta.json": sha(EVALUATION / "run_meta.json"),
    })
    limits = error_analysis.validation_limits(gt)
    results._require(report, area_limits_px2=limits)
    events, classes, _ = error_analysis.analyze(gt, pred, limits, primary)
    results.validate_metrics(meta, [row["n_gt"] for row in classes])
    results._compare_csv(REPORT / "tables/events.csv", events)
    index = []
    for i, (reason, focus, _) in enumerate(error_analysis.examples(events), 1):
        stem = f"{reason}_{i:02d}"
        index.append(dict(file=stem + ".png", detail=stem + "_detail.png",
                          reason=error_analysis.REASONS[reason], **focus))
    results._compare_csv(REPORT / "tables/examples_index.csv", index)
    if any("examples/" + row["file"] not in files for row in index):
        raise ValueError("Untracked result preview")
    return index, sources


def select_examples(index, gt):
    chosen = {}
    covered = set()
    reasons = set()
    for row in index:
        sid = row["sample_id"]
        if sid not in gt or gt[sid]["split"] != "val" or gt[sid]["is_mock"] is not False:
            raise ValueError("Expected real validation sample")
        labels = {b["class_id"] for b in gt[sid]["boxes"]}
        if row["reason"] not in reasons or labels - covered or row["reason"] == error_analysis.REASONS["small"]:
            chosen.setdefault(sid, row)
            covered.update(labels)
            reasons.add(row["reason"])
    for row in index:
        if len(chosen) >= 8:
            break
        chosen.setdefault(row["sample_id"], row)
    return list(chosen.values())[:10]


def _payload(rows, gt, pred, paths, selected, source, report):
    manifest, files, selection = [], {}, []
    for number, item in enumerate(selected, 1):
        sid = item["sample_id"]
        image = f"images/{number:02d}.jpg"
        preview = f"previews/{number:02d}.png"
        if not re.fullmatch(r"[a-z]+_[0-9]+\.png", item["file"]):
            raise ValueError("Unsafe preview name")
        files[image] = paths[sid].read_bytes()
        files[preview] = (report / "examples" / item["file"]).read_bytes()
        row = rows[sid]
        manifest.append(dict(sample_id=sid, group_id=row["group_id"], reference_path="", test_path=image,
                             annotation_path="", split=row["split"], width=row["width"], height=row["height"]))
        selection.append(dict(sample_id=sid, reason=item["reason"], status=item["status"], preview=preview))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "manifest.csv"
        evaluate.write_csv(path, list(manifest[0]), manifest)
        files["manifest.csv"] = path.read_bytes()
    for name, records in (("ground_truth", gt), ("predictions", pred)):
        files[name + ".jsonl"] = "".join(
            json.dumps(records[row["sample_id"]], allow_nan=False) + "\n" for row in manifest
        ).encode()
    files["errors.jsonl"] = b""
    files["README.md"] = README.encode()
    metadata = dict(SPEC, experiment_id="yolo_ui_validation_demo_001", schema_version=evaluate.SCHEMA_VERSION,
                    complete=True, n_expected=len(manifest), n_processed=len(manifest), n_errors=0,
                    model_status="recorded_predictions_only", weights_included=False,
                    reference_available=False, selection=selection, source=source,
                    **{Path(k).stem + "_sha256": hashlib.sha256(files[k]).hexdigest() for k in TABLES})
    files["run_meta.json"] = json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False).encode()
    inventory = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["sha256.json"] = json.dumps(inventory, indent=2, sort_keys=True).encode()
    return files


def verify_demo(path, expected_sha256=None):
    if expected_sha256 is not None and sha(path) != expected_sha256:
        raise ValueError("Demo ZIP SHA256 mismatch")
    with TemporaryDirectory() as tmp, ZipFile(path) as archive:
        root = Path(tmp)
        names = archive.namelist()
        fixed = {*TABLES, "README.md", "run_meta.json", "sha256.json"}
        if any(f.orig_filename != f.filename for f in archive.infolist()):
            raise ValueError("Unsafe ZIP entry name")
        if len(names) != len(set(names)) or not fixed.issubset(names):
            raise ValueError("Duplicate or missing ZIP entry")
        if sum(f.file_size for f in archive.infolist()) > 100_000_000:
            raise ValueError("Oversized demo")
        for name in names:
            if name not in fixed and not re.fullmatch(r"images/[0-9]{2}\.jpg|previews/[0-9]{2}\.png", name):
                raise ValueError(f"Unsafe ZIP entry: {name}")
            archive.extract(name, root)
        inventory = read_object(root / "sha256.json")
        if inventory != {name: sha(root / name) for name in names if name != "sha256.json"}:
            raise ValueError("Invalid demo inventory")
        meta = ui.load_run_metadata(root / "run_meta.json")
        manifest = ui.load_manifest(root / "manifest.csv")
        scope = evaluate.read_manifest(root / "manifest.csv")
        ids = ui.get_sample_ids(manifest, split="val")
        count = len(scope)
        results._require(meta, **SPEC, complete=True, weights_included=False, n_expected=count,
                         n_processed=count, n_errors=0, model_status="recorded_predictions_only",
                         **{Path(k).stem + "_sha256": inventory[k] for k in TABLES})
        source = meta["source"]
        results._require(source, evaluation_id=results.EVAL, model="yolo11n", split="val", is_mock=False)
        for key in ("manifest_sha256", "ground_truth_sha256", "predictions_sha256"):
            if not valid_sha256(source.get(key)) or source[key] == meta[key]:
                raise ValueError(f"Invalid source identity: {key}")
        if not 0 < source["confidence"] <= 1 or source["validation_count"] <= count:
            raise ValueError("Invalid source scope")
        if not 1 <= count <= 10 or len(ids) != count or ui.load_jsonl(root / "errors.jsonl"):
            raise ValueError("Invalid validation subset")
        if [row["sample_id"] for row in meta["selection"]] != list(scope):
            raise ValueError("Invalid selection")
        gt = ui.load_ground_truth(root / "ground_truth.jsonl")
        predictions = ui.load_predictions(root / "predictions.jsonl", "yolo", "clean")
        if (gt.keys() != scope.keys() or predictions.keys() != scope.keys()
                or evaluate.read_jsonl(root / "predictions.jsonl") != predictions):
            raise ValueError("Demo IDs differ")
        evaluate.require_valid_rows(gt, scope, SPEC)
        evaluate.require_valid_rows(predictions, scope, SPEC, prediction=True)
        allowed = fixed.copy()
        for i, (sid, row) in enumerate(scope.items(), 1):
            image, preview = f"images/{i:02d}.jpg", f"previews/{i:02d}.png"
            allowed.update((image, preview))
            results._require(row, test_path=image, annotation_path="", reference_path="")
            results._require(meta["selection"][i - 1], preview=preview)
            results._require(predictions[sid], status="ok")
            if any(b["confidence"] < source["confidence"] for b in predictions[sid]["boxes"]):
                raise ValueError("Below operating confidence")
            rgb = ui.load_image(image, root)
            if rgb.shape[:2] != (row["height"], row["width"]):
                raise ValueError("Image dimensions differ")
            ui.load_image(preview, root)
            draw_comparison(rgb, predictions[sid]["boxes"], "yolo", gt[sid]["boxes"])
        if set(names) != allowed:
            raise ValueError("Unexpected files")
        return meta


def _write_demo(files, destination):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "demo.zip"
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
            for name in sorted(files):
                archive.writestr(name, files[name])
        verify_demo(path)
        with destination.open("xb") as stream:
            stream.write(path.read_bytes())


def environments(env):
    colab = {key: env.get(key) for key in (
        "python", "torch", "torchvision", "ultralytics", "numpy", "opencv", "pyyaml", "cuda",
        "gpu", "cpu", "operating_system",
    )}
    local = collect_environment()
    local.pop("interpreter")
    local.update(cpu=platform.processor(), captured_at=utc_now(), partial=True,
                 source="active .venv: collect_environment + platform.processor")
    colab.update(source="training/colab_run_info.json", partial=True)
    return colab, local


def _entry(path, category, expected=None):
    row = dict(path=path.as_posix(), category=category, status="missing", sha256=None, bytes=None)
    if path.is_file():
        actual = sha(path)
        row.update(sha256=actual, bytes=path.stat().st_size, status="present")
        if expected is not None:
            row.update(expected_sha256=expected, status="verified" if expected == actual else "unverified")
    return row


def inventory(destination, info, decision, sources, demo, environments_paths):
    env = info["training_environment"]
    items = []
    groups = {
        "training": TRAINING, "import": IMPORTED, "data": DATA, "export": EXPORT, "sweep": SWEEP,
        "evaluation": EVALUATION, "common": EVALUATION / "common" / results.EVAL,
        "batch": EVALUATION / "real" / results.EVAL,
    }
    for name, expected in sources.items():
        role, rel = name.split("/", 1)
        file = groups[role] / rel
        if (not file.absolute().is_relative_to(groups[role].absolute())
                or file.resolve() != file.absolute() or ".." in Path(rel).parts):
            raise ValueError("Unsafe source path")
        items.append(_entry(file, role, expected))
    for key in ("best", "last"):
        items.append(_entry(TRAINING / "weights" / f"{key}.pt", "checkpoint", env[key + "_checkpoint_sha256"]))
    items.append(_entry(IMPORTED / "config.json", "import", info["config_sha256"]))
    for name in ("results", "confusion_matrix", "confusion_matrix_normalized", "BoxPR_curve",
                 "BoxF1_curve", "BoxP_curve", "BoxR_curve"):
        items.append(_entry(TRAINING / f"{name}.png", "training_plot"))
    for image in sorted(TRAINING.glob("*.jpg")):
        items.append(_entry(image, "training_preview"))
    for candidate in decision["candidates"]:
        folder = SWEEP / "real" / candidate["experiment_id"]
        for name in CANDIDATE:
            items.append(_entry(folder / name, "candidate", candidate[Path(name).stem + "_sha256"]))
    index = REPORT / "output_manifest.json"
    items.append(_entry(index, "results"))
    for name, expected in read_object(index).items():
        items.append(_entry(REPORT / name, name.split("/")[0] if "/" in name else "results", expected))
    for path in environments_paths:
        items.append(_entry(path, "environment"))
    items.append(_entry(Path("reports/results/yolo") / (REPORT.name + ".json"), "summary"))
    items.append(_entry(demo, "ui_demo"))
    benchmark = _entry(BENCHMARK, "benchmark_package")
    if BENCHMARK.is_file():
        with ZipFile(BENCHMARK) as bundle:
            index = json.loads(bundle.read("package.json"))
            decision_file = index["files"]["validation/threshold_decision.json"]
            valid = (index["model_sha256"] == info["best_checkpoint_sha256"]
                     and index["files"]["model/best.pt"] == index["model_sha256"]
                     and decision_file == sources["sweep/threshold_decision.json"]
                     and len(bundle.namelist()) == len(index["files"]) + 1
                     and all(hashlib.sha256(bundle.read(k)).hexdigest() == v for k, v in index["files"].items()))
            benchmark["status"] = "verified" if valid else "unverified"
    items.append(benchmark)
    weight = get_model_source()
    reported = env.get("pretrained_sha256")
    verified = weight.sha256 is not None and weight.sha256 == reported
    if weight.path.is_file():
        items.append(_entry(weight.path, "starting_weight", reported))
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(dict(
            captured_at=utc_now(), files=items, source_commit=info["source_commit"],
            training_source=info["training_source"], approval_status=info["approval_status"],
            starting_weight=dict(name=weight.path.name, status="verified" if verified else "unverified",
                                 local_file="present" if weight.path.is_file() else "missing",
                                 reported_sha256=reported, verified_sha256=weight.sha256 if verified else None,
                                 source="colab_run_info.json"),
            experiments={k: "not_produced" for k in ("official_test", "cpu_benchmark", "robustness")},
        ), stream, ensure_ascii=False, indent=2, allow_nan=False)


def build(output=DELIVERY):
    output = Path(output)
    demo = output / "yolo_ui_validation_demo_001.zip"
    listing = output / "yolo_delivery_inventory_001.json"
    records = [output / "colab_training_001.json", output / "windows_cpu_001.json"]
    for path in (demo, listing, *records):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    cfg, info, decision, _, _ = results._training(TRAINING, IMPORTED, SWEEP)
    env = info["training_environment"]
    results._require(info, source_commit=env["source_commit"], training_source="ultralytics_direct",
                     last_checkpoint_sha256=sha(TRAINING / "weights/last.pt"))
    results._require(env, last_checkpoint_sha256=info["last_checkpoint_sha256"],
                     args_sha256=info["args.yaml_sha256"], results_sha256=info["results.csv_sha256"])
    if not valid_sha256(env.get("pretrained_sha256")):
        raise ValueError("Missing Colab starting weight identity")
    if info.get("starting_weight_sha256") not in (None, env["pretrained_sha256"]):
        raise ValueError("Conflicting starting weight hashes")
    meta, gt, pred, paths, scores = results._evaluation(
        EVALUATION, DATA, EXPORT, "val", None, cfg, info, decision, sha(SWEEP / "threshold_decision.json"),
        sha(TRAINING / "source/configs/yolo.json"),
    )
    index, sources = _checked_report(meta, gt, pred, scores[0])
    selected = select_examples(index, gt)
    if not 6 <= len(selected) <= 10:
        raise ValueError("Insufficient distinct archived examples")
    source = dict(evaluation_id=results.EVAL, validation_count=len(gt), model=meta["model_name"],
                  split=meta["split"], is_mock=meta["is_mock"], approval_status=info["approval_status"],
                  results_id=REPORT.name, confidence=meta["operating_confidence"],
                  predictions_sha256=sources["batch/predictions.jsonl"],
                  **{k: v for k, v in meta.items() if k.endswith("_sha256")})
    files = _payload(evaluate.read_manifest(DATA / "manifest.csv"), gt, pred, paths, selected, source, REPORT)
    if image_digest(paths) != source["images_sha256"]:
        raise ValueError("Validation image bytes changed")
    output.mkdir(parents=True, exist_ok=True)
    _write_demo(files, demo)
    colab, local = environments(env)
    archived = read_object(EVALUATION / "common" / results.EVAL / "run_meta.json")
    local["archived_evaluation"] = dict(archived["evaluation_environment"],
                                        ultralytics=meta["ultralytics_version"],
                                        device=meta["validator_options"]["device"],
                                        source="evaluation and common run_meta.json")
    for path, record in zip(records, (colab, local), strict=True):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, ensure_ascii=False)
    inventory(listing, info, decision, sources, demo, records)
    return demo


def main():
    parser = argparse.ArgumentParser(description="Package or verify archived YOLO validation examples")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("--output", type=Path, default=DELIVERY)
    check = commands.add_parser("verify")
    check.add_argument("zip", type=Path)
    check.add_argument("--sha256")
    args = parser.parse_args()
    if args.command == "build":
        print(build(args.output))
    else:
        print(json.dumps(verify_demo(args.zip, args.sha256), ensure_ascii=False))


if __name__ == "__main__":
    main()
