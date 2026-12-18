"""Offline checks for the frozen December release. No model deserialization."""

import argparse
import json
import stat
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from src.evaluation import evaluate
from src.evaluation.robustness_inputs import decode, relative_name

from . import robustness as rob
from .config import DEFAULT_CONFIG_PATH, load_config
from .evaluation import _stage
from .results import BASE, SWEEP, TRAIN, _require
from .thresholds import check_inputs, experiment, read_object
from .validate_dataset import validate_dataset
from .weights import calculate_sha256 as sha

ROOT = BASE / "official_inputs"
REPORTS = Path("reports/results/data_evaluation")
MODEL = "7ebc5ac651821f48301a53a67fee6da1a65c49f11738dd593dd43fef8955242a"
METHOD = "28750d49eb94d2ebe7be7ce8b27b884f00548b1a80ebf543533f1c668d3d9180"
DECISION = BASE / "real/thresholds" / SWEEP / "threshold_decision.json"
IDS = "benchmark_test_ids.txt"
COUNTS = {"train": 800, "val": 200, "test": 500}
SUFFIXES = {".csv", ".json", ".jsonl", ".md", ".sha256", ".yaml", ".txt", ".jpg", ".png"}


def extract(archive, dest):
    if dest.resolve() != dest.absolute() or dest.is_symlink():
        raise ValueError("Redirected destination")
    with ZipFile(archive) as bundle:
        entries, seen, spellings = [], set(), {}
        windows = 0
        for item in bundle.infolist():
            raw = item.orig_filename
            windows += "\\" in raw
            name = raw.replace("\\", "/")
            directory = name.endswith("/")
            name = relative_name(name.removesuffix("/"))
            kind = stat.S_IFMT(item.external_attr >> 16)
            if kind not in (0, stat.S_IFDIR if directory else stat.S_IFREG):
                raise ValueError("Unexpected ZIP member type")
            parts = name.split("/")
            for i, part in enumerate(parts, 1):
                prefix = "/".join(parts[:i])
                if (part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                        or any(ord(c) < 32 or c in '<>"|?*' for c in part)
                        or spellings.setdefault(prefix.casefold(), prefix) != prefix):
                    raise ValueError(f"Unsafe Windows name: {name}")
            if name in seen or (not directory and Path(name).suffix not in SUFFIXES):
                raise ValueError(f"Duplicate or unexpected file: {name}")
            seen.add(name)
            if not directory:
                entries.append((name, item))
        if bundle.testzip() is not None:
            raise ValueError("Bad ZIP CRC")
        dest.mkdir()
        for name, item in entries:
            path = dest / name
            if path.resolve() != path.absolute() or not path.resolve().is_relative_to(dest.resolve()):
                raise ValueError("Redirected ZIP member")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(bundle.read(item))
    return windows


def check_splits(rows, old):
    for split in ("train", "val"):
        if {k for k, v in rows.items() if v["split"] == split} != {
            k for k, v in old.items() if v["split"] == split
        }:
            raise ValueError(f"Changed archived {split} IDs")


def check_full(root, reference):
    manifest, gt = root / "manifest.csv", root / "ground_truth.jsonl"
    audit = read_object(root / "export_audit.json")
    _require(audit, dataset="full", status="frozen", split_counts=COUNTS,
             manifest_sha256=sha(manifest), ground_truth_sha256=sha(gt))
    _require(reference, manifest_sha256=sha(manifest), ground_truth_sha256=sha(gt), split_counts=COUNTS)
    report = validate_dataset(root, pilot=False, manifest_path=manifest, ground_truth_path=gt)
    if not report.accepted or report.issues or report.image_counts != COUNTS:
        raise ValueError(report.to_dict())
    rows = evaluate.read_manifest(manifest)
    check_splits(rows, evaluate.read_manifest(DECISION.parent / "manifest.csv"))
    for split in COUNTS:
        _, paths, truth, hashes = check_inputs(root, manifest, gt, split, {"is_mock": False})
        if split == "val":
            _require(read_object(DECISION), images_sha256=hashes["images_sha256"])
        for image in paths.values():
            decode(image.read_bytes())
        with TemporaryDirectory() as tmp:
            _stage(root, Path(tmp), paths, truth, split)
    return report.to_dict()


def check_conditions(root, manifest, reference):
    cfg = load_config()
    protocol = read_object(rob.PROTOCOL)
    _require(protocol, seed=42, roi=[8, 8, 632, 632], sample_limit=50)
    conditions, records = {}, {}
    for ref in reference["conditions"]:
        name = ref["condition"]
        spec = dict(experiment("yolo_preflight", "test", False, cfg), condition=name)
        rows, paths, details = rob._condition(root / name, root, protocol, spec)
        if len(rows) != 50 or set(rows) != set(reference["selected_ids"]):
            raise ValueError("Wrong robustness selection")
        for row in rows.values():
            for key in ("test_path", "reference_path", "annotation_path"):
                if not (root / relative_name(row[key])).is_file():
                    raise FileNotFoundError(row[key])
        for path in paths.values():
            decode(path.read_bytes())
        truth = evaluate.read_jsonl(root / name / "ground_truth.jsonl")
        count = sum(len(row["boxes"]) for row in truth.values())
        if count != 300:
            raise ValueError("Wrong GT count")
        records[name] = dict(n_images=len(rows), n_gt=count,
                             **{k: v for k, v in details.items() if k.endswith("_sha256")})
        _require(ref, **records[name])
        conditions[name] = rows
    if set(conditions) != set(rob.CONDITIONS):
        raise ValueError("Missing condition")
    settings, _, _, _ = rob._locked(
        cfg, DEFAULT_CONFIG_PATH, sha(DEFAULT_CONFIG_PATH),
        BASE / "training" / TRAIN / "weights/best.pt", BASE / "imported" / TRAIN / "model_meta.json",
        DECISION, MODEL, METHOD, conditions, manifest, reference["hashes"]["manifest_sha256"],
    )
    _require(settings["inference"], confidence=0.5, iou=0.5, max_det=300, device="cpu")
    _require(settings["training"], imgsz=640)
    _require(settings["model"], name="yolo11n")
    return records


def prepare(documents, dest):
    release = read_object(REPORTS / "test_delivery_2026-12-18.json")
    ref = read_object(REPORTS / "robustness_inputs_2026-12-18.json")
    benchmark = read_object(REPORTS / "benchmark_test_ids.json")
    packages = {"full": "DefectVision_YOLO_full_frozen.zip", "metadata": "DefectVision_frozen_metadata.zip",
                "robustness": "DefectVision_robustness_test_2c9c2feb.zip"}
    expected = {packages[k]: release["packages"][packages[k]]["sha256"] for k in ("full", "metadata")}
    expected.update({IDS: benchmark["ids_sha256"], packages["robustness"]: ref["hashes"]["archive_sha256"]})
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if dest.resolve() != dest.absolute():
        raise ValueError("Redirected root")
    for name, digest in expected.items():
        if sha(documents / name) != digest:
            raise ValueError(f"SHA256 mismatch: {name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp).resolve() / "inputs"
        stage.mkdir()
        windows = {key: extract(documents / name, stage / key) for key, name in packages.items()}
        full = stage / "full"
        for path in (stage / "metadata").rglob("*"):
            if path.is_file() and sha(path) != sha(full / path.relative_to(stage / "metadata")):
                raise ValueError(f"Metadata differs: {path.name}")
        report = check_full(full, release["full_data"])
        report["root"] = (dest / "full").as_posix()
        ids = (documents / IDS).read_text(encoding="utf-8").splitlines()
        rows = evaluate.read_manifest(full / "manifest.csv")
        if (ids != benchmark["ids"] or len(set(ids)) != 30 or len(ids) != 30
                or sha(full / IDS) != expected[IDS] or any(rows[i]["split"] != "test" for i in ids)):
            raise ValueError("Benchmark IDs differ")
        (stage / "benchmark").mkdir()
        (stage / "benchmark" / IDS).write_bytes((documents / IDS).read_bytes())
        conditions = check_conditions(stage / "robustness", full / "manifest.csv", ref)
        summary = dict(files_sha256=expected, zip_crc="passed", windows_member_counts=windows,
                       dataset=report, manifest_sha256=sha(full / "manifest.csv"),
                       ground_truth_sha256=sha(full / "ground_truth.jsonl"), benchmark_ids_ordered=len(ids),
                       conditions=conditions, seed=42, roi=[8, 8, 632, 632], model_sha256=MODEL,
                       method_config_sha256=METHOD, decision_sha256=sha(DECISION),
                       archived_train_val_ids_match=True, model_loaded=False, scoring=False)
        (stage / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        stage.rename(dest)
    return dest / "verification.json"


def package(run, destination):
    """Validate the three complete real runs before publishing any bytes."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    summary = read_object(ROOT / "verification.json")
    files = {}
    for name in rob.CONDITIONS:
        folder = run / name
        source = ROOT / "robustness" / name
        spec = read_object(folder / "experiment.json")
        meta = read_object(folder / "run_meta.json")
        hashes = summary["conditions"][name]
        _require(spec, condition=name, experiment_id=f"{run.name}-{name}", split="test",
                 method="yolo", is_mock=False, model_sha256=MODEL, method_config_sha256=METHOD,
                 decision_sha256=sha(DECISION), official_manifest_sha256=summary["manifest_sha256"],
                 manifest_sha256=hashes["manifest_sha256"], confidence=0.5,
                 expected_ground_truth_sha256=hashes["ground_truth_sha256"])
        _require(meta, **spec)
        _require(meta, complete=True, n_expected=50, n_processed=50, n_errors=0,
                 condition_sha256=hashes["condition_sha256"], ground_truth_sha256=hashes["ground_truth_sha256"])
        if (sha(folder / "method_config.json") != METHOD or (folder / "errors.jsonl").stat().st_size
                or sha(source / "manifest.csv") != hashes["manifest_sha256"]):
            raise ValueError(f"Inconsistent delivery: {name}")
        rows = evaluate.read_manifest(source / "manifest.csv")
        predictions = evaluate.read_jsonl(folder / "predictions.jsonl")
        evaluate.require_valid_rows(predictions, rows, spec, prediction=True)
        if len(rows) != 50 or predictions.keys() != rows.keys() or any(
            row["status"] != "ok" for row in predictions.values()
        ):
            raise ValueError("Incomplete predictions")
        for file in ("predictions.jsonl", "errors.jsonl", "run_meta.json", "experiment.json", "method_config.json"):
            files[f"{name}/{file}"] = (folder / file).read_bytes()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "delivery.zip"
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        with ZipFile(path) as archive:
            if len(archive.namelist()) != 15 or any(archive.read(k) != v for k, v in files.items()):
                raise ValueError("Invalid ZIP")
        with destination.open("xb") as stream:
            stream.write(path.read_bytes())
    return sha(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    pack = commands.add_parser("package")
    pack.add_argument("run", type=Path)
    pack.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(Path.home() / "Documents", ROOT))
    else:
        print(package(args.run, args.destination))


if __name__ == "__main__":
    main()
