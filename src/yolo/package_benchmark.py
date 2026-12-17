from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from importlib.metadata import version
from pathlib import Path

from .config import load_config
from .evaluation import validate_decision
from .metadata import write_model_meta
from .thresholds import check_checkpoint, effective_config, read_object
from .validate_dataset import valid_sha256
from .weights import calculate_sha256

PROJECT = Path(__file__).resolve().parents[2]
SOURCES = {
    "yolo": ("__init__", "benchmark", "package_benchmark", "config", "inference", "run",
             "evaluation", "thresholds", "environment", "metadata", "weights", "validate_dataset", "smoke"),
    "data": ("audit", "audit_duplicates", "audit_final", "export_yolo"),
    "evaluation": ("evaluate", "matching"),
}
STATIC = [
    *(f"src/{area}/{module}.py" for area, modules in SOURCES.items() for module in modules),
    "requirements/core.txt", "requirements/yolo.txt", "docs/yolo/benchmark.md",
]
ARCHIVE = ("threshold_decision.json", "threshold_candidates.csv", "config.json",
           "manifest.csv", "ground_truth.jsonl", "id_map.csv")
CANDIDATE = ("predictions.jsonl", "errors.jsonl", "run_meta.json", "method_config.json")


def _validate(config, training_meta, model_path, decision, expected_sha256):
    if not valid_sha256(expected_sha256):
        raise ValueError("A valid expected checkpoint SHA256 is required")
    cfg = load_config(config)
    digest = calculate_sha256(config)
    info, model_hash = check_checkpoint(model_path, training_meta, digest, expected_sha256, config=cfg)
    if info.get("checkpoints_verified") is not True:
        raise ValueError("Training checkpoints are not verified")
    if info.get("ultralytics_version") != version("ultralytics") or version("ultralytics") != "8.3.202":
        raise ValueError("Incompatible Ultralytics version")
    locked = validate_decision(decision, cfg, info, model_hash, digest, config_path=config)
    settings = effective_config(cfg, locked["selected_confidence"])
    if (settings["benchmark"] != dict(batch=1, warmup=5, repeats=3, sample_count=30)
            or locked.get("seed") != 42 or cfg["training"]["seed"] != locked["seed"]):
        raise ValueError("Unexpected CPU benchmark protocol")
    return settings, locked


def _validation_files(locked):
    yield from ARCHIVE
    for row in locked["candidates"]:
        for name in CANDIDATE:
            yield f"real/{row['experiment_id']}/{name}"


def verify_package(root):
    root = Path(root).resolve()
    index = read_object(root / "package.json")
    files = index.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing package file inventory")
    for name, digest in files.items():
        path = root / name
        if (not path.is_relative_to(root) or path.resolve() != path or not path.is_file()
                or not valid_sha256(digest) or calculate_sha256(path) != digest):
            raise ValueError(f"Missing or altered package file: {name}")
    base = root / "model"
    cfg, locked = _validate(
        base / "config.json", base / "model_meta.json", base / "best.pt",
        root / "validation/threshold_decision.json", index.get("model_sha256"),
    )
    required = {*STATIC, "model/best.pt", "model/config.json", "model/model_meta.json",
                "requirements/torch.txt", *(f"validation/{p}" for p in _validation_files(locked))}
    if set(files) != required:
        raise ValueError("Package inventory differs from required files")
    return cfg, locked


def build_package(*, config, training_meta, model_path, decision, expected_sha256, output):
    output = Path(output)
    if output.suffix.lower() != ".zip" or output.exists():
        raise ValueError("Specify a new .zip output path")
    _, locked = _validate(config, training_meta, model_path, decision, expected_sha256)
    sources = {name: PROJECT / name for name in STATIC}
    sources.update({"model/config.json": Path(config), "model/model_meta.json": Path(training_meta),
                    "model/best.pt": Path(model_path)})
    for name in _validation_files(locked):
        source = Path(decision) if name == "threshold_decision.json" else Path(decision).parent / name
        sources["validation/" + name] = source
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        for name, source in sources.items():
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        torch_file = root / "requirements/torch.txt"
        torch_file.write_text("".join(f"{key}=={version(key)}\n" for key in ("torch", "torchvision")),
                              encoding="utf-8")
        files = {p.relative_to(root).as_posix(): calculate_sha256(p) for p in root.rglob("*") if p.is_file()}
        write_model_meta(root / "package.json", {"model_sha256": locked["model_sha256"], "files": files})
        verify_package(root)
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in sorted([*files, "package.json"]):
                archive.write(root / name, name)
    return output


def main():
    parser = argparse.ArgumentParser(description="Build or verify a portable CPU benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Validate and archive local artifacts without loading weights")
    for key in ("config", "training-meta", "model-path", "decision", "output"):
        build.add_argument("--" + key, required=True, type=Path)
    build.add_argument("--expected-sha256", required=True)
    verify = commands.add_parser("verify", help="Verify the extracted files and replay validation records")
    verify.add_argument("--root", default=".", type=Path)
    args = vars(parser.parse_args())
    try:
        if args.pop("command") == "build":
            output = build_package(**args)
            result = dict(path=str(output.resolve()), bytes=output.stat().st_size, sha256=calculate_sha256(output))
        else:
            _, decision = verify_package(**args)
            result = dict(verified=True, model_sha256=decision["model_sha256"],
                          confidence=decision["selected_confidence"])
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
