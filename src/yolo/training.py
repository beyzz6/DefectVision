from __future__ import annotations

import csv
import gc
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

from .checkpoints import (
    create_run_id,
    persist_checkpoint,
    sha256_file,
    validate_checkpoint,
)
from .config import load_config
from .metadata import create_model_meta, write_model_meta
from .preflight import run_preflight
from .weights import inspect_weight


def build_training_args(
    work_type: str,
    data_yaml: str | Path,
    *,
    device: str = "cpu",
    epochs: int | None = None,
    config_path: str | Path | None = None,
    project: str | Path | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    if work_type not in ("pilot", "full"):
        raise ValueError("work_type must be pilot or full")
    config = load_config(config_path) if config_path is not None else load_config()
    training = config["training"]
    augmentation = training["augmentation"]
    selected_epochs = epochs
    if selected_epochs is None:
        selected_epochs = (
            config["smoke"]["epochs"] if work_type == "pilot" else training["epochs"]
        )
    if type(selected_epochs) is not int or selected_epochs < 1:
        raise ValueError("Invalid epochs")
    if work_type == "pilot" and not 1 <= selected_epochs <= 2:
        raise ValueError("Pilot training is limited to 1 or 2 epochs")
    args = {
        "data": str(data_yaml),
        "imgsz": training["imgsz"],
        "batch": training["batch"],
        "epochs": selected_epochs,
        "seed": training["seed"],
        "device": device,
        "perspective": augmentation["perspective"],
        "scale": augmentation["scale"],
        "degrees": augmentation["rotation"],
        "mosaic": augmentation.get("mosaic", 1.0),
        "mixup": augmentation.get("mixup", 0.0),
        "copy_paste": augmentation.get("copy_paste", 0.0),
        "translate": augmentation.get("translate", 0.1),
        "amp": False,
        "val": True,
    }
    if project is not None:
        args["project"] = str(project)
    if name is not None:
        args["name"] = name
    return args


def is_cuda_oom(error: BaseException) -> bool:
    try:
        import torch

        if isinstance(error, getattr(torch.cuda, "OutOfMemoryError", ())):
            return True
    except (ImportError, AttributeError):
        pass
    message = str(error).lower()
    return "out of memory" in message and ("cuda" in message or "cublas" in message)


def select_best_validation_epoch(results_csv: str | Path) -> dict[str, Any]:
    path = Path(results_csv)
    if not path.is_file():
        return {"epoch": None, "map50_95": None}
    best_epoch = None
    best_metric = None
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)

        def normalized(name: str) -> str:
            return "".join(char.lower() for char in name if char not in "/_[]() ")

        reader.fieldnames = [f.strip() for f in reader.fieldnames or []]
        field = next(
            (
                name
                for name in (reader.fieldnames or [])
                if normalized(name) in ("metricsmap50-95b", "metricsmap50-95")
            ),
            None,
        )
        if field is None:
            return {"epoch": None, "map50_95": None}
        for row in reader:
            try:
                metric = float(row[field])
                epoch = int(row.get("epoch", 0))
            except (TypeError, ValueError):
                continue
            if epoch < 1 or not 0 <= metric <= 1:
                continue
            if best_metric is None or metric >= best_metric:
                best_metric = metric
                best_epoch = epoch
    return {"epoch": best_epoch, "map50_95": best_metric}


def stage_data(root: Path, local: Path, target: Path) -> Path:
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    base = root / data.get("path", ".")
    spec = {"path": str(target.resolve()), "names": data["names"]}
    for split in ("train", "val"):
        images = (base / data[split]).resolve()
        if images != (root / "images" / split).resolve():
            raise ValueError(f"Unexpected {split} path")
        for category in ("images", "labels"):
            src = root / category / split
            dest = local / category / split
            dest.mkdir(parents=True, exist_ok=True)
            for item in src.iterdir():
                if item.is_file() and item.suffix.lower() in (
                    (".txt",)
                    if category == "labels"
                    else (".jpg", ".jpeg", ".png", ".bmp")
                ):
                    shutil.copyfile(item, dest / item.name)
        spec[split] = f"images/{split}"
    path = local / "data.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return path


def copy_verified(src, dest):
    result = persist_checkpoint(src, dest)
    if result["status"] != "copied":
        raise OSError(result["error"])
    return result["sha256"]


def snapshot(save, folder, meta, final=False):
    slot = "final" if final else ("b" if meta.get("slot") == "a" else "a")
    target = folder / slot
    update = {"slot": slot}
    for name in ("last", "best"):
        dest = target / "weights" / f"{name}.pt"
        update[name + "_checkpoint_sha256"] = copy_verified(
            save / "weights" / dest.name, dest
        )
        update[name + "_checkpoint"] = dest.relative_to(folder).as_posix()
    for name in ("results.csv", "args.yaml"):
        update[name + "_sha256"] = copy_verified(save / name, target / name)
    meta.update(update)


def run_training(
    *,
    work_type,
    data_root,
    output_root,
    weight_path,
    config_path=None,
    manifest_path=None,
    ground_truth_path=None,
    model_loader=None,
    teacher_approved=False,
    pilot_approved=False,
    pilot_visual_review_passed=False,
    device="cpu",
    epochs=None,
    resume=False,
    resume_checkpoint=None,
    resume_metadata_path=None,
    expected_weight_sha256=None,
    run_id=None,
    source_commit=None,
    local_root=None,
):
    from .config import DEFAULT_CONFIG_PATH
    from .metadata import utc_now

    if work_type not in ("pilot", "full") or (resume and not run_id):
        raise ValueError("Specify pilot/full and an existing ID for resume")
    rid = run_id or create_run_id()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", rid):
        raise ValueError("Invalid run ID")
    root = Path(data_root).resolve()
    folder = Path(output_root).resolve() / work_type / rid
    record = folder / "model_meta.json"
    if folder.is_relative_to(root):
        raise ValueError("Output must be outside the data package")
    cfg = Path(config_path or DEFAULT_CONFIG_PATH).resolve()
    config = load_config(cfg)
    previous = {}
    if resume:
        if resume_metadata_path and Path(resume_metadata_path).resolve() != record:
            raise ValueError("Wrong resume metadata")
        previous = json.loads(record.read_text(encoding="utf-8"))
        if previous.get("slot") not in ("a", "b"):
            raise ValueError("No resumable checkpoint")
        weight = folder / previous["slot"] / "weights/last.pt"
        if resume_checkpoint and Path(resume_checkpoint).resolve() != weight:
            raise ValueError("Wrong resume checkpoint")
        if epochs is not None and epochs != previous["target_epochs"]:
            raise ValueError("Cannot change resume target")
        epochs = previous["target_epochs"]
    else:
        weight = Path(weight_path).resolve()
        if resume_checkpoint or resume_metadata_path:
            raise ValueError("Unexpected resume files")
    report = run_preflight(
        work_type,
        root,
        output_root,
        rid,
        config_path=cfg,
        weight_path=weight,
        manifest_path=manifest_path,
        ground_truth_path=ground_truth_path,
        teacher_approved=teacher_approved,
        pilot_approved=pilot_approved,
        pilot_visual_review_passed=pilot_visual_review_passed,
        device=device,
        resume=resume,
        expected_weight_sha256=expected_weight_sha256,
    )
    if not report.passed:
        return {"status": "failed", "run_id": rid, "preflight": report.to_dict()}
    audit = json.loads((root / "export_audit.json").read_text(encoding="utf-8"))
    csv_hash = audit["manifest_sha256"]
    gt_hash = audit["ground_truth_sha256"]
    cfg_hash = sha256_file(cfg)
    tr = config["training"]
    args = build_training_args(
        work_type, root / "data.yaml", device=device, epochs=epochs, config_path=cfg
    )
    if resume:
        check = validate_checkpoint(
            weight,
            work_type=work_type,
            manifest_hash=csv_hash,
            config_hash=cfg_hash,
            metadata_path=record,
            ground_truth_hash=gt_hash,
            run_id=rid,
            model_name=config["model"]["name"],
        )
        if not check["valid"]:
            raise ValueError(check["reason"])
        if not 0 < previous["completed_epochs"] < epochs:
            raise ValueError("No remaining resumable epochs")
        if previous["id_map_sha256"] != audit["id_map_sha256"]:
            raise ValueError("Dataset changed")
        meta = previous.copy()
        meta.update(
            resume=True,
            resume_commit=source_commit,
            resumed_at=utc_now(),
            error=None,
            completed_at=None,
        )
        args["batch"] = meta["actual_batch"]
    else:
        state = inspect_weight(weight, expected_weight_sha256)
        if state.status not in ("valid", "hash_computed_unverified"):
            raise ValueError("Invalid initial weights")
        meta = create_model_meta(
            run_id=rid,
            work_type=work_type,
            package_type=work_type,
            started_at=utc_now(),
            model_name=config["model"]["name"],
            starting_weight_path=weight.name,
            starting_weight_url=config["model"]["weights_url"],
            starting_weight_sha256=state.sha256,
            weight_sha256_status=state.status,
            manifest_sha256=csv_hash,
            ground_truth_sha256=gt_hash,
            config_sha256=cfg_hash,
            source_commit=source_commit,
            seed=args["seed"],
            image_size=args["imgsz"],
            requested_batch=args["batch"],
            actual_batch=args["batch"],
            target_epochs=args["epochs"],
            augmentation=tr["augmentation"],
            model_selection_metric="mAP50-95",
            completed_epochs=0,
        )
        meta.update(
            id_map_sha256=audit["id_map_sha256"],
            amp=False,
            epoch_times_seconds=[],
            attempt=0,
        )
        folder.mkdir(parents=True, exist_ok=False)
        copy_verified(cfg, folder / "config.json")
    meta.update(
        status="running", device=device, output_paths={"run": f"{work_type}/{rid}"}
    )
    write_model_meta(record, meta)
    start = time.perf_counter()
    prior_seconds = meta["training_duration_seconds"] or 0

    def log(status, **values):
        meta.update(
            values,
            status=status,
            training_duration_seconds=prior_seconds + time.perf_counter() - start,
        )
        if status != "running":
            meta["completed_at"] = utc_now()
        write_model_meta(record, meta)

    def attempt(work):
        if resume:
            saved = folder / previous["slot"]
            for name in (
                "results.csv",
                "args.yaml",
                "weights/last.pt",
                "weights/best.pt",
            ):
                key = (
                    Path(name).stem + "_checkpoint_sha256"
                    if name.endswith(".pt")
                    else name + "_sha256"
                )
                if copy_verified(saved / name, work / name) != previous[key]:
                    raise ValueError("Damaged resume snapshot")
        loader = model_loader
        if loader is None:
            from ultralytics import YOLO

            loader = YOLO
        model = loader(str(weight))
        if model_loader is None:
            ckpt = model.ckpt
            if resume:
                if (
                    ckpt.get("optimizer") is None
                    or ckpt.get("epoch", -1) + 1 != previous["completed_epochs"]
                ):
                    raise ValueError("Checkpoint cannot restore optimizer or epoch")
                opts = ckpt["train_args"]
                if (
                    Path(opts["data"]).resolve() != Path(args["data"])
                    or Path(opts["save_dir"]).resolve() != work
                ):
                    raise ValueError("Restore the original local workspace path")
            elif getattr(model, "task", None) != "detect" or len(model.names) != 80:
                raise ValueError("Expected COCO detection weights")
        clock = None

        def begin(trainer):
            nonlocal clock
            clock = time.perf_counter()

        def save(trainer):
            if clock is None:
                raise RuntimeError("Missing epoch start")
            elapsed = time.perf_counter() - clock
            epoch = trainer.epoch + 1
            if epoch != meta["completed_epochs"] + 1:
                raise ValueError("Inconsistent checkpoint epoch")
            metric = float(trainer.metrics["metrics/mAP50-95(B)"])
            if not 0 <= metric <= 1:
                raise ValueError("Invalid validation metric")
            snapshot(Path(trainer.save_dir), folder, meta)
            if trainer.fitness == trainer.best_fitness:
                meta.update(
                    best_validation_epoch=epoch, best_validation_map50_95=metric
                )
            times = meta["epoch_times_seconds"] + [elapsed]
            log(
                "running",
                completed_epochs=epoch,
                epoch_times_seconds=times,
                first_three_mean_seconds=sum(times[:3]) / 3
                if len(times) >= 3
                else None,
            )

        model.add_callback("on_train_epoch_start", begin)
        model.add_callback("on_model_save", save)
        model.train(
            **args,
            resume=resume,
            project=str(work.parent),
            name=work.name,
            exist_ok=True,
        )
        return Path(model.trainer.save_dir)

    try:
        if device.startswith("cuda"):
            import torch

            meta["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        local = (
            Path(local_root or Path(tempfile.gettempdir()) / "defectvision").resolve()
            / work_type
            / rid
        )
        if local.is_relative_to(root) or local.is_relative_to(folder):
            raise ValueError("Use a separate local training directory")
        if resume and str(local) != meta["local_workspace"]:
            raise ValueError("Resume requires the original local workspace path")
        meta["local_workspace"] = str(local)
        data = local / "dataset"
        local.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=local) as tmp:
            staged = Path(tmp) / "dataset"
            stage_data(root, staged, data)
            if data.exists():
                if not resume or not (data / ".defectvision").is_file():
                    raise FileExistsError(data)
                data.rename(Path(tmp) / "old")
            (staged / ".defectvision").touch()
            staged.rename(data)
        args["data"] = str(data / "data.yaml")
        while True:
            work = local / f"train{meta['attempt']}"
            try:
                actual = attempt(work)
                break
            except Exception as exc:
                if not is_cuda_oom(exc):
                    raise
                meta["oom"] = True
                fallback = tr["fallback_batch"]
                if resume or meta["attempt"] or fallback >= args["batch"]:
                    raise
                write_model_meta(
                    folder / "failed_attempt.json",
                    dict(meta, status="failed", error=str(exc)),
                )
                args["batch"] = fallback
                log(
                    "running",
                    slot=None,
                    last_checkpoint=None,
                    best_checkpoint=None,
                    last_checkpoint_sha256=None,
                    best_checkpoint_sha256=None,
                    attempt=1,
                    actual_batch=fallback,
                    oom_fallback=True,
                    completed_epochs=0,
                    epoch_times_seconds=[],
                    first_three_mean_seconds=None,
                    best_validation_epoch=None,
                    best_validation_map50_95=None,
                )
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        best = select_best_validation_epoch(actual / "results.csv")
        if (
            not meta["completed_epochs"]
            or meta["best_validation_epoch"] is None
            or best["epoch"] is None
        ):
            raise ValueError("Incomplete training outputs")
        if not math.isclose(
            best["map50_95"],
            meta["best_validation_map50_95"],
            rel_tol=1e-4,
            abs_tol=1e-7,
        ):
            raise ValueError("Validation metric mismatch")
        snapshot(actual, folder, meta, final=True)
        log("completed")
    except KeyboardInterrupt:
        log("interrupted")
        raise
    except Exception as exc:
        log("failed", error=str(exc))
        raise
    return {"status": "completed", "run_id": rid, "metadata": str(record)}


def select_action(pilot, full, resume):
    if (
        any(type(flag) is not bool for flag in (pilot, full, resume))
        or sum((pilot, full, resume)) > 1
    ):
        raise ValueError("Select at most one action")
    return "pilot" if pilot else "full" if full else "resume" if resume else "idle"
