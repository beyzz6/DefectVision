from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _thread_state():
    import cv2
    import torch

    return {
        "torch": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(),
        "opencv": cv2.getNumThreads(), "environment": {k: os.environ.get(k) for k in THREAD_ENV},
    }


def _check_threads():
    state = _thread_state()
    if (any(state[k] != 1 for k in ("torch", "torch_interop", "opencv"))
            or any(v != "1" for v in state["environment"].values())):
        raise RuntimeError(f"Single-thread settings not confirmed: {state}")
    return state


def _configure_worker():
    import torch

    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    import cv2
    import torchvision
    from ultralytics.utils import torch_utils

    torch_utils.NUM_THREADS = 1
    torch_utils.select_device("cpu", verbose=False)
    cv2.setNumThreads(1)
    if not callable(torchvision.ops.nms):
        raise RuntimeError("Missing torchvision NMS")
    return _check_threads()


def _hardware():
    import cv2

    cpu, ram = platform.processor() or platform.machine(), None
    if os.name == "nt":
        import ctypes
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        kb = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)):
            ram = kb.value * 1024
    elif sys.platform == "linux":
        try:
            ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        except (OSError, ValueError):
            pass
    return {"cpu": cpu, "ram_bytes": ram, "logical_cpus": os.cpu_count(), "opencv_threads": cv2.getNumThreads()}


def read_ids(path, expected_sha256, count):
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if not isinstance(expected_sha256, str) or digest != expected_sha256.lower():
        raise ValueError("Sample ID list SHA256 mismatch")
    ids = data.decode("utf-8-sig").splitlines()
    if len(ids) != count or len(set(ids)) != count or any(not s or s != s.strip() for s in ids):
        raise ValueError(f"Expected {count} unique nonempty sample IDs, one per line")
    return ids, digest


def _images(root, manifest, ids, is_mock):
    from .run import read_image, resolve_samples
    from .thresholds import read_object
    from .weights import calculate_sha256

    root = Path(root).resolve()
    audit = read_object(root / "export_audit.json")
    if (audit.get("dataset") != "full" or audit.get("status") != "frozen"
            or audit.get("is_mock", False) is not is_mock):
        raise ValueError("Expected a frozen full export matching the run mode")
    hashes = {"manifest_sha256": calculate_sha256(manifest), "id_map_sha256": calculate_sha256(root / "id_map.csv")}
    if any(audit.get(k) != v for k, v in hashes.items()):
        raise ValueError("Manifest or id_map differs from export audit")
    scope, paths = resolve_samples(manifest, root, "test")
    if audit.get("split_counts", {}).get("test") != len(scope):
        raise ValueError("Test count differs from export audit")
    if not set(ids).issubset(scope):
        raise ValueError("All sample IDs must belong to the test split")
    images = []
    image_hashes = {}
    for sid in ids:
        try:
            image_hashes[sid] = calculate_sha256(paths[sid])
            images.append((sid, read_image(paths[sid], scope[sid])))
        except (ValueError, OSError) as exc:
            raise ValueError(f"{sid}: {exc}") from exc
    return images, dict(hashes, image_sha256=image_hashes)


def _statistics(times):
    average = statistics.mean(times)
    return {
        "mean_ms": average, "median_ms": statistics.median(times),
        "min_ms": min(times), "max_ms": max(times), "std_ms": statistics.pstdev(times),
        "p95_ms": statistics.quantiles(times, n=100, method="inclusive")[94],
        "fps": 1000 / average,
    }


def _measure(images, predict, protocol, meta, model=None):
    for i in range(protocol["warmup"]):
        predict(images[i % len(images)][1])
        meta["warmup_completed"] += 1
    meta["threads_after_warmup"] = _check_threads()
    if model is not None:
        predictor = model.predictor
        if predictor.device.type != "cpu" or predictor.args.batch != 1:
            raise RuntimeError("Expected CPU predictor with batch size 1")
        meta["predictor_device"] = str(predictor.device)
        meta["predictor_batch"] = predictor.args.batch
    rows, errors = [], []
    for repeat in range(1, protocol["repeats"] + 1):
        for sid, image in images:
            try:
                start = time.perf_counter_ns()
                result = predict(image)
                elapsed = (time.perf_counter_ns() - start) / 1_000_000
                del result
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError("Invalid duration")
            except Exception as exc:
                errors.append(dict(sample_id=sid, repeat=repeat, error=f"{type(exc).__name__}: {exc}"))
            else:
                rows.append((sid, repeat, elapsed))
    return rows, errors


def _predictor(package, cfg, locked):
    from .inference import detect, load_model

    model, _ = load_model(package / "model/best.pt", locked["model_sha256"])
    architecture = model.model.yaml
    if (model.task != "detect" or not isinstance(architecture, dict) or architecture.get("scale") != "n"
            or Path(architecture.get("yaml_file", "")).stem not in ("yolo11", "yolo11n")):
        raise ValueError("Expected YOLO11n detection architecture")
    _check_threads()

    def predict(image):
        return detect(image, model, cfg)

    return predict, model


def _execute(*, package, manifest, data_root, sample_ids, ids_sha256, experiment_id, output_dir, is_mock):
    import cv2
    import numpy as np

    from .config import load_config
    from .metadata import utc_now, write_model_meta
    from .package_benchmark import verify_package
    from .smoke import mock_predict
    from .thresholds import experiment
    from .weights import calculate_sha256

    if type(is_mock) is not bool:
        raise ValueError("Explicit run mode required")
    package = Path(package).resolve()
    if is_mock:
        config = package / "configs/yolo.json"
        if not config.is_file():
            config = package / "model/config.json"
        cfg, locked = load_config(config), {}
    else:
        config = package / "model/config.json"
        cfg, locked = verify_package(package)
    spec = experiment(experiment_id, "test", is_mock, cfg)
    out = Path(output_dir).resolve() / ("mock" if is_mock else "real") / experiment_id
    if out.resolve() != out or out.exists():
        raise FileExistsError(f"Unsafe or existing experiment: {out}")
    protocol = cfg["benchmark"]
    ids, digest = read_ids(sample_ids, ids_sha256, protocol["sample_count"])
    images, hashes = _images(data_root, manifest, ids, is_mock)
    meta = {
        **spec, **hashes, "config": cfg, "sample_ids": ids, "sample_ids_sha256": digest,
        "sample_ids_seed": spec["seed"], "sample_ids_source": "external",
        "config_sha256": locked.get("method_config_sha256", calculate_sha256(config)),
        "source_config_sha256": calculate_sha256(config), "model_sha256": locked.get("model_sha256"),
        "package_index_sha256": calculate_sha256(package / "package.json") if not is_mock else None,
        "decision_sha256": calculate_sha256(package / "validation/threshold_decision.json") if not is_mock else None,
        "model_name": cfg["model"]["name"], "device": "cpu", "hardware": _hardware(),
        "python": platform.python_version(), "os": platform.platform(), "opencv": cv2.__version__,
        "numpy": np.__version__, **{k: version(k) for k in ("torch", "torchvision", "ultralytics")},
        "threads_requested": 1, "threads_initial": _check_threads(),
        "batch_size": protocol["batch"], "warmup": protocol["warmup"], "warmup_completed": 0,
        "repeats": protocol["repeats"], "n_images": len(ids), "n_expected": len(ids) * protocol["repeats"],
        "timing_scope": "mock only" if is_mock else "CPU detect only, single in-memory BGR image, no I/O",
        "statistics_scope": "all measured calls; population std, linear p95, fps=1000/mean_ms",
        "started_at": utc_now(), "complete": False, "n_measurements": 0, "n_failed": 0,
    }
    out.mkdir(parents=True, exist_ok=False)
    report = out / "run_meta.json"
    write_model_meta(report, meta)
    try:
        predict, model = (mock_predict, None) if is_mock else _predictor(package, cfg, locked)
        rows, errors = _measure(images, predict, protocol, meta, model)
        meta.update(n_measurements=len(rows), n_failed=len(errors), errors=errors)
        with (out / "measurements.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "repeat", "elapsed_ms"])
            writer.writerows(rows)
        meta["threads_final"] = _check_threads()
        if not errors and len(rows) == meta["n_expected"]:
            meta.update(_statistics([r[2] for r in rows]), complete=True)
    except Exception as exc:
        meta.update(complete=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        meta["finished_at"] = utc_now()
        write_model_meta(report, meta)
    return out


def _worker():
    params = json.loads(sys.stdin.buffer.read())
    state = _configure_worker()
    if params is None:
        print(json.dumps(state))
    else:
        out = _execute(**params)
        print(out)
        if not json.loads((out / "run_meta.json").read_text(encoding="utf-8"))["complete"]:
            raise SystemExit("Incomplete measurements")


def _launch(params):
    env = dict(os.environ, **dict.fromkeys(THREAD_ENV, "1"), CUDA_VISIBLE_DEVICES="-1",
               YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory() as settings:
        env["YOLO_CONFIG_DIR"] = settings
        subprocess.run(
            [sys.executable, "-B", "-c", "from src.yolo.benchmark import _worker; _worker()"],
            cwd=ROOT, env=env, input=json.dumps(params, default=str).encode("utf-8"), check=True,
        )


def run_benchmark(*, real, manifest, data_root, sample_ids, ids_sha256, experiment_id,
                  package=ROOT, output_dir="artifacts/yolo/benchmark"):
    if type(real) is not bool:
        raise ValueError("Explicit real or mock mode required")
    params = dict(package=Path(package).absolute(), manifest=Path(manifest).absolute(),
                  data_root=Path(data_root).absolute(), sample_ids=Path(sample_ids).absolute(),
                  ids_sha256=ids_sha256, experiment_id=experiment_id,
                  output_dir=Path(output_dir).absolute(), is_mock=not real)
    _launch(params)
    return params["output_dir"] / ("real" if real else "mock") / experiment_id


def main():
    parser = argparse.ArgumentParser(description="Isolated CPU timing for a frozen YOLO export")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--real", action="store_true")
    mode.add_argument("--mock", action="store_true", help="Synthetic export only")
    mode.add_argument("--check-threads", action="store_true", help="Check CPU setup without loading weights")
    for key in ("manifest", "data-root", "sample-ids", "ids-sha256", "experiment-id"):
        parser.add_argument("--" + key)
    parser.add_argument("--package", type=Path, default=ROOT)
    parser.add_argument("--output-dir", default="artifacts/yolo/benchmark")
    args = vars(parser.parse_args())
    check = args.pop("check_threads")
    args.pop("mock")
    try:
        if check:
            _launch(None)
        elif None in args.values():
            parser.error("Provide --manifest --data-root --sample-ids --ids-sha256 --experiment-id")
        else:
            run_benchmark(**args)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc


if __name__ == "__main__":
    main()
