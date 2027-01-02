"""Preflight and evaluate classical pilot and YOLO validation deliveries."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .evaluate import evaluate, validate_config
from .preflight import issue, preflight

METHODS = {"K1", "K2", "K3"}


def task_path(base, data, key):
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Task list requires a path for {key}")
    return (base / value).resolve()


def read_tasks(path):
    content = path.read_bytes()
    job_list = json.loads(content.decode("utf-8-sig"))
    if not isinstance(job_list, dict):
        raise ValueError("Task list must be a JSON object")
    base = path.resolve().parent
    shared = {key: task_path(base, job_list, key) for key in ("manifest", "ground_truth")}
    tasks = job_list.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Task list requires a nonempty tasks array")
    jobs, seen = [], set()
    for index, task in enumerate(tasks, 1):
        if not isinstance(task, dict):
            raise ValueError(f"Task {index} must be an object")
        config = {key: task.get(key) for key in ("experiment_id", "method", "condition", "split", "is_mock")}
        kind = "yolo" if config["method"] == "yolo" else "classical"
        config = validate_config(dict(config, prediction_kind=kind, seed=job_list.get("seed")))
        if ((kind == "classical" and (config["method"] not in METHODS
                                     or config["split"] not in {"train", "val"}))
                or (kind == "yolo" and (config["split"] != "val" or config["condition"] != "clean"))):
            raise ValueError(f"Task {index}: expected K1/K2/K3 train/val or clean YOLO val")
        for key in ("expected_manifest_sha256", "expected_ground_truth_sha256", "expected_images",
                    "expected_model_sha256"):
            if key in job_list:
                config[key] = job_list[key]
        for key in ("expected_model_sha256", "confidence"):
            if key in task:
                config[key] = task[key]
        name = config["experiment_id"].casefold()
        if name in seen:
            raise ValueError(f"Duplicate experiment_id: {config['experiment_id']}")
        seen.add(name)
        batch = task_path(base, task, "batch_dir")
        files = dict(shared, predictions=batch / "predictions.jsonl", errors=batch / "errors.jsonl",
                     run_meta=batch / "run_meta.json")
        config_name = "method_config.json" if kind == "yolo" else "config.json"
        files["method_config"] = (
            task_path(base, task, "method_config") if "method_config" in task else batch / config_name)
        jobs.append((config, files))
    return jobs, hashlib.sha256(content).hexdigest()


def run_task(config, files, output_root, *, check_only=False):
    with TemporaryDirectory(prefix="defectvision-pilot-") as temporary:
        scratch = Path(temporary)
        report, snapshots, batch = preflight(files, config, scratch)
        report.update({key: config[key] for key in ("experiment_id", "method", "split", "condition", "is_mock")})
        report["output"] = None
        report["timing_scope"] = batch.get("timing_scope") if batch is not None else None
        if config["prediction_kind"] == "yolo":
            report.update(confidence=config.get("confidence"),
                          reported_model_sha256=batch.get("model_sha256") if batch else None,
                          model_verification="batch_metadata_only")
        destination = output_root / config["experiment_id"]
        if destination.exists():
            report["issues"].append(issue("output_exists", f"Evaluation already exists: {destination}"))
            report["status"] = "blocked"
        if report["status"] == "blocked" or check_only:
            return report

        run_config = dict(config, manifest_sha256=report["files"]["manifest"]["sha256"],
                          method_config_sha256=report["files"]["method_config"]["sha256"],
                          timing_scope=report["timing_scope"], prediction_code_sha=batch.get("commit_sha"))
        if config["prediction_kind"] == "yolo":
            run_config.update(reported_model_sha256=batch.get("model_sha256"),
                              model_verification="batch_metadata_only")
        config_path = scratch / "evaluation_config.json"
        config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
        try:
            output, metadata = evaluate(
                snapshots["manifest"], snapshots["ground_truth"], snapshots["predictions"], config_path,
                output_root, prediction_errors=snapshots["errors"], method_config=snapshots["method_config"],
            )
        except (OSError, ValueError) as error:
            report["issues"].append(issue("evaluation_rejected", str(error)))
            report["status"] = "blocked"
        else:
            report.update(output=str(output), status=metadata["status"])
        return report


def run_tasks(tasks_path, output_root, *, check_only=False):
    tasks, task_list_sha256 = read_tasks(tasks_path)
    reports = [run_task(config, files, output_root, check_only=check_only) for config, files in tasks]
    wanted = "ready" if check_only else "complete"
    return {
        "status": wanted if all(report["status"] == wanted for report in reports) else "incomplete",
        "task_list": str(tasks_path.resolve()), "task_list_sha256": task_list_sha256,
        "check_only": check_only, "tasks": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True, help="JSON task list")
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--check-only", action="store_true", help="Validate deliveries without evaluating")
    parser.add_argument("--report", type=Path, help="Write a new JSON report in addition to stdout")
    args = parser.parse_args()
    try:
        if args.report is not None and args.report.exists():
            raise FileExistsError(f"Report already exists: {args.report}")
        result = run_tasks(args.tasks, args.output_root, check_only=args.check_only)
        encoded = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(encoded)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Batch evaluation rejected: {error}\n")
    print(encoded, end="")
    return 1 if result["status"] == "incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
