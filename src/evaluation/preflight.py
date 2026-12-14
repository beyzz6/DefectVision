"""Validate an archived batch delivery before it is eligible for scoring."""

import csv
import json
import shutil

from .evaluate import (
    digest, evaluation_errors, read_jsonl, read_manifest, validate_prediction_error, validate_record,
)


def read_object(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def issue(code, message, **details):
    return {"code": code, "message": message, **details}


def load_delivery(files, scratch, issues):
    readers = {
        "manifest": read_manifest, "ground_truth": read_jsonl, "predictions": read_jsonl,
        "errors": read_jsonl, "run_meta": read_object, "method_config": read_object,
    }
    snapshots, documents, inputs = {}, {}, {}
    for name, source in files.items():
        entry = inputs[name] = {"path": str(source)}
        copy = scratch / f"{name}{source.suffix}"
        try:
            shutil.copyfile(source, copy)
            entry["sha256"] = digest(copy)
            snapshots[name] = copy
            documents[name] = readers[name](copy)
        except FileNotFoundError as error:
            issues.append(issue("missing_file", str(error), file=name, path=str(source)))
        except (OSError, ValueError, csv.Error) as error:
            issues.append(issue("invalid_file", str(error), file=name, path=str(source)))
    return snapshots, documents, inputs


def check_records(records, scope, config, issues, *, prediction):
    kind = "prediction" if prediction else "ground_truth"
    for sample_id, record in records.items():
        try:
            validate_record(record, scope, config, prediction=prediction)
        except (ValueError, OverflowError) as error:
            issues.append(issue("invalid_record", str(error), source=kind, sample_id=sample_id))


def check_batch_meta(batch, method_config, inputs, config, counts, issues):
    for field in ("method", "condition", "split", "is_mock"):
        expected, actual = config[field], batch.get(field)
        if type(actual) is not type(expected) or actual != expected:
            issues.append(issue("metadata_mismatch", f"Batch {field} differs from the task",
                                field=field, expected=expected, actual=actual))
    if not isinstance(batch.get("experiment_id"), str) or not batch["experiment_id"].strip():
        issues.append(issue("invalid_metadata", "Batch experiment_id is missing or empty"))

    for field, role in (("manifest_sha256", "manifest"), ("config_sha256", "method_config")):
        actual = inputs[role].get("sha256")
        if actual is not None and batch.get(field) != actual:
            issues.append(issue("hash_mismatch", f"Batch {field} differs from the supplied file",
                                file=role, path=inputs[role]["path"], expected=batch.get(field), actual=actual))

    if method_config is not None:
        if method_config.get("variant") != config["method"]:
            issues.append(issue("config_mismatch", "Method config variant differs from the task",
                                expected=config["method"], actual=method_config.get("variant")))
        if "config" in batch and json.dumps(batch["config"], sort_keys=True) != json.dumps(
                method_config, sort_keys=True):
            issues.append(issue("config_mismatch", "Embedded batch config differs from the supplied config"))

    for field, expected in counts.items():
        actual = batch.get(field)
        expected_type = bool if field == "complete" else int
        if (type(actual) is not expected_type or (expected_type is int and actual < 0)
                or (expected is not None and actual != expected)):
            issues.append(issue("metadata_mismatch", f"Batch {field} does not match the delivery",
                                field=field, expected=expected, actual=actual))
    if batch.get("complete") is False:
        issues.append(issue("batch_incomplete", "Batch run_meta.json reports complete=false"))


def preflight(files, config, scratch):
    issues = []
    snapshots, docs, inputs = load_delivery(files, scratch, issues)
    manifest, gt = docs.get("manifest"), docs.get("ground_truth")
    predictions, errors = docs.get("predictions"), docs.get("errors")
    batch = docs.get("run_meta")
    scope = None
    reported = {}
    n_successful = n_failed = complete = None
    if manifest is not None:
        scope = {sample_id: row for sample_id, row in manifest.items() if row["split"] == config["split"]}
        if not scope:
            issues.append(issue("empty_split", f"No manifest IDs in split {config['split']}"))
        if gt is not None:
            check_records(gt, manifest, config, issues, prediction=False)
        if predictions is not None:
            check_records(predictions, scope, config, issues, prediction=True)
            n_successful = sum(row.get("status", "ok") == "ok"
                               for sample_id, row in predictions.items() if sample_id in scope)

        if errors is not None:
            for sample_id, row in errors.items():
                try:
                    reported[sample_id] = validate_prediction_error(row, scope, config, predictions or {})
                except ValueError as error:
                    issues.append(issue("invalid_error_record", str(error), sample_id=sample_id))

        if predictions is not None and errors is not None:
            failed = set(reported) | {sample_id for sample_id, row in predictions.items()
                                      if sample_id in scope and row.get("status") == "error"}
            n_failed = len(failed)
            complete = bool(scope) and n_successful == len(scope) and not failed
        if gt is not None or (predictions is not None and errors is not None):
            available = {"ground_truth": gt is not None, "prediction": predictions is not None and errors is not None}
            for error in evaluation_errors(scope, gt or {}, predictions or {}, reported):
                if available[error["source"]]:
                    issues.append(issue("unscored_sample", error["reason"],
                                        sample_id=error["sample_id"], source=error["source"]))

    expected = None if scope is None else list(scope)
    counts = {"n_expected": None if expected is None else len(expected),
              "n_processed": n_successful, "n_errors": n_failed, "complete": complete}
    if batch is not None:
        check_batch_meta(batch, docs.get("method_config"), inputs, config, counts, issues)

    report = {
        "status": "blocked" if issues else "ready",
        "files": inputs, "issues": issues, "expected_ids": expected,
        "expected_images": counts["n_expected"], "successful_predictions": n_successful,
        "failed_samples": n_failed, "reported_error_rows": None if errors is None else len(errors),
        "batch_experiment_id": batch.get("experiment_id") if batch is not None else None,
    }
    return report, snapshots, batch
