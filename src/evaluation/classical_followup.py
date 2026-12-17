"""Check K2/K3 deliveries against the accepted K1 parameters and score val only."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

from .evaluate import digest
from .k1_validation import REFERENCE_CONFIG, csv_rows, extract_verified, write_json
from .run_batch import run_tasks

VARIANTS = (("K2", None), ("K3", "opening"), ("K3", "closing"))


def expected_config(baseline, winner, variant, operation):
    if (variant, operation) not in VARIANTS:
        raise ValueError("Expected K2, K3-Opening or K3-Closing")
    return dict(baseline, threshold=winner["threshold"], min_area=winner["min_area"],
                variant=variant, gaussian_enabled=variant == "K2",
                morphology_enabled=variant == "K3", morphology_operation=operation)


def primary_key(row):
    tp, fp, fn = (row[k] for k in ("tp", "fp", "fn"))
    return (Fraction(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn else Fraction(0),
            Fraction(tp, tp + fn) if tp + fn else Fraction(0), -fp)


def evaluate_followup(archive, manifest, ground_truth, k1_decision, output_root,
                      *, reference_config=REFERENCE_CONFIG):
    previous = json.loads(k1_decision.read_text(encoding="utf-8-sig"))
    if (previous.get("status") != "complete" or previous.get("selection_split") != "val"
            or previous.get("comparison_iou") != 0.5 or previous.get("comparison_operator") != ">="):
        raise ValueError("A completed K1 validation decision at IoU >=0.50 is required")
    winner = previous["protocol_best"]
    if winner.get("n_images") != 200 or winner.get("is_mock") is not False:
        raise ValueError("K1 decision must cover the real 200-image validation scope")
    for name, path in (("manifest", manifest), ("ground_truth", ground_truth)):
        if digest(path) != previous[name + "_sha256"]:
            raise ValueError(f"{name} differs from the accepted K1 delivery")
    output_root.mkdir(parents=True, exist_ok=False)
    incoming = output_root / "incoming"
    hashes = extract_verified(archive, incoming)
    sources = csv_rows(incoming / "summary.csv")
    if [(r["variant"], r["morphology_operation"] or None) for r in sources] != list(VARIANTS):
        raise ValueError("Expected exactly K2, K3-Opening, K3-Closing in protocol order")
    baseline = json.loads(reference_config.read_text(encoding="utf-8-sig"))
    tasks = []
    for source in sources:
        folder = incoming / source["experiment_id"]
        if folder.parent != incoming:
            raise ValueError("Invalid experiment directory")
        variant, operation = source["variant"], source["morphology_operation"] or None
        config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
        wanted = expected_config(baseline, winner, variant, operation)
        if json.dumps(config, sort_keys=True) != json.dumps(wanted, sort_keys=True):
            raise ValueError("Follow-up settings differ from accepted K1/common parameters")
        if (int(source["threshold"]) != winner["threshold"]
                or int(source["min_area"]) != winner["min_area"]
                or source["config_sha256"] != digest(folder / "config.json")
                or source["manifest_sha256"] != previous["manifest_sha256"]):
            raise ValueError("Technical summary config or data locks differ")
        if (int(source["n_expected"]) != 200 or int(source["n_processed"]) != 200
                or int(source["n_errors"]) != 0 or source["complete"].lower() != "true"):
            raise ValueError("Technical summary reports an incomplete candidate")
        tasks.append({"experiment_id": source["experiment_id"] + "-isil-eval", "method": variant,
                      "condition": "clean", "split": "val", "is_mock": False,
                      "batch_dir": str(folder.resolve())})
    jobs = {"manifest": str(manifest.resolve()), "ground_truth": str(ground_truth.resolve()),
            "seed": 42, "expected_manifest_sha256": previous["manifest_sha256"],
            "expected_ground_truth_sha256": previous["ground_truth_sha256"], "tasks": tasks}
    task_file = output_root / "tasks.json"
    write_json(task_file, jobs)
    preflight = run_tasks(task_file, output_root / "evaluations", check_only=True)
    write_json(output_root / "preflight.json", preflight)
    if preflight["status"] != "ready":
        raise ValueError("Follow-up delivery blocked; see preflight.json")
    result = run_tasks(task_file, output_root / "evaluations")
    write_json(output_root / "evaluation_run.json", result)
    if result["status"] != "complete":
        raise ValueError("Follow-up evaluation is incomplete")
    primary, secondary = [], []
    for source, task in zip(sources, result["tasks"]):
        for summary in csv_rows(Path(task["output"]) / "summary.csv"):
            counts = {k: int(summary[k]) for k in ("tp", "fp", "fn", "n_gt", "n_pred", "n_images")}
            if (counts["n_images"] != 200 or counts["n_gt"] != winner["n_gt"]
                    or counts["tp"] + counts["fn"] != counts["n_gt"]
                    or counts["tp"] + counts["fp"] != int(source["total_predicted_boxes"])):
                raise ValueError("Follow-up totals do not reconcile with the common GT/source")
            for field in ("mean", "median"):
                if not math.isclose(float(summary[field + "_ms"]),
                                    float(source[field + "_elapsed_ms"]), abs_tol=1e-8):
                    raise ValueError("Batch timing summary differs from prediction records")
            row = dict(counts, method=source["variant"], operation=source["morphology_operation"] or None,
                       experiment_id=source["experiment_id"], iou_threshold=summary["iou_threshold"],
                       threshold=winner["threshold"], min_area=winner["min_area"],
                       config_sha256=digest(incoming / source["experiment_id"] / "config.json"),
                       **{k: float(summary[k]) for k in ("precision", "recall", "f1")})
            (primary if summary["iou_threshold"] == "0.5" else secondary).append(row)
    k3_rows = [row for row in primary if row["method"] == "K3"]
    # Python's stable max preserves Opening before Closing on a complete tie.
    best_k3 = max(k3_rows, key=primary_key)
    comparison = [dict(winner, method="K1", operation=None), *primary]
    best_key = max(primary_key(row)[0] for row in comparison)
    report = {"status": "complete", "selection_split": "val", "comparison_iou": 0.5,
              "comparison_operator": ">=", "comparison": comparison, "secondary": secondary,
              "k3_protocol_best": best_k3,
              "highest_primary_f1": [row for row in comparison if primary_key(row)[0] == best_key],
              "owner_confirmation_required": "Beyza confirms the final classical method/config",
              "manifest_sha256": previous["manifest_sha256"],
              "ground_truth_sha256": previous["ground_truth_sha256"],
              "archive_sha256": digest(archive), "k1_decision_sha256": digest(k1_decision),
              "payload_sha256": hashes, "test_evaluated": False}
    write_json(output_root / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "manifest", "ground-truth", "k1-decision", "output-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference-config", type=Path, default=REFERENCE_CONFIG)
    try:
        result = evaluate_followup(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Classical follow-up rejected: {error}\n")
    print(json.dumps(result["highest_primary_f1"], ensure_ascii=False))


if __name__ == "__main__":
    main()
