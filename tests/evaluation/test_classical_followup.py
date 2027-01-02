import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.evaluation.classical_followup import evaluate_followup, expected_config, primary_key, VARIANTS
from src.evaluation.evaluate import digest
from src.evaluation.k1_validation import REFERENCE_CONFIG


class FollowupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest, self.gt = self.root / "manifest.csv", self.root / "gt.jsonl"
        ids = [f"synthetic/{i:03d}" for i in range(200)]
        with self.manifest.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sample_id", "group_id", "reference_path", "test_path", "annotation_path", "split", "width", "height"))
            writer.writerows((sid, "synthetic", "", "", "", "val", 640, 640) for sid in ids)
        base = lambda sid: {"schema_version": "1.0", "sample_id": sid, "split": "val", "is_mock": False, "width": 640, "height": 640}
        self.gt.write_text("".join(json.dumps(base(sid) | {"boxes": [{"bbox": [10, 10, 30, 30], "class_id": 0}]}) + "\n" for sid in ids))
        winner = {"threshold": 15, "min_area": 10, "tp": 1, "fp": 0, "fn": 199,
                  "n_images": 200, "n_gt": 200, "n_pred": 1, "is_mock": False,
                  "precision": 1.0, "recall": 0.005, "f1": 2 / 201}
        self.decision = self.root / "k1.json"
        self.decision.write_text(json.dumps({"status": "complete", "selection_split": "val", "comparison_iou": 0.5, "comparison_operator": ">=", "protocol_best": winner, "manifest_sha256": digest(self.manifest), "ground_truth_sha256": digest(self.gt)}))
        self.files = {}; rows = []
        baseline = json.loads(REFERENCE_CONFIG.read_text())
        for index, (variant, operation) in enumerate(VARIANTS, 1):
            name = f"run-{index}"; config = expected_config(baseline, winner, variant, operation)
            raw = json.dumps(config).encode(); sha = hashlib.sha256(raw).hexdigest()
            predictions = [base(sid) | {"method": variant, "condition": "clean", "elapsed_ms": 1.0,
                           "boxes": [{"bbox": [10, 10, 30, 30], "class_id": None, "confidence": None}] if i < index else []} for i, sid in enumerate(ids)]
            meta = {"experiment_id": name, "method": variant, "condition": "clean", "split": "val", "is_mock": False, "manifest_sha256": digest(self.manifest), "config_sha256": sha, "config": config, "n_expected": 200, "n_processed": 200, "n_errors": 0, "complete": True}
            self.files[name + "/config.json"] = raw
            self.files[name + "/run_meta.json"] = json.dumps(meta).encode()
            self.files[name + "/predictions.jsonl"] = "".join(json.dumps(p) + "\n" for p in predictions).encode()
            self.files[name + "/errors.jsonl"] = b""
            rows.append({"experiment_id": name, "variant": variant, "morphology_operation": operation or "", "threshold": 15, "min_area": 10, "n_expected": 200, "n_processed": 200, "n_errors": 0, "complete": True, "total_predicted_boxes": index, "mean_elapsed_ms": 1.0, "median_elapsed_ms": 1.0, "manifest_sha256": digest(self.manifest), "config_sha256": sha})
        stream = io.StringIO(); writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        self.files["summary.csv"] = stream.getvalue().encode()
        self.archive = self.root / "delivery.zip"; self.output = self.root / "output"

    def package(self):
        with zipfile.ZipFile(self.archive, "w") as z:
            for name, raw in self.files.items(): z.writestr(name, raw)
            z.writestr("SHA256SUMS.txt", "".join(hashlib.sha256(raw).hexdigest() + "  " + name + "\n" for name, raw in self.files.items()))

    def run_delivery(self):
        self.package()
        return evaluate_followup(self.archive, self.manifest, self.gt, self.decision, self.output)

    def test_three_valid_variants_and_no_overwrite(self):
        result = self.run_delivery()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["k3_protocol_best"]["operation"], "closing")
        self.assertEqual(result["highest_primary_f1"][0]["operation"], "closing")
        self.assertFalse(result["test_evaluated"])
        with self.assertRaises(FileExistsError): self.run_delivery()

    def test_unapproved_setting_is_blocked_even_with_valid_archive_hash(self):
        path = "run-2/config.json"; cfg = json.loads(self.files[path]); cfg["padding"] = 2
        self.files[path] = json.dumps(cfg).encode()
        with self.assertRaisesRegex(ValueError, "settings differ"): self.run_delivery()
        self.assertFalse((self.output / "comparison.json").exists())

    def test_incomplete_predictions_block_all_scoring(self):
        self.files["run-2/predictions.jsonl"] = b""
        with self.assertRaisesRegex(ValueError, "delivery blocked"): self.run_delivery()
        self.assertFalse((self.output / "comparison.json").exists())

    def test_new_gt_cannot_reuse_a_previous_k1_decision(self):
        self.gt.write_text(self.gt.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "ground_truth differs"): self.run_delivery()
        self.assertFalse(self.output.exists())

    def test_exact_k3_tie_preserves_opening_order(self):
        opening = {"tp": 1, "fp": 1, "fn": 1, "operation": "opening"}
        closing = opening | {"operation": "closing"}
        self.assertEqual(max([opening, closing], key=primary_key)["operation"], "opening")
