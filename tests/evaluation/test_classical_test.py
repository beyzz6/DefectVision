"""Frozen clean-test delivery gates, using synthetic boxes and no images."""

import csv
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.evaluation.classical_test_evaluation import RUNS, evaluate_archive
from src.evaluation.evaluate import digest


class ClassicalTestDeliveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "manifest.csv"
        self.gt = self.root / "ground_truth.jsonl"
        self.freeze = self.root / "freeze.json"
        self.detector = self.root / "detector.py"
        self.detector.write_bytes(b"# synthetic detector identity\n")
        data = self.detector.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        rows = [{"sample_id": f"synthetic/{i:03d}", "split": "test", "width": 640, "height": 640}
                for i in range(500)]
        rows.append(dict(rows[0], sample_id="synthetic/train", split="train"))
        with self.manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        truth = [dict(row, schema_version="1.0", is_mock=False,
                      boxes=[{"bbox": [100, 100, 120, 120], "class_id": i % 6}])
                 for i, row in enumerate(rows)]
        self.gt.write_text("".join(json.dumps(row) + "\n" for row in truth))
        self.members, validation = {}, []
        for run, method, config_name in RUNS:
            config = json.dumps({"variant": method}).encode()
            config_hash = hashlib.sha256(config).hexdigest()
            meta = {"experiment_id": run, "method": method, "condition": "clean", "split": "test",
                    "is_mock": False, "config": json.loads(config), "code_dirty": False,
                    "commit_sha": "synthetic-pinned-commit", "manifest_sha256": digest(self.manifest),
                    "config_sha256": config_hash, "n_expected": 500, "n_processed": 500,
                    "n_errors": 0, "complete": True, "timing_scope": "synthetic test fixture"}
            predictions = [dict(row, boxes=[{"bbox": [100, 100, 120, 120], "class_id": None,
                                            "confidence": None}], method=method, condition="clean",
                                elapsed_ms=1.0) for row in truth[:500]]
            self.members.update({f"{run}/config.json": config,
                                 f"{run}/run_meta.json": json.dumps(meta).encode(),
                                 f"{run}/errors.jsonl": b"",
                                 f"{run}/predictions.jsonl": "".join(json.dumps(r) + "\n" for r in predictions).encode()})
            validation.append({"config_path": "configs/classical/" + config_name,
                               "config_sha256": config_hash})
        self.freeze.write_text(json.dumps({"status": "frozen_before_test", "selected": "K3-Closing",
                                           "detector_blob": blob, "validation": validation}))

    def run_delivery(self):
        archive = self.root / "delivery.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, data in self.members.items():
                bundle.writestr(name, data)
        return evaluate_archive(archive, self.manifest, self.gt, self.freeze, self.detector,
                                self.root / "output", archive_sha256=digest(archive),
                                manifest_sha256=digest(self.manifest), ground_truth_sha256=digest(self.gt),
                                prediction_code_sha="synthetic-pinned-commit")

    def test_complete_frozen_test_scores_both_thresholds_without_reselection(self):
        report = self.run_delivery()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(len(report["summaries"]), 6)
        self.assertTrue(all(int(row["tp"]) == 500 and float(row["f1"]) == 1 for row in report["summaries"]))
        self.assertFalse(report["selection_changed"])
        self.assertFalse(report["cpu_benchmark_verified"])
        self.assertEqual(report["error_review_ids"], [])
        with self.assertRaises(FileExistsError):
            self.run_delivery()

    def test_missing_prediction_blocks_all_scoring_even_if_metadata_claims_complete(self):
        key = "clean-test-K2-v1/predictions.jsonl"
        self.members[key] = b"\n".join(self.members[key].splitlines()[:-1]) + b"\n"
        with self.assertRaisesRegex(ValueError, "preflight is blocked"):
            self.run_delivery()
        self.assertFalse((self.root / "output/evaluations").exists())

    def test_changed_config_or_detector_is_not_accepted_as_frozen(self):
        self.members["clean-test-K1-v1/config.json"] = b'{"variant":"K1","threshold":99}'
        with self.assertRaisesRegex(ValueError, "frozen config differs"):
            self.run_delivery()
        self.detector.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Detector differs"):
            self.run_delivery()

    def test_unexpected_archive_member_is_rejected(self):
        self.members["../escaped.txt"] = b"must never be extracted"
        with self.assertRaisesRegex(ValueError, "exactly the three"):
            self.run_delivery()
        self.assertFalse((self.root / "escaped.txt").exists())
