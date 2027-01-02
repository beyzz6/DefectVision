"""Synthetic archived deliveries; no training, detector, weights or images."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.evaluate import digest
from src.evaluation.run_batch import read_tasks, run_tasks


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class YoloDeliveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "manifest.csv"
        self.gt = self.root / "ground_truth.jsonl"
        self.jobs = self.root / "tasks.json"
        self.output = self.root / "evaluation"
        self.ids = ["mock/a", "mock/b"]
        self.model_hash = "a" * 64
        with self.manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sample_id", "group_id", "reference_path", "test_path",
                             "annotation_path", "split", "width", "height"))
            for sample_id in self.ids:
                writer.writerow((sample_id, "mock", "", "", "", "val", 640, 640))
        write_rows(self.gt, [dict(self.record(sid), boxes=[{
            "bbox": [20, 20, 40, 40], "class_id": 0
        }]) for sid in self.ids])

    def record(self, sample_id):
        # Real-mode flags are exercised using synthetic records only.
        return {"schema_version": "1.0", "sample_id": sample_id, "split": "val",
                "width": 640, "height": 640, "is_mock": False}

    def delivery(self, name="candidate", confidence=0.25):
        folder = self.root / name
        folder.mkdir()
        config = {"variant": "yolo", "model": {"name": "yolo11n"},
                  "inference": {"confidence": confidence, "iou": 0.5, "max_det": 300}}
        write_json(folder / "method_config.json", config)
        predictions = [dict(self.record(sid), method="yolo", condition="clean",
                            boxes=[], elapsed_ms=2.0, status="ok") for sid in self.ids]
        predictions[0]["boxes"] = [
            {"bbox": [20, 20, 40, 40], "class_id": 5, "confidence": 0.9},
            {"bbox": [20, 20, 40, 40], "class_id": 5, "confidence": 0.8},
            {"bbox": [100, 100, 120, 120], "class_id": 3, "confidence": 0.7},
        ]
        write_rows(folder / "predictions.jsonl", predictions)
        write_rows(folder / "errors.jsonl", [])
        meta = {"experiment_id": name, "method": "yolo", "prediction_kind": "yolo",
                "condition": "clean", "split": "val", "is_mock": False,
                "manifest_sha256": digest(self.manifest), "config": config,
                "config_sha256": digest(folder / "method_config.json"),
                "model_sha256": self.model_hash, "model_name": "yolo11n",
                "n_expected": 2, "n_processed": 2, "n_errors": 0, "complete": True,
                "timing_scope": "detect only"}
        write_json(folder / "run_meta.json", meta)
        task = {"experiment_id": name + "-eval", "method": "yolo", "split": "val",
                "condition": "clean", "is_mock": False, "batch_dir": name,
                "confidence": confidence, "expected_model_sha256": self.model_hash}
        return task, folder, config, meta, predictions

    def job_list(self, *tasks):
        return {"manifest": self.manifest.name, "ground_truth": self.gt.name, "seed": 42,
                "expected_manifest_sha256": digest(self.manifest),
                "expected_ground_truth_sha256": digest(self.gt), "expected_images": 2,
                "tasks": list(tasks)}

    def run_jobs(self, data, **kwargs):
        write_json(self.jobs, data)
        return run_tasks(self.jobs, self.output, **kwargs)

    def test_ready_then_score_class_agnostic_without_loading_model(self):
        task, folder, _, _, _ = self.delivery()
        hashes = {p.name: digest(p) for p in folder.iterdir()}
        data = self.job_list(task)
        checked = self.run_jobs(data, check_only=True)
        self.assertEqual(checked["status"], "ready", checked)
        self.assertFalse(self.output.exists())
        result = self.run_jobs(data)
        self.assertEqual(result["status"], "complete", result)
        out = Path(result["tasks"][0]["output"])
        with (out / "summary.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                self.assertEqual([int(row[k]) for k in ("tp", "fp", "fn")], [1, 2, 1])
                self.assertEqual(float(row["f1"]), 0.4)
        meta = json.loads((out / "run_meta.json").read_text())
        self.assertEqual(meta["reported_model_sha256"], self.model_hash)
        self.assertEqual(meta["model_verification"], "batch_metadata_only")
        self.assertIsNone(meta["model_sha256"])
        self.assertEqual(hashes, {p.name: digest(p) for p in folder.iterdir()})

    def test_data_and_checkpoint_mismatches_block_scoring(self):
        task, _, _, _, _ = self.delivery()
        task["expected_model_sha256"] = "b" * 64
        data = self.job_list(task)
        data.update(expected_manifest_sha256="c" * 64, expected_ground_truth_sha256="d" * 64)
        report = self.run_jobs(data)["tasks"][0]
        self.assertEqual(report["status"], "blocked")
        self.assertEqual({i["file"] for i in report["issues"] if i["code"] == "hash_mismatch"},
                         {"manifest", "ground_truth"})
        self.assertIn("model_hash_mismatch", {i["code"] for i in report["issues"]})
        self.assertFalse(self.output.exists())

    def test_real_deliveries_require_scope_and_hash_locks(self):
        task, _, _, _, _ = self.delivery()
        task.pop("expected_model_sha256")
        data = self.job_list(task)
        for key in ("expected_manifest_sha256", "expected_ground_truth_sha256", "expected_images"):
            data.pop(key)
        report = self.run_jobs(data)["tasks"][0]
        self.assertTrue({"invalid_model_lock", "invalid_input_lock", "invalid_scope_lock"}
                        <= {i["code"] for i in report["issues"]})
        self.assertFalse(self.output.exists())

    def test_threshold_scope_and_model_settings_are_checked(self):
        task, folder, config, meta, predictions = self.delivery()
        task["confidence"] = 0.5
        config["inference"]["iou"] = float("nan")
        config["inference"]["max_det"] = True
        meta["model_name"] = "another-model"
        predictions[0]["boxes"][0]["confidence"] = 0.1
        write_rows(folder / "predictions.jsonl", predictions)
        write_json(folder / "method_config.json", config)
        meta["config_sha256"] = digest(folder / "method_config.json")
        write_json(folder / "run_meta.json", meta)
        data = self.job_list(task)
        data["expected_images"] = 200
        report = self.run_jobs(data)["tasks"][0]
        self.assertTrue({"confidence_mismatch", "scope_mismatch", "invalid_inference_config",
                         "metadata_mismatch", "below_confidence"}
                        <= {i["code"] for i in report["issues"]})
        self.assertFalse(self.output.exists())

    def test_failed_candidate_does_not_prevent_independent_candidate(self):
        failed, folder, _, meta, predictions = self.delivery("failed", 0.15)
        write_rows(folder / "predictions.jsonl", predictions[:-1])
        write_rows(folder / "errors.jsonl", [{"sample_id": self.ids[-1], "error": "image decode"}])
        meta.update(n_processed=1, n_errors=1, complete=False)
        write_json(folder / "run_meta.json", meta)
        ready, _, _, _, _ = self.delivery("ready", 0.35)
        result = self.run_jobs(self.job_list(failed, ready))
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual([r["status"] for r in result["tasks"]], ["blocked", "complete"])
        self.assertEqual([p.name for p in self.output.iterdir()], [ready["experiment_id"]])

    def test_wrong_schema_and_missing_files_are_reported(self):
        task, folder, _, _, predictions = self.delivery()
        predictions[0]["boxes"][0]["class_id"] = None
        predictions[1]["boxes"] = None
        write_rows(folder / "predictions.jsonl", predictions)
        (folder / "errors.jsonl").unlink()
        report = self.run_jobs(self.job_list(task))["tasks"][0]
        self.assertEqual({i["sample_id"] for i in report["issues"] if i["code"] == "invalid_record"},
                         set(self.ids))
        self.assertIn("missing_file", {i["code"] for i in report["issues"]})

    def test_test_split_and_robustness_inputs_are_rejected(self):
        task, _, _, _, _ = self.delivery()
        for changes in ({"split": "test"}, {"condition": "shift3"}):
            with self.subTest(changes=changes):
                write_json(self.jobs, self.job_list(task | changes))
                with self.assertRaisesRegex(ValueError, "clean YOLO val"):
                    read_tasks(self.jobs)

    def test_mock_delivery_needs_no_checkpoint_or_real_data_locks(self):
        task, folder, _, meta, predictions = self.delivery()
        task.update(is_mock=True)
        task.pop("expected_model_sha256")
        meta.update(is_mock=True, model_sha256=None)
        for row in predictions:
            row.update(is_mock=True, elapsed_ms=None)
        ground_truth = [dict(self.record(sid), is_mock=True,
                             boxes=[{"bbox": [20, 20, 40, 40], "class_id": 0}]) for sid in self.ids]
        write_rows(self.gt, ground_truth)
        write_rows(folder / "predictions.jsonl", predictions)
        write_json(folder / "run_meta.json", meta)
        data = self.job_list(task)
        for key in ("expected_manifest_sha256", "expected_ground_truth_sha256", "expected_images"):
            data.pop(key)
        result = self.run_jobs(data)
        self.assertEqual(result["status"], "complete", result)

    def test_shared_checkpoint_lock_and_snapshot_hash_alias(self):
        task, folder, _, meta, _ = self.delivery()
        task.pop("expected_model_sha256")
        data = self.job_list(task)
        data["expected_model_sha256"] = self.model_hash
        self.assertEqual(self.run_jobs(data, check_only=True)["status"], "ready")
        meta["method_config_sha256"] = "b" * 64
        meta["prediction_kind"] = "classical"
        write_json(folder / "run_meta.json", meta)
        report = self.run_jobs(data)["tasks"][0]
        self.assertTrue({"hash_mismatch", "metadata_mismatch"} <=
                        {i["code"] for i in report["issues"]})


if __name__ == "__main__":
    unittest.main()
