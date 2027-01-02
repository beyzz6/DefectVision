import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.evaluation.evaluate import digest
from src.evaluation.run_batch import main, run_tasks


def write_json(path, data):
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "evaluation"
        self.jobs = self.root / "tasks.json"
        self.manifest = self.root / "manifest.csv"
        self.gt = self.root / "gt.jsonl"
        self.ids = {"train": ["mock/a", "mock/b", "mock/c"], "val": ["mock/d"]}
        with self.manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sample_id", "group_id", "reference_path", "test_path",
                             "annotation_path", "split", "width", "height"))
            for split, ids in self.ids.items():
                for sample_id in ids:
                    writer.writerow((sample_id, "mock", "", "", "", split, 640, 640))
        write_jsonl(self.gt, [dict(self.record(i, split), boxes=[{"bbox": [1, 1, 3, 3], "class_id": 0}])
                             for split, ids in self.ids.items() for i in ids])

    def record(self, sample_id, split):
        return {"sample_id": sample_id, "split": split, "schema_version": "1.0",
                "is_mock": True, "width": 640, "height": 640}

    def delivery(self, method, split):
        experiment = f"pilot-{method}-{split}"
        directory = self.root / experiment
        directory.mkdir()
        config = {"variant": method}
        write_json(directory / "config.json", config)
        predictions = [dict(self.record(i, split), method=method, condition="clean",
                            elapsed_ms=None, boxes=[]) for i in self.ids[split]]
        predictions[0]["boxes"] = [{"bbox": [1, 1, 3, 3], "class_id": None, "confidence": None}]
        write_jsonl(directory / "predictions.jsonl", predictions)
        write_jsonl(directory / "errors.jsonl", [])
        batch = {"experiment_id": experiment, "method": method, "split": split, "condition": "clean",
                 "is_mock": True, "manifest_sha256": digest(self.manifest),
                 "config_sha256": digest(directory / "config.json"), "config": config,
                 "n_expected": len(predictions), "n_processed": len(predictions),
                 "n_errors": 0, "complete": True, "timing_scope": "batch detect only"}
        write_json(directory / "run_meta.json", batch)
        task = {"experiment_id": f"{experiment}-eval", "batch_dir": experiment, "method": method,
                "split": split, "condition": "clean", "is_mock": True}
        return task, directory, batch, predictions

    def run_jobs(self, *tasks, check_only=False):
        write_json(self.jobs, {"manifest": self.manifest.name, "ground_truth": self.gt.name,
                              "seed": 42, "tasks": tasks})
        return run_tasks(self.jobs, self.output, check_only=check_only)

    def test_ready_delivery_and_scoring_keep_train_and_val_separate(self):
        train, _, _, _ = self.delivery("K1", "train")
        val, _, _, _ = self.delivery("K1", "val")
        checked = self.run_jobs(train, val, check_only=True)
        self.assertEqual(checked["status"], "ready")
        self.assertFalse(self.output.exists())
        self.assertEqual([row["expected_ids"] for row in checked["tasks"]], list(self.ids.values()))
        self.assertEqual([row["expected_images"] for row in checked["tasks"]], [3, 1])

        result = self.run_jobs(train, val)
        self.assertEqual(result["status"], "complete")
        for row in result["tasks"]:
            out = Path(row["output"])
            with (out / "summary.csv").open(encoding="utf-8", newline="") as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual([line["iou_threshold"] for line in summary], ["0.5", "0.33"])
            self.assertEqual(summary[0]["split"], row["split"])
            self.assertEqual(int(summary[0]["fn"]), len(self.ids[row["split"]]) - 1)
            self.assertEqual(json.loads((out / "run_meta.json").read_text())["timing_scope"], "batch detect only")

        original = (Path(result["tasks"][0]["output"]) / "summary.csv").read_bytes()
        duplicate = self.run_jobs(train)
        self.assertEqual(duplicate["status"], "incomplete")
        self.assertIn("output_exists", {i["code"] for i in duplicate["tasks"][0]["issues"]})
        self.assertEqual((Path(result["tasks"][0]["output"]) / "summary.csv").read_bytes(), original)

    def test_wrong_manifest_and_config_hashes_block_scoring(self):
        task, folder, meta, _ = self.delivery("K2", "val")
        meta.update(manifest_sha256="0" * 64, config_sha256="1" * 64)
        write_json(folder / "run_meta.json", meta)
        result = self.run_jobs(task)
        report = result["tasks"][0]
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual({i["file"] for i in report["issues"] if i["code"] == "hash_mismatch"},
                         {"manifest", "method_config"})
        self.assertFalse(self.output.exists())

    def test_transient_windows_publish_failure_retries_without_recomputing(self):
        task, _, _, _ = self.delivery("K1", "val")
        original_rename = Path.rename
        renames = []

        def rename(source, destination):
            renames.append((source, destination))
            if len(renames) == 1:
                error = PermissionError("temporary Windows access denial")
                error.winerror = 5
                raise error
            return original_rename(source, destination)

        with patch.object(Path, "rename", rename), patch("src.evaluation.evaluate.sleep"):
            result = self.run_jobs(task)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(renames), 2)
        self.assertEqual(renames[0], renames[1])
        self.assertTrue((Path(result["tasks"][0]["output"]) / "summary.csv").is_file())

    def test_wrong_split_method_condition_and_data_mode_are_flagged(self):
        task, folder, meta, predictions = self.delivery("K3", "train")
        meta.update(split="val", method="K2", condition="shift3", is_mock=False)
        predictions[0]["split"] = "val"
        predictions[1]["method"] = "K2"
        predictions[2]["is_mock"] = False
        write_json(folder / "run_meta.json", meta)
        write_jsonl(folder / "predictions.jsonl", predictions)
        report = self.run_jobs(task)["tasks"][0]
        self.assertEqual(report["status"], "blocked")
        self.assertEqual({i["field"] for i in report["issues"] if i["code"] == "metadata_mismatch"},
                         {"split", "method", "condition", "is_mock"})
        self.assertEqual({i["sample_id"] for i in report["issues"] if i["code"] == "invalid_record"},
                         set(self.ids["train"]))
        self.assertFalse(self.output.exists())

    def test_missing_files_and_rows_do_not_block_independent_ready_task(self):
        missing, folder, _, _ = self.delivery("K1", "train")
        (folder / "errors.jsonl").unlink()
        (folder / "config.json").unlink()
        absent_row, folder, _, predictions = self.delivery("K2", "train")
        write_jsonl(folder / "predictions.jsonl", predictions[:-1])
        ready, _, _, _ = self.delivery("K3", "val")

        result = self.run_jobs(missing, absent_row, ready)
        self.assertEqual(result["status"], "incomplete")
        missing_report, absent_report, ready_report = result["tasks"]
        self.assertEqual({i["file"] for i in missing_report["issues"] if i["code"] == "missing_file"},
                         {"errors", "method_config"})
        self.assertIn({"code": "unscored_sample", "message": "Missing prediction row",
                       "sample_id": "mock/c", "source": "prediction"}, absent_report["issues"])
        self.assertIsNone(missing_report["output"])
        self.assertIsNone(absent_report["output"])
        self.assertEqual(ready_report["status"], "complete", ready_report["issues"])
        self.assertEqual([p.name for p in self.output.iterdir()], [ready["experiment_id"]])

    def test_reported_failure_is_distinct_from_empty_predictions_and_conflicts(self):
        task, folder, meta, predictions = self.delivery("K3", "train")
        failed_id = self.ids["train"][-1]
        meta.update(complete=False, n_processed=2, n_errors=1)
        write_json(folder / "run_meta.json", meta)
        write_jsonl(folder / "predictions.jsonl", predictions[:-1])
        write_jsonl(folder / "errors.jsonl", [{"sample_id": failed_id, "error": "image decode failed"}])
        report = self.run_jobs(task)["tasks"][0]
        self.assertEqual(report["successful_predictions"], 2)
        self.assertEqual(report["failed_samples"], 1)
        self.assertIn({"code": "unscored_sample", "message": "image decode failed",
                       "sample_id": failed_id, "source": "prediction"}, report["issues"])
        self.assertFalse(self.output.exists())

        write_jsonl(folder / "predictions.jsonl", predictions)
        conflict = self.run_jobs(task)["tasks"][0]
        self.assertTrue(any("Conflicting successful prediction" in i["message"] for i in conflict["issues"]))
        self.assertFalse(self.output.exists())

    def test_cli_writes_a_separate_report_and_returns_nonzero_for_blocked_task(self):
        task, folder, _, _ = self.delivery("K1", "val")
        (folder / "run_meta.json").unlink()
        self.run_jobs(task, check_only=True)
        report_path = self.root / "report.json"
        args = ["run_batch", "--tasks", str(self.jobs), "--output-root", str(self.output),
                "--report", str(report_path), "--check-only"]
        with patch("sys.argv", args), patch("sys.stdout"):
            self.assertEqual(main(), 1)
        first = report_path.read_bytes()
        report = json.loads(first)
        self.assertEqual(report["tasks"][0]["issues"][0]["file"], "run_meta")
        with patch("sys.argv", args), patch("sys.stderr"), self.assertRaises(SystemExit) as rejected:
            main()
        self.assertEqual(rejected.exception.code, 2)
        self.assertEqual(report_path.read_bytes(), first)
