import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.evaluate import evaluate


FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "mock" / "evaluation"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.manifest = self.work / "manifest.csv"
        self.gt_path = self.work / "ground_truth.jsonl"
        self.pred_path = self.work / "predictions.jsonl"
        self.config_path = self.work / "experiment.json"
        for path in (self.manifest, self.gt_path, self.pred_path, self.config_path):
            path.write_bytes((FIXTURE / path.name).read_bytes())
        self.gt = json.loads(self.gt_path.read_text(encoding="utf-8"))
        self.pred = json.loads(self.pred_path.read_text(encoding="utf-8"))
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))

    def run_evaluation(self, **kwargs):
        return evaluate(self.manifest, self.gt_path, self.pred_path, self.config_path,
                        self.work / "results", **kwargs)

    def test_prd_fixture_and_run_is_not_overwritten(self):
        output, meta = self.run_evaluation()
        rows = read_csv(output / "summary.csv")
        self.assertEqual([r["iou_threshold"] for r in rows], ["0.5", "0.33"])
        for row in rows:
            self.assertEqual((row["tp"], row["fp"], row["fn"], row["f1"]), ("1", "2", "0", "0.5"))
            self.assertEqual((row["mean_matched_iou"], row["mean_ms"]), ("1.0", ""))
        self.assertEqual(meta["status"], "complete")
        self.assertTrue(meta["is_mock"])
        self.assertEqual(meta["n_errors"], 0)
        with self.assertRaises(FileExistsError):
            self.run_evaluation()

    def test_reports_missing_row_separately_from_empty_prediction(self):
        self.pred["boxes"] = []
        jsonl(self.pred_path, [self.pred])
        output, meta = self.run_evaluation()
        row = read_csv(output / "summary.csv")[0]
        self.assertEqual((row["fn"], row["mean_matched_iou"], row["status"]), ("1", "", "complete"))

        self.config["experiment_id"] += "-missing"
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")
        jsonl(self.pred_path, [])
        output, meta = self.run_evaluation()
        self.assertEqual((meta["status"], meta["n_measured_images"], meta["n_errors"]), ("incomplete", 0, 1))
        self.assertEqual(json.loads((output / "errors.jsonl").read_text())["reason"], "Missing prediction row")

    def test_empty_gt_counts_each_prediction_as_false_positive(self):
        self.gt["boxes"] = []
        jsonl(self.gt_path, [self.gt])
        output, _ = self.run_evaluation()
        row = read_csv(output / "summary.csv")[0]
        self.assertEqual((row["tp"], row["fp"], row["fn"]), ("0", "3", "0"))
        self.assertEqual((row["recall"], row["mean_matched_iou"]), ("0.0", ""))

    def test_yolo_class_disagreement_is_matched_and_attributed_to_gt_class(self):
        self.config["prediction_kind"] = "yolo"
        self.config["method"] = self.pred["method"] = "Y11n"
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")
        self.gt["boxes"][0]["class_id"] = 3
        self.pred["boxes"] = [{"bbox": [100, 100, 120, 120], "class_id": 1, "confidence": .8}]
        jsonl(self.gt_path, [self.gt])
        jsonl(self.pred_path, [self.pred])
        output, _ = self.run_evaluation()
        classes = read_csv(output / "per_class_recall.csv")
        self.assertEqual((classes[3]["tp"], classes[3]["recall"]), ("1", "1.0"))
        self.assertEqual((classes[1]["n_gt"], classes[1]["tp"]), ("0", "0"))
        self.assertEqual(read_csv(output / "summary.csv")[0]["f1"], "1.0")

    def test_micro_scores_use_total_boxes_not_mean_of_image_scores(self):
        self.manifest.write_text(self.manifest.read_text() + "mock/002,mock,,,,val,640,640\n")
        second_gt = dict(self.gt, sample_id="mock/002", boxes=[
            {"bbox": [0, 0, 20, 20], "class_id": 2}, {"bbox": [30, 30, 50, 50], "class_id": 2},
        ])
        jsonl(self.gt_path, [self.gt, second_gt])
        jsonl(self.pred_path, [self.pred, dict(self.pred, sample_id="mock/002", boxes=[])])
        output, _ = self.run_evaluation()
        row = read_csv(output / "summary.csv")[0]
        self.assertEqual((row["tp"], row["fp"], row["fn"]), ("1", "2", "2"))
        self.assertAlmostEqual(float(row["precision"]), 1 / 3)
        self.assertAlmostEqual(float(row["recall"]), 1 / 3)
        self.assertAlmostEqual(float(row["f1"]), 1 / 3)

    def test_duplicate_prediction_and_gt_ids_are_rejected(self):
        jsonl(self.pred_path, [self.pred, self.pred])
        with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
            self.run_evaluation()
        jsonl(self.pred_path, [self.pred])
        jsonl(self.gt_path, [self.gt, self.gt])
        with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
            self.run_evaluation()

    def test_mixed_mock_real_rows_are_rejected(self):
        for path, record in ((self.gt_path, self.gt), (self.pred_path, self.pred)):
            with self.subTest(path=path):
                jsonl(path, [dict(record, is_mock=False)])
                with self.assertRaisesRegex(ValueError, "Mock/real mismatch"):
                    self.run_evaluation()
                jsonl(path, [record])

    def test_out_of_bounds_coordinates_and_invalid_gt_class_are_rejected(self):
        for patch in ({"bbox": [1, 1, 641, 30]}, {"class_id": 6}):
            with self.subTest(patch=patch):
                jsonl(self.gt_path, [dict(self.gt, boxes=[{**self.gt["boxes"][0], **patch}])])
                with self.assertRaises(ValueError):
                    self.run_evaluation()

    def test_real_test_requires_locked_config_before_evaluation(self):
        self.config.update(is_mock=False, split="test")
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Real test requires a locked"):
            self.run_evaluation()
