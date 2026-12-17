import unittest
import tempfile
from pathlib import Path

import cv2
import numpy as np

from src.robustness.run import (
    load_config,
    load_manifest,
    load_ground_truth,
    find_eligible_samples,
    prepare_sample_selection,
    save_manifest,
    save_ground_truth,
    prepare_robustness_run,
)


class TestRobustnessRun(unittest.TestCase):

    def setUp(self):
        self.config = load_config()

    def test_load_config(self):
        self.assertEqual(self.config["seed"], 42)
        self.assertEqual(self.config["sample_limit"], 50)
        self.assertEqual(
            self.config["roi"],
            [8, 8, 632, 632]
        )

    def test_conditions(self):
        self.assertEqual(
            set(self.config["conditions"]),
            {"clean_subset", "shift3", "brightness80"}
        )

    def test_manifest_roundtrip(self):
        records = [{
            "sample_id": "sample_001",
            "group_id": "group_001",
            "reference_path": "reference.png",
            "test_path": "test.png",
            "annotation_path": "annotation.txt",
            "split": "test",
            "width": "640",
            "height": "640"
        }]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"

            save_manifest(records, path)
            loaded = load_manifest(path)

            self.assertEqual(loaded, records)

    def test_ground_truth_roundtrip(self):
        records = [{
            "schema_version": "1.0",
            "sample_id": "sample_001",
            "split": "test",
            "width": 640,
            "height": 640,
            "boxes": [{
                "bbox": [100, 100, 120, 120],
                "class_id": 0
            }],
            "is_mock": True
        }]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ground_truth.jsonl"

            save_ground_truth(records, path)
            loaded = load_ground_truth(path)

            self.assertEqual(
                loaded["sample_001"],
                records[0]
            )

    def test_eligible_samples(self):
        manifest = [
            {"sample_id": "valid", "split": "test"},
            {"sample_id": "invalid", "split": "test"},
            {"sample_id": "train", "split": "train"}
        ]

        ground_truth = {
            "valid": {
                "boxes": [
                    {"bbox": [100, 100, 120, 120]}
                ]
            },
            "invalid": {
                "boxes": [
                    {"bbox": [610, 610, 631, 631]}
                ]
            }
        }

        eligible, excluded = find_eligible_samples(
            manifest,
            ground_truth,
            self.config
        )

        self.assertEqual(eligible, ["valid"])
        self.assertEqual(excluded, ["invalid"])

    def test_reproducible_selection(self):
        manifest = [
            {"sample_id": f"sample_{i}", "split": "test"}
            for i in range(60)
        ]

        ground_truth = {
            row["sample_id"]: {
                "boxes": [
                    {"bbox": [100, 100, 120, 120]}
                ]
            }
            for row in manifest
        }

        first = prepare_sample_selection(
            manifest,
            ground_truth,
            self.config
        )

        second = prepare_sample_selection(
            manifest,
            ground_truth,
            self.config
        )

        self.assertEqual(
            first["selected_ids"],
            second["selected_ids"]
        )

        self.assertEqual(
            len(first["selected_ids"]),
            50
        )

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            image = np.full(
                (640, 640),
                200,
                dtype=np.uint8
            )

            self.assertTrue(
                cv2.imwrite(str(root / "reference.png"), image)
            )

            self.assertTrue(
                cv2.imwrite(str(root / "test.png"), image)
            )

            (root / "annotation.txt").write_text(
                "100 100 120 120 0\n",
                encoding="utf-8"
            )

            manifest = [{
                "sample_id": "group_001/sample_001",
                "group_id": "group_001",
                "reference_path": "reference.png",
                "test_path": "test.png",
                "annotation_path": "annotation.txt",
                "split": "test",
                "width": 640,
                "height": 640
            }]

            ground_truth = [{
                "schema_version": "1.0",
                "sample_id": "group_001/sample_001",
                "split": "test",
                "width": 640,
                "height": 640,
                "boxes": [{
                    "bbox": [100, 100, 120, 120],
                    "class_id": 0
                }],
                "is_mock": True
            }]

            manifest_path = root / "manifest.csv"
            gt_path = root / "ground_truth.jsonl"

            save_manifest(manifest, manifest_path)
            save_ground_truth(ground_truth, gt_path)

            run_dir = prepare_robustness_run(
                manifest_path=manifest_path,
                gt_path=gt_path,
                data_root=root,
                output_root=root / "outputs"
            )

            expected = {
                "clean_subset": ([100, 100, 120, 120], 200),
                "shift3": ([103, 103, 123, 123], 200),
                "brightness80": ([100, 100, 120, 120], 160)
            }

            for condition, (bbox, pixel) in expected.items():

                condition_dir = run_dir / condition

                self.assertTrue(
                    (condition_dir / "manifest.csv").exists()
                )

                self.assertTrue(
                    (condition_dir / "condition.json").exists()
                )

                gt = load_ground_truth(
                    condition_dir / "ground_truth.jsonl"
                )

                self.assertEqual(
                    gt["group_001/sample_001"]["boxes"][0]["bbox"],
                    bbox
                )

                self.assertTrue(
                    gt["group_001/sample_001"]["is_mock"]
                )

                result_image = cv2.imread(
                    str(condition_dir / "images" / "group_001/sample_001.png"),
                    cv2.IMREAD_UNCHANGED
                )

                self.assertIsNotNone(result_image)

                self.assertEqual(
                    result_image.shape,
                    (640, 640)
                )

                self.assertEqual(
                    int(result_image[100, 100]),
                    pixel
                )

                if condition == "shift3":
                    self.assertEqual(
                        int(result_image[0, 0]),
                        0
                    )

            original = cv2.imread(
                str(root / "test.png"),
                cv2.IMREAD_UNCHANGED
            )

            np.testing.assert_array_equal(original, image)

            reference = cv2.imread(
                str(root / "reference.png"),
                cv2.IMREAD_UNCHANGED
            )

            np.testing.assert_array_equal(reference, image)

            relocated = run_dir.rename(root / "relocated")

            for condition in expected:
                rows = load_manifest(
                    relocated / condition / "manifest.csv"
                )

                row = rows[0]

                for field in (
                    "reference_path",
                    "test_path",
                    "annotation_path"
                ):
                    value = row[field]

                    self.assertFalse(Path(value).is_absolute())
                    self.assertNotIn(chr(92), value)
                    self.assertNotIn("..", value.split("/"))
                    self.assertTrue((relocated / value).is_file())

                self.assertEqual(
                    row["test_path"],
                    f"{condition}/images/group_001/sample_001.png"
                )

                self.assertEqual(
                    (relocated / row["reference_path"]).read_bytes(),
                    (root / "reference.png").read_bytes()
                )

                self.assertEqual(
                    (relocated / row["annotation_path"]).read_bytes(),
                    (root / "annotation.txt").read_bytes()
                )


if __name__ == "__main__":
    unittest.main()