"""DefectVision arayüz modüllerinin otomatik testleri.

Kişi 4 - Elif Nur Aydın
"""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.data_loader import (
    load_csv,
    load_jsonl,
    load_image,
    load_predictions,
    index_by_sample_id,
    get_sample_ids,
)

from app.visualization import (
    validate_bbox,
    create_label,
    draw_boxes,
    draw_comparison,
)


class TestDataLoader(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_load_csv(self):
        path = self.root / "manifest.csv"

        path.write_text(
            "sample_id,split\npcb_001,test\n",
            encoding="utf-8",
        )

        records = load_csv(path)

        self.assertEqual(records[0]["sample_id"], "pcb_001")

    def test_load_jsonl(self):
        path = self.root / "ground_truth.jsonl"

        record = {
            "sample_id": "pcb_001",
            "boxes": [],
            "is_mock": True,
        }

        path.write_text(
            json.dumps(record) + "\n",
            encoding="utf-8",
        )

        self.assertEqual(load_jsonl(path), [record])

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_csv(self.root / "missing.csv")

    def test_invalid_jsonl(self):
        path = self.root / "invalid.jsonl"
        path.write_text("invalid json", encoding="utf-8")

        with self.assertRaises(ValueError):
            load_jsonl(path)

    def test_duplicate_sample_id(self):
        records = [
            {"sample_id": "pcb_001"},
            {"sample_id": "pcb_001"},
        ]

        with self.assertRaises(ValueError):
            index_by_sample_id(records)

    def test_prediction_filter(self):
        path = self.root / "predictions.jsonl"

        records = [
            {
                "sample_id": "pcb_001",
                "method": "classical",
                "condition": "shift3",
                "boxes": [],
                "is_mock": True,
            },
            {
                "sample_id": "pcb_002",
                "method": "yolo",
                "condition": "shift3",
                "boxes": [],
                "is_mock": True,
            },
        ]

        path.write_text(
            "\n".join(json.dumps(row) for row in records),
            encoding="utf-8",
        )

        result = load_predictions(
            path,
            method="yolo",
            condition="shift3",
        )

        self.assertEqual(list(result), ["pcb_002"])

    def test_classical_prediction_filter(self):
        path = self.root / "predictions.jsonl"

        for method in ("K1", "K2", "K3", "classical"):
            with self.subTest(method=method):
                records = [
                    {
                        "sample_id": "pcb_001",
                        "method": method,
                        "condition": "shift3",
                        "boxes": [],
                        "is_mock": True,
                    },
                    {
                        "sample_id": "pcb_002",
                        "method": "yolo",
                        "condition": "shift3",
                        "boxes": [],
                        "is_mock": True,
                    },
                ]

                path.write_text(
                    "\n".join(json.dumps(r) for r in records),
                    encoding="utf-8",
                )

                result = load_predictions(
                    path,
                    method="classical",
                    condition="shift3",
                )

                self.assertEqual(list(result), ["pcb_001"])
                self.assertEqual(result["pcb_001"]["method"], method)

    def test_sample_selection(self):
        manifest = {
            "pcb_001": {"split": "train"},
            "pcb_002": {"split": "test"},
        }

        self.assertEqual(
            get_sample_ids(manifest),
            ["pcb_002"],
        )

    def test_load_grayscale_image(self):
        path = self.root / "pcb.png"

        image = np.full((640, 640), 200, dtype=np.uint8)

        self.assertTrue(cv2.imwrite(str(path), image))

        result = load_image(path)

        self.assertEqual(result.shape, (640, 640, 3))
        self.assertTrue(np.all(result == 200))


    def test_unicode_image_path(self):
        directory = self.root / "Görüntüler"
        directory.mkdir()
        path = directory / "örnek.png"
        original = np.full((640, 640), 200, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", original)
        self.assertTrue(ok)
        path.write_bytes(encoded.tobytes())
        self.assertTrue(np.all(load_image(path) == 200))

    def test_empty_image_file(self):
        path = self.root / "bozuk.png"
        path.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "okunamadı"):
            load_image(path)


class TestVisualization(unittest.TestCase):

    def setUp(self):
        self.image = np.zeros(
            (640, 640, 3),
            dtype=np.uint8,
        )

        self.boxes = [
            {
                "bbox": [100, 100, 120, 120],
                "class_id": 0,
                "confidence": 0.95,
            }
        ]

    def test_valid_bbox(self):
        self.assertTrue(
            validate_bbox([100, 100, 120, 120], 640, 640)
        )

    def test_invalid_bbox(self):
        self.assertFalse(
            validate_bbox([-1, 100, 120, 120], 640, 640)
        )

        self.assertFalse(
            validate_bbox([100, 100, 100, 120], 640, 640)
        )

    def test_yolo_label(self):
        label = create_label(self.boxes[0], "yolo")

        self.assertIn("Class 0", label)
        self.assertIn("0.95", label)

    def test_draw_boxes(self):
        result = draw_boxes(
            self.image,
            self.boxes,
            method="yolo",
        )

        self.assertEqual(result.shape, self.image.shape)
        self.assertFalse(np.array_equal(result, self.image))

    def test_original_image_unchanged(self):
        original = self.image.copy()

        draw_boxes(
            self.image,
            self.boxes,
            method="classical",
        )

        self.assertTrue(
            np.array_equal(self.image, original)
        )

    def test_empty_boxes(self):
        result = draw_boxes(
            self.image,
            [],
            method="gt",
        )

        self.assertTrue(
            np.array_equal(result, self.image)
        )

    def test_hide_ground_truth(self):
        result = draw_comparison(
            self.image,
            prediction_boxes=[],
            method="yolo",
            gt_boxes=self.boxes,
            show_gt=False,
        )

        self.assertTrue(
            np.array_equal(result, self.image)
        )


if __name__ == "__main__":
    unittest.main()