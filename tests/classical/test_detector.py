import json
import unittest
from pathlib import Path

import numpy as np

from src.classical.detector import _to_gray, _validate_inputs, detect


CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "classic.json"


class TestInputs(unittest.TestCase):
    def setUp(self):
        self.gray = np.arange(10000, dtype=np.uint8).reshape(100, 100)
        self.bgr = np.repeat(self.gray[:, :, None], 3, axis=2)

    def check_pair(self, reference, inspected):
        self.assertIsNone(_validate_inputs(reference, inspected))
        for image in (reference, inspected):
            result = _to_gray(image)
            self.assertEqual(result.dtype, np.uint8)
            np.testing.assert_array_equal(result, self.gray)

    def test_T01_gray(self):
        self.check_pair(self.gray, self.gray.copy())

    def test_T02_bgr(self):
        self.check_pair(self.bgr, self.bgr.copy())

    def test_T03_mixed(self):
        self.check_pair(self.gray, self.bgr)

    def test_T04_size(self):
        with self.assertRaises(ValueError):
            _validate_inputs(self.gray, self.gray[:, :80])

    def test_T05_float(self):
        with self.assertRaises(TypeError):
            _validate_inputs(self.gray.astype(np.float32), self.gray)

    def test_T06_missing(self):
        with self.assertRaises(ValueError):
            _validate_inputs(self.gray, None)

    def test_T07_bgra(self):
        with self.assertRaises(ValueError):
            _validate_inputs(np.zeros((100, 100, 4), np.uint8), self.gray)

    def test_T08_empty(self):
        with self.assertRaises(ValueError):
            _validate_inputs(self.gray[:0], self.gray[:0])

    def test_T09_gray_values(self):
        original = self.gray.copy()
        np.testing.assert_array_equal(_to_gray(self.gray), original)
        np.testing.assert_array_equal(self.gray, original)

    def test_T10_blue(self):
        blue = np.array([[[255, 0, 0]]], dtype=np.uint8)
        np.testing.assert_array_equal(_to_gray(blue), [[29]])
        np.testing.assert_array_equal(blue, [[[255, 0, 0]]])


class TestK1(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        self.ref = np.zeros((48, 80), dtype=np.uint8)
        self.img = self.ref.copy()

    def check_boxes(self, *expected):
        boxes, _ = detect(self.ref, self.img, self.config)
        self.assertCountEqual(boxes, [
            {"bbox": bbox, "class_id": None, "confidence": None}
            for bbox in expected
        ])

    def test_T11_identical(self):
        self.ref[4:9, :] = 255
        boxes, stages = detect(self.ref, self.ref.copy(), self.config)
        self.assertEqual(boxes, [])
        self.assertFalse(stages["difference"].any())
        self.assertFalse(stages["binary"].any())

    def test_T12_broken_trace(self):
        self.ref[9:13, 3:70] = 255
        self.img = self.ref.copy()
        self.img[9:13, 21:28] = 0
        self.check_boxes([21, 9, 28, 13])

    def test_T13_extra_trace(self):
        self.img[8:27, 42:45] = 255
        self.check_boxes([42, 8, 45, 27])

    def test_T14_four_pixels(self):
        # Dört piksel, 16 piksellik çevreleyen kutu.
        np.fill_diagonal(self.img[:4, :4], 255)
        self.check_boxes()

    def test_T15_five_pixels(self):
        np.fill_diagonal(self.img[:5, :5], 255)
        self.check_boxes([0, 0, 5, 5])

    def test_T16_threshold_30(self):
        self.img[4:8, 7:12] = 30
        self.check_boxes()

    def test_T17_threshold_31(self):
        self.img[4:8, 7:12] = 31
        self.check_boxes([7, 4, 12, 8])

    def test_T18_multiple(self):
        self.img[2:5, 8:10] = 255
        self.img[20:30, 50:60] = 255
        self.check_boxes([8, 2, 10, 5], [50, 20, 60, 30])

    def test_T19_border(self):
        self.img[-2:, -3:] = 255
        self.check_boxes([77, 46, 80, 48])

    def test_T20_json(self):
        self.img[1:4, 3:5] = 255
        boxes, _ = detect(self.ref, self.img, self.config)
        self.assertEqual(json.loads(json.dumps(boxes)), [
            {"bbox": [3, 1, 5, 4], "class_id": None, "confidence": None}
        ])

    def test_T21_stages(self):
        self.ref.fill(10)
        self.img.fill(10)
        self.img[0, :3] = [0, 40, 255]
        bgr = np.repeat(self.img[:, :, None], 3, axis=2)
        _, stages = detect(self.ref, bgr, self.config)
        diff = np.zeros_like(self.ref)
        diff[0, :3] = [10, 30, 245]
        mask = np.zeros_like(self.ref)
        mask[0, 2] = 255
        expected = {"reference_gray": self.ref, "test_gray": self.img,
                    "difference": diff, "binary": mask}
        self.assertEqual(set(stages), set(expected) | {"cleaned"})
        self.assertIsNone(stages["cleaned"])
        for key, image in expected.items():
            np.testing.assert_array_equal(stages[key], image, strict=True)

    def test_T22_deterministic(self):
        self.img[2:6, 2:6] = 255
        self.img[9:12, 30:35] = 120
        first, stages = detect(self.ref, self.img, self.config)
        second, repeated = detect(self.ref, self.img, self.config)
        self.assertEqual(first, second)
        for key in stages:
            np.testing.assert_array_equal(stages[key], repeated[key])

    def test_T23_inputs_unchanged(self):
        self.ref[1:8, :] = 175
        bgr = np.repeat(self.ref[:, :, None], 3, axis=2)
        bgr[3:6, 6:9] = 0
        originals = self.ref.copy(), bgr.copy()
        detect(self.ref, bgr, self.config)
        np.testing.assert_array_equal(self.ref, originals[0])
        np.testing.assert_array_equal(bgr, originals[1])

    def test_T24_invalid_input(self):
        with self.assertRaises(ValueError):
            detect(self.ref, self.img[:-1], self.config)

    def test_T25_config_overrides(self):
        np.fill_diagonal(self.img[:4, :4], 20)
        self.config.update(threshold=19, min_area=4, padding=2)
        self.check_boxes([0, 0, 6, 6])
        self.config["connectivity"] = 4
        self.check_boxes()

    def test_T26_invalid_config(self):
        for key, value in (("connectivity", 6), ("threshold", 256),
                           ("min_area", 0), ("padding", -1), ("gaussian_enabled", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                detect(self.ref, self.img, {**self.config, key: value})


if __name__ == "__main__":
    unittest.main()
