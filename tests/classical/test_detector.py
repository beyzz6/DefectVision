import json
import unittest
from types import MappingProxyType
from unittest.mock import patch

import cv2
import numpy as np

from src.classical.detector import _to_gray, _validate_inputs, detect


# Deney ayarları değişse de her test aynı başlangıç değerlerinden türetilir.
TEST_CONFIG = MappingProxyType({
    "variant": "K1",
    "threshold": 30,
    "min_area": 5,
    "connectivity": 8,
    "padding": 0,
    "grayscale": True,
    "gaussian_enabled": False,
    "gaussian_kernel": (3, 3),
    "gaussian_sigma": 0,
    "morphology_enabled": False,
    "morphology_operation": None,
    "morphology_kernel": (3, 3),
    "roi": None,
})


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
        self.config = dict(TEST_CONFIG)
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


class TestK2(unittest.TestCase):
    def setUp(self):
        self.k1 = dict(TEST_CONFIG)
        self.k2 = dict(self.k1, variant="K2", gaussian_enabled=True)
        self.ref = np.zeros((48, 80), np.uint8)
        self.ref[9:15, 3:70] = 255
        self.img = self.ref.copy()
        self.img[9:15, 21:29] = 0

    def test_T27_identical(self):
        boxes, stages = detect(self.ref, self.ref.copy(), self.k2)
        self.assertEqual(boxes, [])
        self.assertFalse(stages["difference"].any())

    def test_T28_broken_trace(self):
        boxes, _ = detect(self.ref, self.img, self.k2)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["bbox"], [20, 8, 30, 16])

    def test_T29_extra_trace(self):
        extra = self.ref.copy()
        extra[15:35, 40:45] = 255
        boxes, _ = detect(self.ref, extra, self.k2)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["bbox"], [39, 14, 46, 36])

    def test_T30_same_filter(self):
        bgr = np.repeat(self.ref[:, :, None], 3, axis=2)
        with patch.object(cv2, "GaussianBlur", wraps=cv2.GaussianBlur) as blur:
            detect(bgr, self.img, self.k2)
        self.assertEqual(blur.call_count, 2)
        for call, gray in zip(blur.call_args_list, (self.ref, self.img)):
            np.testing.assert_array_equal(call.args[0], gray)
            self.assertEqual(call.args[1:], ((3, 3), 0))

    def test_T31_k1_no_blur(self):
        with patch.object(cv2, "GaussianBlur") as blur:
            _, stages = detect(self.ref, self.img, self.k1)
        blur.assert_not_called()
        np.testing.assert_array_equal(stages["difference"], cv2.absdiff(self.ref, self.img))

    def test_T32_no_morphology(self):
        with patch.object(cv2, "morphologyEx") as morph, patch.object(cv2, "erode") as erode, \
                patch.object(cv2, "dilate") as dilate:
            _, stages = detect(self.ref, self.img, self.k2)
        for operation in (morph, erode, dilate):
            operation.assert_not_called()
        self.assertIsNone(stages["cleaned"])
        with self.assertRaises(ValueError):
            detect(self.ref, self.img, dict(self.k2, morphology_enabled=True))

    def test_T33_difference_after_blur(self):
        # Karşıt yönlü komşu farklar, işlemlerin sırasını ayırt eder.
        self.img[15:17, 21:29] = 255
        for size, sigma in ((3, 0), (5, 1.2)):
            with self.subTest(size=size):
                cfg = dict(self.k2, gaussian_kernel=[size, size], gaussian_sigma=sigma)
                _, stages = detect(self.ref, self.img, cfg)
                a = cv2.GaussianBlur(self.ref, (size, size), sigma)
                b = cv2.GaussianBlur(self.img, (size, size), sigma)
                np.testing.assert_array_equal(stages["difference"], cv2.absdiff(a, b))

    def test_T34_invalid_gaussian(self):
        for kernel in (None, 3, [], [3], [3, 3, 3], [0, 3], [-3, 3],
                       [3, 2], [1, 1], [3.0, 3], [3, "3"]):
            with self.subTest(kernel=kernel), self.assertRaisesRegex(ValueError, "gaussian_kernel"):
                detect(self.ref, self.img, dict(self.k2, gaussian_kernel=kernel))
        for sigma in (-1, None, float("nan"), float("inf")):
            with self.subTest(sigma=sigma), self.assertRaisesRegex(ValueError, "gaussian_sigma"):
                detect(self.ref, self.img, dict(self.k2, gaussian_sigma=sigma))

    def test_T35_unchanged(self):
        originals = self.ref.copy(), self.img.copy()
        detect(self.ref, self.img, self.k2)
        np.testing.assert_array_equal(self.ref, originals[0])
        np.testing.assert_array_equal(self.img, originals[1])

    def test_T36_deterministic_contract(self):
        boxes, stages = detect(self.ref, self.img, self.k2)
        repeated, again = detect(self.ref, self.img, self.k2)
        self.assertEqual(boxes, repeated)
        self.assertEqual(json.loads(json.dumps(boxes)), [
            {"bbox": [20, 8, 30, 16], "class_id": None, "confidence": None}
        ])
        self.assertEqual(set(stages), {
            "reference_gray", "test_gray", "difference", "binary", "cleaned"
        })
        self.assertIsNone(stages["cleaned"])
        np.testing.assert_array_equal(stages["reference_gray"], self.ref)
        np.testing.assert_array_equal(stages["test_gray"], self.img)
        mask = np.where(stages["difference"] > 30, 255, 0).astype(np.uint8)
        np.testing.assert_array_equal(stages["binary"], mask, strict=True)
        for key in stages:
            np.testing.assert_array_equal(stages[key], again[key])


class TestK3(unittest.TestCase):
    def setUp(self):
        self.k1 = dict(TEST_CONFIG)
        self.k2 = dict(self.k1, variant="K2", gaussian_enabled=True)
        self.opening = dict(self.k1, variant="K3", morphology_enabled=True,
                            morphology_operation="opening")
        self.closing = dict(self.opening, morphology_operation="closing")
        self.ref = np.zeros((40, 60), np.uint8)
        self.img = self.ref.copy()
        self.img[10:15, 20:25] = 255

    def test_T37_identical(self):
        for cfg in (self.opening, self.closing):
            boxes, stages = detect(self.img, self.img.copy(), cfg)
            self.assertEqual(boxes, [])
            self.assertFalse(stages["cleaned"].any())

    def test_T38_isolated_noise(self):
        expected = self.img.copy()
        self.img[4, 6] = 255
        _, stages = detect(self.ref, self.img, self.opening)
        np.testing.assert_array_equal(stages["binary"], self.img)
        np.testing.assert_array_equal(stages["cleaned"], expected)

    def test_T39_thin_defect(self):
        self.img.fill(0)
        self.img[6, 5:10] = 255
        self.assertEqual(len(detect(self.ref, self.img, self.k1)[0]), 1)
        boxes, stages = detect(self.ref, self.img, self.opening)
        self.assertEqual(boxes, [])
        self.assertFalse(stages["cleaned"].any())

    def test_T40_fill_hole(self):
        expected = self.img.copy()
        self.img[12, 22] = 0
        _, stages = detect(self.ref, self.img, self.closing)
        self.assertEqual(stages["binary"][12, 22], 0)
        np.testing.assert_array_equal(stages["cleaned"], expected)

    def test_T41_merge_neighbors(self):
        self.img[10:15, 26:31] = 255
        self.assertEqual(len(detect(self.ref, self.img, self.k1)[0]), 2)
        boxes, stages = detect(self.ref, self.img, self.closing)
        self.assertEqual([b["bbox"] for b in boxes], [[20, 10, 31, 15]])
        self.assertEqual(np.count_nonzero(stages["cleaned"]), 55)

    def test_T42_threshold_first(self):
        self.img[4, 4:6] = [30, 31]
        expected = np.where(self.img > 30, 255, 0).astype(np.uint8)
        with patch.object(cv2, "morphologyEx", wraps=cv2.morphologyEx) as morph:
            detect(self.ref, self.img, self.opening)
        morph.assert_called_once()
        mask, operation, kernel = morph.call_args.args
        np.testing.assert_array_equal(mask, expected)
        self.assertEqual(operation, cv2.MORPH_OPEN)
        np.testing.assert_array_equal(kernel, np.ones((3, 3), np.uint8))

    def test_T43_no_gaussian(self):
        with patch.object(cv2, "GaussianBlur") as blur:
            for cfg in (self.opening, self.closing):
                detect(self.ref, self.img, cfg)
        blur.assert_not_called()

    def test_T44_components_use_cleaned(self):
        self.img[4, 4:10] = 255
        with patch.object(cv2, "connectedComponentsWithStats",
                          wraps=cv2.connectedComponentsWithStats) as components:
            boxes, stages = detect(self.ref, self.img, self.opening)
        components.assert_called_once()
        self.assertIs(components.call_args.args[0], stages["cleaned"])
        self.assertEqual([b["bbox"] for b in boxes], [[20, 10, 25, 15]])

    def test_T45_invalid_config(self):
        for kernel in (None, 3, [], [3], [3, 3, 3], [1, 1], [0, 3], [-3, 3],
                       [3, 2], [3.0, 3], [True, 3], ["3", 3]):
            with self.subTest(kernel=kernel), self.assertRaisesRegex(ValueError, "morphology_kernel"):
                detect(self.ref, self.img, dict(self.opening, morphology_kernel=kernel))
        for op in (None, "erode", ["opening", "closing"], "both"):
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, "morphology_operation"):
                detect(self.ref, self.img, dict(self.opening, morphology_operation=op))
        for cfg in (dict(self.opening, gaussian_enabled=True),
                    dict(self.closing, morphology_enabled=False),
                    dict(self.k1, morphology_operation="opening"),
                    dict(self.k2, morphology_enabled=True)):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                detect(self.ref, self.img, cfg)

    def test_T46_no_morphology_for_k1_k2(self):
        with patch.object(cv2, "morphologyEx") as morph:
            for cfg in (self.k1, self.k2):
                _, stages = detect(self.ref, self.img, cfg)
                self.assertIsNone(stages["cleaned"])
        morph.assert_not_called()

    def test_T47_unchanged(self):
        self.img[12, 22] = 0
        self.img[4, 6] = 255
        originals = self.ref.copy(), self.img.copy()
        for cfg in (self.opening, self.closing):
            detect(self.ref, self.img, cfg)
            np.testing.assert_array_equal(self.ref, originals[0])
            np.testing.assert_array_equal(self.img, originals[1])

    def test_T48_contract(self):
        for cfg in (self.opening, self.closing):
            boxes, stages = detect(self.ref, self.img, cfg)
            again, repeated = detect(self.ref, self.img, cfg)
            self.assertEqual(boxes, again)
            self.assertEqual(json.loads(json.dumps(boxes)), [
                {"bbox": [20, 10, 25, 15], "class_id": None, "confidence": None}
            ])
            self.assertEqual(set(stages), {
                "reference_gray", "test_gray", "difference", "binary", "cleaned"
            })
            for key, image in stages.items():
                self.assertEqual(image.dtype, np.uint8)
                self.assertEqual(image.shape, self.ref.shape)
                np.testing.assert_array_equal(image, repeated[key])


class TestROI(unittest.TestCase):
    def setUp(self):
        self.ref = np.zeros((40, 60), np.uint8)
        self.img = self.ref.copy()
        self.cfg = dict(TEST_CONFIG, roi=[8, 6, 50, 32])
        self.variants = [
            self.cfg, dict(self.cfg, variant="K2", gaussian_enabled=True),
            *(dict(self.cfg, variant="K3", morphology_enabled=True, morphology_operation=op)
              for op in ("opening", "closing")),
        ]

    def test_null_preserves_clean(self):
        self.img[1:6, 2:8] = 255
        for cfg in self.variants:
            clean = dict(cfg, roi=None)
            boxes, stages = detect(self.ref, self.img, clean)
            self.assertTrue(boxes)
            del clean["roi"]
            other, images = detect(self.ref, self.img, clean)
            self.assertEqual(boxes, other)
            self.assertEqual(set(stages), {"reference_gray", "test_gray", "difference", "binary", "cleaned"})
            for key in stages:
                np.testing.assert_array_equal(stages[key], images[key])

    def test_outside_adjacent(self):
        self.img[10:24, :8] = 255
        for cfg in self.variants:
            boxes, stages = detect(self.ref, self.img, cfg)
            self.assertFalse(stages["difference"][:, :8].any())
            self.assertFalse(stages["binary"][:, :8].any())
            if cfg["variant"] == "K2":
                # Tam görüntüde 3x3 Gauss, ilk iç sütuna fark taşır.
                self.assertEqual([b["bbox"] for b in boxes], [[8, 10, 9, 24]])
                self.assertEqual(stages["difference"][15, 8], 64)
                self.assertFalse(stages["difference"][:, 9:].any())
            else:
                self.assertEqual(boxes, [])
                self.assertFalse(stages["difference"].any())

    def test_inside_all_variants(self):
        self.img[12:20, 21:30] = 255
        for cfg in self.variants:
            boxes, stages = detect(self.ref, self.img, cfg)
            expected = [20, 11, 31, 21] if cfg["variant"] == "K2" else [21, 12, 30, 20]
            self.assertEqual([b["bbox"] for b in boxes], [expected])
            self.assertEqual(stages["binary"].shape, (40, 60))

    def test_common_roi_crossing(self):
        ref = np.zeros((640, 640), np.uint8)
        img = ref.copy()
        img[628:636, 626:638] = 255
        boxes, stages = detect(ref, img, dict(self.cfg, roi=[8, 8, 632, 632]))
        self.assertEqual(boxes[0]["bbox"], [626, 628, 632, 632])
        self.assertEqual(np.count_nonzero(stages["binary"]), 24)

    def test_padding_clipped(self):
        self.img[7:12, 9:14] = 255
        boxes, _ = detect(self.ref, self.img, dict(self.cfg, padding=4))
        self.assertEqual(boxes[0]["bbox"], [8, 6, 18, 16])

    def test_masks_after_morphology(self):
        self.img.fill(255)
        outside = np.ones_like(self.img, dtype=bool)
        outside[6:32, 8:50] = False
        for cfg in self.variants[2:]:
            _, stages = detect(self.ref, self.img, cfg)
            for key in ("difference", "binary", "cleaned"):
                self.assertFalse(stages[key][outside].any())
                self.assertTrue(stages[key][~outside].all())

    def test_invalid_roi(self):
        for roi in ([], "invalid", [0, 0, 1], [0, 0, 1, 1, 2], [0, 0, 61, 40],
                    [0, 0, 60, 41], [-1, 0, 5, 5], [0, -1, 5, 5], [3, 2, 3, 4],
                    [1, 4, 3, 2], [True, 2, 5, 5], [0, 0, 2.5, 4]):
            with self.subTest(roi=roi), self.assertRaisesRegex(ValueError, "ROI"):
                detect(self.ref, self.img, dict(self.cfg, roi=roi))

    def test_originals_preserved(self):
        self.ref[:10] = 150
        self.img[:, :12] = 255
        originals = self.ref.copy(), self.img.copy()
        for cfg in self.variants:
            _, stages = detect(self.ref, self.img, cfg)
            for original, image, key in zip(originals, (self.ref, self.img),
                                            ("reference_gray", "test_gray")):
                np.testing.assert_array_equal(image, original)
                np.testing.assert_array_equal(stages[key], original)


class TestCandidateIntegration(unittest.TestCase):
    def setUp(self):
        self.ref = np.zeros((20, 24), dtype=np.uint8)
        self.img = self.ref.copy()
        self.k3 = dict(TEST_CONFIG, variant="K3", morphology_enabled=True,
                       morphology_operation="closing_opening")

    def test_missing_and_null_max_area_are_equivalent(self):
        self.img[4:14, 2:20] = 255
        k2 = dict(TEST_CONFIG, variant="K2", gaussian_enabled=True)
        for cfg in (TEST_CONFIG, k2, dict(self.k3, morphology_operation="closing"),
                    dict(self.k3, morphology_operation="opening")):
            with self.subTest(variant=cfg["variant"], op=cfg["morphology_operation"]):
                original, stages = detect(self.ref, self.img, dict(cfg))
                current, actual = detect(self.ref, self.img, dict(cfg, max_area=None))
                self.assertTrue(original)
                self.assertEqual(original, current)
                for key in stages:
                    np.testing.assert_array_equal(stages[key], actual[key])

    def test_max_area_validation(self):
        for value in (True, False, 0, -1, 4, 5.0, "5"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_area"):
                detect(self.ref, self.img, dict(TEST_CONFIG, max_area=value))

    def test_inclusive_area_limits(self):
        for i, area in enumerate((4, 5, 6, 7)):
            self.img[2 + 3*i, 1:1+area] = 255
        boxes, _ = detect(self.ref, self.img, dict(TEST_CONFIG, max_area=6))
        self.assertEqual([b["bbox"] for b in boxes], [[1, 5, 6, 6], [1, 8, 7, 9]])

    def test_exact_component_area_before_padding_and_image_clip(self):
        self.img[15:, 19:] = np.eye(5, dtype=np.uint8) * 255
        cfg = dict(TEST_CONFIG, max_area=5, padding=3)
        boxes, _ = detect(self.ref, self.img, cfg)
        self.assertEqual([b["bbox"] for b in boxes], [[16, 12, 24, 20]])

    def test_closing_then_opening_preserves_binary(self):
        self.img[5:10, 4:6] = 255
        self.img[5:10, 7:9] = 255
        self.img[15, 15] = 255
        boxes, stages = detect(self.ref, self.img, self.k3)
        expected = self.ref.copy()
        expected[5:10, 4:9] = 255
        np.testing.assert_array_equal(stages["binary"], self.img)
        np.testing.assert_array_equal(stages["cleaned"], expected)
        self.assertEqual([b["bbox"] for b in boxes], [[4, 5, 9, 10]])

    def test_max_area_after_closing_opening(self):
        self.img[5:10, 4:9] = 255
        self.img[7, 6] = 0
        boxes, stages = detect(self.ref, self.img, dict(self.k3, max_area=24))
        self.assertEqual(cv2.countNonZero(stages["cleaned"]), 25)
        self.assertEqual(boxes, [])

    def test_roi_mask_and_padded_box_for_sequence(self):
        self.img[:7, :8] = 255
        self.img[14:, 18:] = 255
        cfg = dict(self.k3, roi=[1, 1, 16, 13], padding=12, morphology_kernel=[5, 5])
        boxes, stages = detect(self.ref, self.img, cfg)
        self.assertEqual([b["bbox"] for b in boxes], [[1, 1, 16, 13]])
        for key in ("difference", "binary", "cleaned"):
            mask = stages[key].copy()
            mask[1:13, 1:16] = 0
            self.assertFalse(mask.any())

    def test_sequence_only_for_k3(self):
        for cfg in (dict(TEST_CONFIG), dict(TEST_CONFIG, variant="K2", gaussian_enabled=True)):
            with self.assertRaises(ValueError):
                detect(self.ref, self.img, dict(cfg, morphology_operation="closing_opening"))


class TestTeamOptions(unittest.TestCase):
    def setUp(self):
        self.ref = np.zeros((64, 80), dtype=np.uint8)
        self.img = self.ref.copy()

    def boxes(self, **options):
        result, _ = detect(self.ref, self.img, dict(TEST_CONFIG, **options))
        return [b["bbox"] for b in result]

    def test_local_tolerance_rejects_one_pixel_edge_motion(self):
        self.ref[:, 20:] = 255
        self.img[:, 21:] = 255
        self.assertEqual(self.boxes(), [[20, 0, 21, 64]])
        self.assertEqual(self.boxes(difference_mode="tolerant_3x3"), [])
        self.img[10:14, 5:9] = 255
        self.assertEqual(self.boxes(difference_mode="tolerant_3x3"), [[5, 10, 9, 14]])

    def test_symmetric_tolerance_detects_missing_thin_trace(self):
        self.ref[10:30, 15] = 255
        self.assertEqual(self.boxes(difference_mode="tolerant_3x3"), [])
        self.assertEqual(self.boxes(difference_mode="symmetric_3x3"), [[15, 10, 16, 30]])

    def test_merge_gap_is_inclusive_and_before_padding(self):
        for x in (10, 16, 22, 29):
            self.img[12:15, x:x+3] = 255
        self.assertEqual(self.boxes(merge_gap=3, padding=2, max_area=9),
                         [[8, 10, 27, 17], [27, 10, 34, 17]])

    def test_geometry_uses_padded_dimensions(self):
        self.img[20:24, 20:32] = 255
        self.assertEqual(self.boxes(padding=2, max_padded_aspect=2, max_padded_side=16),
                         [[18, 18, 34, 26]])
        self.assertEqual(self.boxes(padding=2, max_padded_aspect=1.99), [])
        self.assertEqual(self.boxes(padding=2, max_padded_side=15), [])

    def test_dynamic_padding_and_roi(self):
        self.img[20:30, 20:40] = 255
        self.assertEqual(self.boxes(dynamic_padding=True), [[10, 10, 50, 40]])
        self.assertEqual(self.boxes(dynamic_padding=True, roi=[15, 15, 45, 35]),
                         [[15, 15, 45, 35]])

    def test_invalid_options(self):
        for key, value in (("dynamic_padding", 1), ("merge_gap", -1), ("merge_gap", True),
                           ("max_padded_side", 0), ("max_padded_aspect", float("nan")),
                           ("max_padded_aspect", 0.9), ("difference_mode", "unknown")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.boxes(**{key: value})


if __name__ == "__main__":
    unittest.main()
