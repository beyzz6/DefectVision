import unittest

import numpy as np

from src.robustness.transforms import (
    shift_image,
    shift_bbox,
    adjust_brightness,
    is_bbox_inside_roi,
    clip_bbox_to_roi,
    is_sample_eligible,
    select_sample_ids,
    apply_condition,
)


class TestTransforms(unittest.TestCase):

    def setUp(self):
        self.image = np.full((640, 640), 200, dtype=np.uint8)

        self.boxes = [
            {
                "bbox": [100, 100, 120, 120],
                "class_id": 0
            }
        ]

    def test_shift_image(self):
        image = np.zeros((640, 640), dtype=np.uint8)
        image[100, 100] = 255

        result = shift_image(image)

        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result[103, 103], 255)
        self.assertEqual(result[100, 100], 0)
        self.assertEqual(result[0, 0], 0)

    def test_shift_bbox(self):
        result = shift_bbox([100, 100, 120, 120])

        self.assertEqual(result, [103, 103, 123, 123])

    def test_adjust_brightness(self):
        result = adjust_brightness(self.image)

        self.assertTrue(np.all(result == 160))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, self.image.shape)

    def test_brightness_clipping(self):
        result = adjust_brightness(self.image, 2.0)

        self.assertTrue(np.all(result == 255))

    def test_bbox_inside_roi(self):
        self.assertTrue(
            is_bbox_inside_roi([100, 100, 120, 120])
        )

        self.assertTrue(
            is_bbox_inside_roi([8, 8, 632, 632])
        )

        self.assertFalse(
            is_bbox_inside_roi([620, 620, 635, 635])
        )

        self.assertFalse(
            is_bbox_inside_roi([100, 100, 100, 120])
        )

    def test_clip_bbox_to_roi(self):
        self.assertEqual(
            clip_bbox_to_roi([100, 100, 120, 120]),
            [100, 100, 120, 120]
        )

        self.assertEqual(
            clip_bbox_to_roi([620, 620, 640, 640]),
            [620, 620, 632, 632]
        )

        self.assertIsNone(
            clip_bbox_to_roi([0, 0, 5, 5])
        )

        self.assertIsNone(
            clip_bbox_to_roi([100, 100, 100, 120])
        )

    def test_sample_eligible(self):
        self.assertTrue(
            is_sample_eligible(self.boxes)
        )

    def test_sample_not_eligible(self):
        boxes = [
            {"bbox": [100, 100, 120, 120]},
            {"bbox": [620, 620, 630, 630]}
        ]

        self.assertFalse(is_sample_eligible(boxes))

    def test_original_bbox_outside_roi(self):
        boxes = [{"bbox": [5, 5, 20, 20]}]

        self.assertFalse(is_sample_eligible(boxes))

    def test_select_sample_ids(self):
        ids = [f"pcb_{i}" for i in range(100)]

        first = select_sample_ids(ids)
        second = select_sample_ids(ids)

        self.assertEqual(len(first), 50)
        self.assertEqual(len(set(first)), 50)
        self.assertEqual(first, second)
        self.assertEqual(
            first,
            select_sample_ids(list(reversed(ids)))
        )

    def test_select_fewer_samples(self):
        ids = [f"pcb_{i}" for i in range(20)]

        self.assertEqual(len(select_sample_ids(ids)), 20)
        self.assertEqual(select_sample_ids([]), [])

    def test_clean_subset(self):
        image, boxes = apply_condition(
            self.image, self.boxes, "clean_subset"
        )

        np.testing.assert_array_equal(image, self.image)
        self.assertEqual(boxes, self.boxes)

    def test_shift3(self):
        image, boxes = apply_condition(
            self.image, self.boxes, "shift3"
        )

        self.assertEqual(
            boxes[0]["bbox"],
            [103, 103, 123, 123]
        )

        self.assertEqual(boxes[0]["class_id"], 0)
        self.assertEqual(image[0, 0], 0)
        self.assertEqual(image[103, 103], 200)

    def test_brightness80(self):
        image, boxes = apply_condition(
            self.image, self.boxes, "brightness80"
        )

        self.assertTrue(np.all(image == 160))
        self.assertEqual(boxes, self.boxes)

    def test_original_data_unchanged(self):
        image, boxes = apply_condition(
            self.image, self.boxes, "shift3"
        )

        self.assertTrue(np.all(self.image == 200))

        self.assertEqual(
            self.boxes[0]["bbox"],
            [100, 100, 120, 120]
        )

        image[100, 100] = 0
        boxes[0]["bbox"][0] = 999

        self.assertEqual(self.image[100, 100], 200)
        self.assertEqual(self.boxes[0]["bbox"][0], 100)

    def test_invalid_condition(self):
        with self.assertRaises(ValueError):
            apply_condition(
                self.image,
                self.boxes,
                "invalid_condition"
            )
class TestPredictionClipping(unittest.TestCase):

    def test_clip_prediction_boxes(self):
        from src.robustness.transforms import clip_prediction_boxes

        boxes = [
            {"bbox": [100, 100, 120, 120]},
            {"bbox": [0, 100, 20, 120]},
            {"bbox": [0, 0, 5, 5]}
        ]

        result, stats = clip_prediction_boxes(boxes)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["bbox"], [100, 100, 120, 120])
        self.assertEqual(result[1]["bbox"], [8, 100, 20, 120])
        self.assertEqual(stats["clipped_count"], 1)
        self.assertEqual(stats["removed_count"], 1)

    def test_preserve_prediction_metadata(self):
        from src.robustness.transforms import clip_prediction_boxes

        boxes = [
            {
                "bbox": [0, 100, 20, 120],
                "class_id": 2,
                "confidence": 0.95
            }
        ]

        result, _ = clip_prediction_boxes(boxes)

        self.assertEqual(result[0]["class_id"], 2)
        self.assertEqual(result[0]["confidence"], 0.95)
        self.assertEqual(boxes[0]["bbox"], [0, 100, 20, 120])

    def test_empty_predictions(self):
        from src.robustness.transforms import clip_prediction_boxes

        result, stats = clip_prediction_boxes([])

        self.assertEqual(result, [])
        self.assertEqual(stats["input_count"], 0)
        self.assertEqual(stats["output_count"], 0)
        self.assertEqual(stats["clipped_count"], 0)
        self.assertEqual(stats["removed_count"], 0)

if __name__ == "__main__":
    unittest.main()