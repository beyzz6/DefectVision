import unittest

from src.evaluation.matching import Match, iou, match_boxes


class MatchingTests(unittest.TestCase):
    def test_half_open_iou_and_touching_edges(self):
        self.assertEqual(iou([0, 0, 1, 1], [0, 0, 1, 1]), 1)
        self.assertEqual(iou([0, 0, 1, 1], [1, 0, 2, 1]), 0)
        self.assertEqual(iou([0, 0, 2, 1], [1, 0, 3, 1]), 1 / 3)

    def test_threshold_equality_and_sensitivity(self):
        gt = [[0, 0, 100, 10]]
        at_half = [[0, 0, 50, 10]]
        at_033 = [[0, 0, 33, 10]]
        above_033 = [[0, 0, 34, 10]]
        self.assertEqual(match_boxes(gt, at_half), [Match(0, 0, 0.5)])
        self.assertEqual(match_boxes(gt, at_033, .33, inclusive=False), [])
        self.assertEqual(match_boxes(gt, above_033, .33, inclusive=False), [Match(0, 0, .34)])
        self.assertEqual(match_boxes(gt, above_033), [])

    def test_gt_and_prediction_indices_break_ties(self):
        box = [0, 0, 10, 10]
        self.assertEqual(match_boxes([box, box], [box]), [Match(0, 0, 1)])
        self.assertEqual(match_boxes([box], [box, box]), [Match(0, 0, 1)])
        self.assertEqual(match_boxes([box, box], [box, box]), [Match(0, 0, 1), Match(1, 1, 1)])

    def test_greedy_prefers_higher_iou_even_with_later_prediction_index(self):
        gt = [[0, 0, 10, 10], [1, 0, 11, 10]]
        pred = [[0, 0, 9, 10], [0, 0, 10, 10]]
        self.assertEqual(match_boxes(gt, pred), [Match(0, 1, 1), Match(1, 0, 8 / 11)])

    def test_rejects_invalid_boxes_even_when_other_side_is_empty(self):
        for shape in ([1, 1, 1, 2], [3, 1, 2, 2], [-1, 0, 1, 2],
                      [0, 0, float("nan"), 1], [0, 0, 1], [False, 0, 1, 1]):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                match_boxes([shape], [])
