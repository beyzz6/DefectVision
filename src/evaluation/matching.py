"""Class-agnostic, deterministic matching of half-open xyxy boxes."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Match:
    gt_index: int
    pred_index: int
    iou: float


def validate_bbox(bbox, width=None, height=None):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox must have four xyxy coordinates")
    if any(type(n) not in (int, float) or not isfinite(n) for n in bbox):
        raise ValueError("bbox coordinates must be finite numbers")
    x1, y1, x2, y2 = bbox
    if not (0 <= x1 < x2 and 0 <= y1 < y2):
        raise ValueError("bbox must have positive area and nonnegative coordinates")
    if (width is not None and x2 > width) or (height is not None and y2 > height):
        raise ValueError("bbox extends outside the image")
    return tuple(bbox)


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    overlap_w = min(ax2, bx2) - max(ax1, bx1)
    overlap_h = min(ay2, by2) - max(ay1, by1)
    if overlap_w <= 0 or overlap_h <= 0:
        return 0.0
    intersection = overlap_w * overlap_h
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union


def iou(a, b):
    return _iou(validate_bbox(a), validate_bbox(b))


def match_boxes(gt_boxes, pred_boxes, threshold=0.50, *, inclusive=True):
    if not 0 <= threshold <= 1:
        raise ValueError("IoU threshold must be in [0, 1]")
    ground_truth = [validate_bbox(box) for box in gt_boxes]
    predictions = [validate_bbox(box) for box in pred_boxes]
    candidates = []
    for gt_index, gt in enumerate(ground_truth):
        for pred_index, pred in enumerate(predictions):
            overlap = _iou(gt, pred)
            if overlap > threshold or (inclusive and overlap == threshold):
                candidates.append(Match(gt_index, pred_index, overlap))

    used_gt, used_pred, matches = set(), set(), []
    for pair in sorted(candidates, key=lambda m: (-m.iou, m.gt_index, m.pred_index)):
        if pair.gt_index not in used_gt and pair.pred_index not in used_pred:
            matches.append(pair)
            used_gt.add(pair.gt_index)
            used_pred.add(pair.pred_index)
    return matches
