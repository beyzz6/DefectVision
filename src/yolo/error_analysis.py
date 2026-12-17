"""Describe stored detections using the common evaluator's primary protocol."""

from statistics import mean, median

import numpy as np

from src.evaluation.evaluate import CLASSES, THRESHOLDS
from src.evaluation.matching import match_boxes, validate_bbox

GROUPS = ("Küçük", "Orta", "Büyük")
REASONS = {"correct": "Doğru tespit", "fp": "Yanlış pozitif", "fn": "Kaçırılan kusur",
           "confusion": "Sınıf karışıklığı", "small": "Küçük kusur", "class": "Sınıf örneği"}


def area(box):
    x1, y1, x2, y2 = validate_bbox(box["bbox"])
    return (x2 - x1) * (y2 - y1)


def validation_limits(validation):
    values = [area(box) for row in validation.values() for box in row["boxes"]]
    if not values:
        raise ValueError("No validation GT for size analysis")
    return np.percentile(values, [33, 67], method="linear").tolist()


def _events(sid, gt, pred, limits):
    threshold, inclusive = THRESHOLDS[0]
    matches = match_boxes([b["bbox"] for b in gt], [b["bbox"] for b in pred],
                          threshold, inclusive=inclusive)
    hits = {m.gt_index: m for m in matches}
    used = {m.pred_index for m in matches}
    for i, box in enumerate(gt):
        hit = hits.get(i)
        j = hit.pred_index if hit else None
        label = box["class_id"]
        status = "fn" if not hit else "correct" if pred[j]["class_id"] == label else "confusion"
        size = area(box)
        group = GROUPS[sum(size > limit for limit in limits)]
        yield dict(sample_id=sid, gt_index=i, pred_index=j, status=status, gt_class=CLASSES[label],
                   pred_class=CLASSES[pred[j]["class_id"]] if hit else None,
                   area_px2=size, size_group=group, iou=hit.iou if hit else None)
    for j, box in enumerate(pred):
        if j not in used:
            yield dict(sample_id=sid, gt_index=None, pred_index=j, status="fp", gt_class=None,
                       pred_class=CLASSES[box["class_id"]], area_px2=None, size_group=None, iou=None)


def _summary(rows):
    sizes = [r["area_px2"] for r in rows]
    missed = [r["area_px2"] for r in rows if r["status"] == "fn"]
    tp = len(rows) - len(missed)
    return dict(n_gt=len(rows), tp=tp, fn=len(missed),
                class_mismatch=sum(r["status"] == "confusion" for r in rows),
                recall=tp / len(rows) if rows else None,
                mean_area_px2=mean(sizes) if sizes else None, median_area_px2=median(sizes) if sizes else None,
                mean_missed_area_px2=mean(missed) if missed else None,
                median_missed_area_px2=median(missed) if missed else None)


def analyze(gt, predictions, limits, summary):
    if gt.keys() != predictions.keys() or len(limits) != 2 or not 0 < limits[0] <= limits[1] < np.inf:
        raise ValueError("Invalid scope or size limits")
    events = [event for sid in sorted(gt) for event in
              _events(sid, gt[sid]["boxes"], predictions[sid]["boxes"], limits)]
    classes = [dict(class_name=c, **_summary([e for e in events if e["gt_class"] == c]),
                    fp_by_predicted_class=sum(e["status"] == "fp" and e["pred_class"] == c for e in events))
               for c in CLASSES]
    sizes = [dict(size_group=g, **_summary([e for e in events if e["size_group"] == g])) for g in GROUPS]
    totals = dict(tp=sum(r["tp"] for r in classes), fn=sum(r["fn"] for r in classes),
                  fp=sum(r["fp_by_predicted_class"] for r in classes))
    if any(summary[k] != v for k, v in totals.items()):
        raise ValueError("Matching differs from the common evaluator")
    return events, classes, sizes


def examples(events):
    by_image = {}
    for event in events:
        by_image.setdefault(event["sample_id"], []).append(event)
    chosen, covered = set(), set()
    for reason in ("confusion", "fn", "fp", "small", "correct", *CLASSES):
        if reason in covered:
            continue
        options = []
        for sid, rows in by_image.items():
            if reason == "correct" and any(r["status"] != "correct" for r in rows):
                continue
            candidates = [r for r in rows if r["status"] == reason or r["gt_class"] == reason
                          or (reason == "small" and r["size_group"] == GROUPS[0])]
            if candidates:
                focus = min(candidates, key=lambda r: r["area_px2"] or 0)
                options.append((sid in chosen, len(rows), sid, focus))
        ordered = sorted(options)
        if reason == "small":
            diverse = []
            for status in ("fn", "confusion", "correct"):
                for option in ordered:
                    if option[3]["status"] == status:
                        diverse.append(option)
                        break
            ordered = diverse + [item for item in ordered if item not in diverse]
        for _, _, sid, focus in ordered[:1 if reason in CLASSES else 3]:
            chosen.add(sid)
            covered.add(focus["gt_class"])
            yield ("class" if reason in CLASSES else reason), focus, by_image[sid]
