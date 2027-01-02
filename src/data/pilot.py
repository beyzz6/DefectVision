"""Create a visual audit packet for 12 development samples."""

import csv

import cv2
import numpy as np

from .audit_final import CLASSES, DIMENSION, decode, digest, write_csv
from .export_yolo import decode_label, sample_stem, to_yolo_label

REVIEW_FIELDS = ("sample_id", "pair_ok", "gt_overlay_ok", "observation", "needs_review")
COLORS = ((30, 80, 255), (255, 200, 0), (35, 230, 35), (190, 45, 255), (20, 230, 240), (255, 110, 75))


def choose_pilot(assigned):
    selected, anchors = {}, {}
    for class_id in range(1, len(CLASSES) + 1):
        for target in ("small", "large"):
            split = "val" if target == "large" and class_id in (1, len(CLASSES)) else "train"
            candidates = []
            for sample, sample_split in assigned:
                if split != sample_split or sample.sample_id in selected:
                    continue
                for box in sample.boxes:
                    if box[4] == class_id:
                        area = (box[2] - box[0]) * (box[3] - box[1])
                        candidates.append((area, sample.sample_id, box, sample))
            candidates.sort(key=lambda item: item[:3])
            if not candidates:
                raise ValueError(f"Not enough {split} pilot candidates for class {class_id}")
            index = len(candidates) // 4 if target == "small" else len(candidates) * 3 // 4
            _, sample_id, box, sample = candidates[index]
            selected[sample_id] = (sample, split)
            anchors[sample_id] = {"class_id": class_id - 1, "bbox": list(box[:4])}
    return list(selected.values()), anchors


def overlay(image, boxes, anchor):
    result = image.copy()
    for box in boxes:
        x1, y1, x2, y2 = map(round, box["bbox"])
        color = COLORS[box["class_id"]]
        thickness = 2 if box["class_id"] == anchor["class_id"] and [x1, y1, x2, y2] == anchor["bbox"] else 1
        cv2.rectangle(result, (x1, y1), (x2 - 1, y2 - 1), color, thickness)
        cv2.putText(result, str(box["class_id"]), (min(x1, 630), max(y1 - 3, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return result


def caption(image, label):
    strip = np.full((34, DIMENSION, 3), 28, np.uint8)
    cv2.putText(strip, label, (9, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack((strip, image))


def prepare_pilot(root, output, assigned):
    pilot, anchors = choose_pilot(assigned)
    overlay_dir = output / "pilot_review_images"
    overlay_dir.mkdir(exist_ok=True)
    for sample, split in pilot:
        reference = decode((root / sample.reference_path).read_bytes(), cv2.IMREAD_COLOR)
        inspected = decode((root / sample.test_path).read_bytes(), cv2.IMREAD_COLOR)
        boxes = [{"bbox": b[:4], "class_id": b[4] - 1} for b in sample.boxes]
        decoded = [decode_label(to_yolo_label(b, DIMENSION, DIMENSION)[0], DIMENSION, DIMENSION)
                   for b in boxes]
        anchor = anchors[sample.sample_id]
        class_name = CLASSES[anchor["class_id"]]
        top = np.hstack((
            caption(reference, f"Reference | {sample.sample_id} ({split})"),
            caption(inspected, "Inspected | raw image"),
        ))
        bottom = np.hstack((
            caption(overlay(inspected, boxes, anchor), f"Raw GT | anchor: {class_name}"),
            caption(overlay(inspected, decoded, anchor), "YOLO label decoded to pixels"),
        ))
        target = overlay_dir / f"{sample_stem(sample.sample_id)}.png"
        target.write_bytes(cv2.imencode(".png", np.vstack((top, bottom)))[1].tobytes())
        anchor["overlay"] = target.relative_to(output).as_posix()

    write_csv(output / "pilot_review_template.csv", REVIEW_FIELDS,
              ({"sample_id": s.sample_id} for s, _ in pilot))
    return pilot, anchors


def review_status(output, cross_review, pilot):
    expected = {s.sample_id for s, _ in pilot}
    reports = {}
    for name, path in (("primary", output / "pilot_review.csv"), ("second", cross_review)):
        outcome = {"file": path.name, "status": "pending"}
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                valid_header = tuple(reader.fieldnames or ()) == REVIEW_FIELDS
                rows = list(reader) if valid_header else []
            outcome["sha256"] = digest(path)
            ids = {row["sample_id"] for row in rows}
            if not valid_header or len(rows) != len(ids) or ids != expected:
                outcome["status"] = "invalid_review_rows"
            else:
                unresolved = [row["sample_id"] for row in rows
                              if (row["pair_ok"] or "").strip().lower() != "true"
                              or (row["gt_overlay_ok"] or "").strip().lower() != "true"
                              or (row["needs_review"] or "").strip().lower() != "false"]
                outcome.update(status="pending" if unresolved else "passed", unresolved_ids=unresolved)
        reports[name] = outcome
    return {"status": "passed" if all(v["status"] == "passed" for v in reports.values()) else "pending",
            "reviews": reports}
