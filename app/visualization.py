"""DefectVision görüntü görselleştirme fonksiyonları.

Kişi 4 - Elif Nur Aydın
"""

import math

import cv2
import numpy as np


# RGB renk değerleri
GT_COLOR = (34, 197, 94)
CLASSICAL_COLOR = (239, 68, 68)
YOLO_COLOR = (59, 130, 246)


def validate_bbox(bbox, width, height):
    """Bounding box koordinatlarının geçerliliğini kontrol eder."""

    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False

    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in bbox
    ):
        return False

    x1, y1, x2, y2 = bbox

    return (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    )


def create_label(box, method, class_names=None):
    """Yönteme göre bounding box etiketi oluşturur."""

    class_names = class_names or {}
    class_id = box.get("class_id")
    class_label = class_names.get(class_id, f"Class {class_id}")

    if method == "gt":
        class_id = box.get("class_id")

        if class_id is not None:
            return f"GT | {class_label}"

        return "GT"

    if method == "classical":
        return "Klasik"

    if method == "yolo":
        label = "YOLO"

        class_id = box.get("class_id")
        confidence = box.get("confidence")

        if class_id is not None:
            label += f" | {class_label}"

        if (
            isinstance(confidence, (int, float))
            and math.isfinite(confidence)
            and 0 <= confidence <= 1
        ):
            label += f" | {confidence:.2f}"

        return label

    raise ValueError(f"Gecersiz yontem: {method}")


def draw_boxes(image, boxes, method, thickness=2, *, show_labels=True, class_names=None):
    """Bounding box kayıtlarını RGB görüntü üzerine çizer."""

    colors = {
        "gt": GT_COLOR,
        "classical": CLASSICAL_COLOR,
        "yolo": YOLO_COLOR,
    }

    if method not in colors:
        raise ValueError(f"Gecersiz yontem: {method}")

    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.size == 0
    ):
        raise ValueError("Gecerli bir uint8 RGB goruntu gerekli.")

    if not isinstance(thickness, int) or thickness < 1:
        raise ValueError("Cizgi kalinligi pozitif olmali.")

    output = image.copy()
    height, width = output.shape[:2]

    color = colors[method]

    for box in boxes:
        bbox = box.get("bbox")

        if not validate_bbox(bbox, width, height):
            raise ValueError(f"Gecersiz bounding box: {bbox}")

        x1, y1, x2, y2 = bbox

        x1 = math.floor(x1)
        y1 = math.floor(y1)
        x2 = math.ceil(x2) - 1
        y2 = math.ceil(y2) - 1

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            thickness,
        )

        if not show_labels:
            continue

        label = create_label(box, method, class_names)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            1,
        )

        label_x = max(0, min(x1, width - text_width - 4))
        label_y = max(text_height + 4, y1 - 4)
        label_y = min(label_y, height - 1)

        cv2.rectangle(
            output,
            (label_x, max(0, label_y - text_height - 4)),
            (
                min(width - 1, label_x + text_width + 4),
                min(height - 1, label_y + baseline),
            ),
            color,
            -1,
        )

        cv2.putText(
            output,
            label,
            (label_x + 2, label_y - 2),
            font,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return output


def draw_comparison(
    image,
    prediction_boxes,
    method,
    gt_boxes=None,
    show_gt=True,
    *,
    show_labels=True,
    show_classical_labels=False,
    class_names=None,
):
    """Model tahminlerini ve isteğe bağlı GT kutularını gösterir."""

    output = image.copy()

    if show_gt and gt_boxes is not None:
        output = draw_boxes(
            output,
            gt_boxes,
            method="gt",
            show_labels=show_labels,
            class_names=class_names,
        )

    output = draw_boxes(
        output,
        prediction_boxes,
        method=method,
        thickness=1 if method == "classical" else 2,
        show_labels=show_labels and (method != "classical" or show_classical_labels),
        class_names=class_names,
    )

    return output
