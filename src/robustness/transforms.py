import random

import cv2
import numpy as np
def shift_image(image: np.ndarray, dx: int = 3, dy: int = 3) -> np.ndarray:
    """Görüntüyü belirtilen piksel miktarı kadar kaydırır."""

    height, width = image.shape[:2]

    matrix = np.float32([
        [1, 0, dx],
        [0, 1, dy]
    ])

    shifted_image = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return shifted_image
def shift_bbox(
    bbox: list[float],
    dx: int = 3,
    dy: int = 3
) -> list[float]:
    """Kusur kutusunun koordinatlarını kaydırır."""

    x1, y1, x2, y2 = bbox

    return [
        x1 + dx,
        y1 + dy,
        x2 + dx,
        y2 + dy
    ]
def adjust_brightness(
    image: np.ndarray,
    factor: float = 0.8
) -> np.ndarray:
    """Görüntünün piksel değerlerini belirtilen katsayıyla değiştirir."""

    adjusted = image.astype(np.float32) * factor
    adjusted = np.round(adjusted)
    adjusted = np.clip(adjusted, 0, 255)

    return adjusted.astype(np.uint8)
def is_bbox_inside_roi(
    bbox: list[float],
    roi: tuple[int, int, int, int] = (8, 8, 632, 632)
) -> bool:
    """Kusur kutusunun tamamen ROI içinde olup olmadığını kontrol eder."""

    x1, y1, x2, y2 = bbox
    rx1, ry1, rx2, ry2 = roi

    return (
        rx1 <= x1 < x2 <= rx2
        and ry1 <= y1 < y2 <= ry2
    )
def clip_bbox_to_roi(
    bbox: list[float],
    roi: tuple[int, int, int, int] = (8, 8, 632, 632)
) -> list[float] | None:
    """Tahmin kutusunu ROI sınırlarına göre kırpar."""

    x1, y1, x2, y2 = bbox
    rx1, ry1, rx2, ry2 = roi

    clipped_x1 = max(x1, rx1)
    clipped_y1 = max(y1, ry1)
    clipped_x2 = min(x2, rx2)
    clipped_y2 = min(y2, ry2)

    if clipped_x1 >= clipped_x2 or clipped_y1 >= clipped_y2:
        return None

    return [
        clipped_x1,
        clipped_y1,
        clipped_x2,
        clipped_y2
    ]
def is_sample_eligible(
    boxes: list[dict],
    dx: int = 3,
    dy: int = 3,
    roi: tuple[int, int, int, int] = (8, 8, 632, 632)
) -> bool:
    """PCB örneğinin dayanıklılık deneyine uygunluğunu kontrol eder."""

    for box in boxes:
        bbox = box["bbox"]

        if not is_bbox_inside_roi(bbox, roi):
            return False

        shifted_bbox = shift_bbox(bbox, dx, dy)

        if not is_bbox_inside_roi(shifted_bbox, roi):
            return False

    return True
def select_sample_ids(
    eligible_ids: list[str],
    limit: int = 50,
    seed: int = 42
) -> list[str]:
    """Uygun örneklerden tekrarlanabilir bir alt küme seçer."""

    sample_ids = sorted(set(eligible_ids))

    rng = random.Random(seed)

    selected_ids = rng.sample(
        sample_ids,
        min(limit, len(sample_ids))
    )

    return sorted(selected_ids)
def apply_condition(
    image: np.ndarray,
    boxes: list[dict],
    condition: str,
    dx: int = 3,
    dy: int = 3,
    brightness_factor: float = 0.8
) -> tuple[np.ndarray, list[dict]]:
    """Belirtilen deney koşulunu görüntüye ve GT kutularına uygular."""

    transformed_image = image.copy()

    transformed_boxes = [
        {**box, "bbox": list(box["bbox"])}
        for box in boxes
    ]

    if condition == "clean_subset":
        pass

    elif condition == "shift3":
        transformed_image = shift_image(image, dx, dy)

        for box in transformed_boxes:
            box["bbox"] = shift_bbox(box["bbox"], dx, dy)

    elif condition == "brightness80":
        transformed_image = adjust_brightness(
            image, brightness_factor
        )

    else:
        raise ValueError(f"Gecersiz deney kosulu: {condition}")

    return transformed_image, transformed_boxes
def clip_prediction_boxes(
    boxes: list[dict],
    roi: tuple[int, int, int, int] = (8, 8, 632, 632)
) -> tuple[list[dict], dict]:
    """Tahmin kutularını ROI sınırlarına göre düzenler."""

    clipped_boxes = []
    clipped_count = 0
    removed_count = 0

    for box in boxes:
        original_bbox = list(box["bbox"])
        clipped_bbox = clip_bbox_to_roi(original_bbox, roi)

        if clipped_bbox is None:
            removed_count += 1
            continue

        if clipped_bbox != original_bbox:
            clipped_count += 1

        clipped_boxes.append({
            **box,
            "bbox": clipped_bbox
        })

    statistics = {
        "input_count": len(boxes),
        "output_count": len(clipped_boxes),
        "clipped_count": clipped_count,
        "removed_count": removed_count
    }

    return clipped_boxes, statistics