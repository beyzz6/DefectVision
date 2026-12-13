import cv2
import numpy as np


def _validate_inputs(reference: np.ndarray, inspected: np.ndarray) -> None:
    """Aynı uzamsal boyuttaki uint8 gri veya BGR görüntü çiftini doğrula."""
    for name, image in (("reference", reference), ("inspected", inspected)):
        if image is None:
            raise ValueError(f"{name} görüntüsü eksik.")
        if not isinstance(image, np.ndarray):
            raise TypeError(f"{name} bir NumPy dizisi olmalıdır.")
        if image.size == 0:
            raise ValueError(f"{name} görüntüsü boş.")
        if image.dtype != np.uint8:
            raise TypeError(f"{name} veri tipi uint8 olmalıdır.")
        if image.ndim != 2 and not (image.ndim == 3 and image.shape[2] == 3):
            raise ValueError(f"{name} gri (H, W) veya BGR (H, W, 3) olmalıdır.")

    if reference.shape[:2] != inspected.shape[:2]:
        raise ValueError(
            f"Görüntü boyutları uyuşmuyor: reference={reference.shape[:2]}, "
            f"inspected={inspected.shape[:2]}."
        )


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Doğrulanmış görüntüyü gri seviyede döndür."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _validate_config(config: dict) -> None:
    """Temiz K1 akışında desteklenmeyen ayarları reddet."""
    if not isinstance(config, dict):
        raise TypeError("config bir sözlük olmalıdır.")
    if (config.get("variant") != "K1"
            or config.get("grayscale") is not True
            or config.get("gaussian_enabled") is not False
            or config.get("morphology_enabled") is not False
            or config.get("roi") is not None):
        raise ValueError("Yalnızca filtresiz, ROI içermeyen gri seviye K1 desteklenir.")

    for key in ("threshold", "min_area", "connectivity", "padding"):
        if type(config.get(key)) is not int:
            raise ValueError(f"{key} bir tamsayı olmalıdır.")
    if not 0 <= config["threshold"] <= 255:
        raise ValueError("threshold 0 ile 255 arasında olmalıdır.")
    if config["min_area"] < 1 or config["padding"] < 0:
        raise ValueError("min_area pozitif, padding sıfır veya pozitif olmalıdır.")
    if config["connectivity"] not in (4, 8):
        raise ValueError("connectivity 4 veya 8 olmalıdır.")


def detect(reference: np.ndarray, inspected: np.ndarray, config: dict) -> tuple[list, dict]:
    """K1 ile sınıftan bağımsız yarı açık xyxy kutuları ve ara görüntüleri üret."""
    _validate_inputs(reference, inspected)
    _validate_config(config)
    reference_gray = _to_gray(reference)
    test_gray = _to_gray(inspected)
    difference = cv2.absdiff(reference_gray, test_gray)
    _, binary = cv2.threshold(difference, config["threshold"], 255, cv2.THRESH_BINARY)

    _, _, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=config["connectivity"]
    )
    height, width = binary.shape
    padding = config["padding"]
    boxes = []
    # İlk satır arka plan. Alan, kutunun değil bileşenin piksel sayısıdır.
    for x, y, w, h, area in stats[1:].tolist():
        if area < config["min_area"]:
            continue
        bbox = [
            max(0, x - padding),
            max(0, y - padding),
            min(width, x + w + padding),
            min(height, y + h + padding),
        ]
        boxes.append({"bbox": bbox, "class_id": None, "confidence": None})

    stages = {
        "reference_gray": reference_gray,
        "test_gray": test_gray,
        "difference": difference,
        "binary": binary,
        "cleaned": None,
    }
    return boxes, stages
