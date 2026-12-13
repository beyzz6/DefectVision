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


_MORPH_OPS = {"opening": cv2.MORPH_OPEN, "closing": cv2.MORPH_CLOSE}


def _validate_config(config: dict) -> None:
    """K1, K2 ve K3 deneylerinin bileşen ayarlarını doğrula."""
    if not isinstance(config, dict):
        raise TypeError("config bir sözlük olmalıdır.")
    variant = config.get("variant")
    if variant not in ("K1", "K2", "K3"):
        raise ValueError("variant K1, K2 veya K3 olmalıdır.")
    if config.get("gaussian_enabled") is not (variant == "K2"):
        raise ValueError("Gauss filtresi yalnızca K2 için açık olmalıdır.")
    if config.get("morphology_enabled") is not (variant == "K3"):
        raise ValueError("Morfoloji yalnızca K3 için açık olmalıdır.")
    if config.get("grayscale") is not True:
        raise ValueError("Klasik yöntemler gri seviyede çalışır.")
    roi = config.get("roi")
    if roi is not None and (
        not isinstance(roi, (list, tuple)) or len(roi) != 4
        or any(type(v) is not int for v in roi)
        or not (0 <= roi[0] < roi[2] and 0 <= roi[1] < roi[3])
    ):
        raise ValueError("ROI [x1, y1, x2, y2] biçiminde pozitif alanlı tamsayı kutusu olmalıdır.")
    operation = config.get("morphology_operation")
    if variant == "K3":
        if not isinstance(operation, str) or operation not in _MORPH_OPS:
            raise ValueError("morphology_operation opening veya closing olmalıdır.")
    elif operation is not None:
        raise ValueError("K1 ve K2 için morphology_operation boş olmalıdır.")

    if variant in ("K2", "K3"):
        key = "gaussian_kernel" if variant == "K2" else "morphology_kernel"
        kernel = config.get(key)
        if (
            not isinstance(kernel, (list, tuple))
            or len(kernel) != 2
            or any(type(n) is not int or n < 3 or n % 2 == 0 for n in kernel)
        ):
            raise ValueError(f"{key} en az 3 olan iki tek tamsayı içermelidir.")
    if variant == "K2":
        sigma = config.get("gaussian_sigma")
        if type(sigma) not in (int, float) or not 0 <= sigma < float("inf"):
            raise ValueError("gaussian_sigma sonlu ve negatif olmayan bir sayı olmalıdır.")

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
    """Seçilen klasik yöntemle yarı açık xyxy kutuları ve ara görüntüleri üret."""
    boxes, stages, _ = detect_with_stats(reference, inspected, config)
    return boxes, stages


def _zero_outside(image, roi):
    x1, y1, x2, y2 = roi
    image[:y1] = 0
    image[y2:] = 0
    image[:, :x1] = 0
    image[:, x2:] = 0


def detect_with_stats(reference, inspected, config):
    """Batch kaydı için ROI kırpma sayısını aynı çıkarımda hesapla."""
    _validate_inputs(reference, inspected)
    _validate_config(config)
    height, width = reference.shape[:2]
    roi = config.get("roi")
    if roi is not None:
        x1, y1, x2, y2 = roi
        if x2 > width or y2 > height:
            raise ValueError(f"ROI görüntü sınırlarını aşıyor: {width}x{height}")
    reference_gray = _to_gray(reference)
    test_gray = _to_gray(inspected)
    # Ara görüntülerde filtre öncesi gri değerleri koru.
    ref_input, test_input = reference_gray, test_gray
    if config["gaussian_enabled"]:
        # PRD §8: ROI farktan sonra uygulanır. Komşu dış pikseller
        # Gauss filtresi nedeniyle ROI iç kenarını etkileyebilir.
        kernel = tuple(config["gaussian_kernel"])
        sigma = config["gaussian_sigma"]
        ref_input = cv2.GaussianBlur(reference_gray, kernel, sigma)
        test_input = cv2.GaussianBlur(test_gray, kernel, sigma)
    difference = cv2.absdiff(ref_input, test_input)
    if roi is not None:
        _zero_outside(difference, roi)
    _, binary = cv2.threshold(difference, config["threshold"], 255, cv2.THRESH_BINARY)

    cleaned = None
    if config["morphology_enabled"]:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, tuple(config["morphology_kernel"]))
        cleaned = cv2.morphologyEx(binary, _MORPH_OPS[config["morphology_operation"]], kernel)
        if roi is not None:
            _zero_outside(cleaned, roi)

    _, _, stats, _ = cv2.connectedComponentsWithStats(
        binary if cleaned is None else cleaned, connectivity=config["connectivity"]
    )
    n_clipped = 0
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
        if roi is not None:
            clipped = [max(x1, bbox[0]), max(y1, bbox[1]), min(x2, bbox[2]), min(y2, bbox[3])]
            if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
                continue
            # Yalnızca görüntüye sığdırılmış, padding dahil kutunun ROI ile
            # kesişiminde koordinatları değişen ve korunan tahminleri say.
            n_clipped += int(clipped != bbox)
            bbox = clipped
        boxes.append({"bbox": bbox, "class_id": None, "confidence": None})

    stages = {
        "reference_gray": reference_gray,
        "test_gray": test_gray,
        "difference": difference,
        "binary": binary,
        "cleaned": cleaned,
    }
    return boxes, stages, n_clipped
