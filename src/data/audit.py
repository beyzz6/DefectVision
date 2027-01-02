"""DeepPCB dosya, görüntü boyutu ve etiket ön denetimi."""

import json
from collections import Counter
from pathlib import Path

import cv2


def inspect_sample(root, line):
    fields = line.split()
    if len(fields) != 2:
        raise ValueError("Liste satırı tam iki yol içermeli")

    image_base, annotation_path = fields
    base = root / image_base

    for suffix in ("_temp.jpg", "_test.jpg"):
        image_path = base.with_name(base.stem + suffix)
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise ValueError(f"Görüntü okunamadı: {image_path}")
        if image.shape != (640, 640):
            raise ValueError(
                f"Beklenmeyen boyut: {image_path}: {image.shape}"
            )

    return Counter(box[4] for box in read_boxes(root / annotation_path))


def read_boxes(annotation_path, width=640, height=640):
    """Read DeepPCB xyxy coordinates with their original 1-based class IDs."""
    rows = annotation_path.read_text(encoding="utf-8-sig").splitlines()

    if not rows:
        raise ValueError(f"Boş etiket; inceleme gerekli: {annotation_path}")

    boxes = []
    for row_number, row in enumerate(rows, 1):
        values = row.replace(",", " ").split()
        if len(values) != 5:
            raise ValueError(f"Etiket satırı {row_number}: beş alan gerekli")

        x1, y1, x2, y2, class_id = map(int, values)

        if class_id not in range(1, 7):
            raise ValueError(
                f"Etiket satırı {row_number}: geçersiz sınıf {class_id}"
            )
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(
                f"Etiket satırı {row_number}: geçersiz kutu {values}"
            )
        boxes.append((x1, y1, x2, y2, class_id))

    return boxes


def main():
    root = Path("data/raw/PCBData")
    report = {
        "audit_stage": "initial_structure",
        "full_audit_complete": False,
        "splits": {},
        "errors": [],
    }

    for split, expected in (("trainval", 1000), ("test", 500)):
        lines = (root / f"{split}.txt").read_text(
            encoding="utf-8-sig"
        ).splitlines()

        passed = 0
        classes = Counter()

        if len(lines) != expected:
            report["errors"].append({
                "split": split,
                "reason": f"Beklenen {expected}, bulunan {len(lines)} satır",
            })

        for line_number, line in enumerate(lines, 1):
            try:
                sample_classes = inspect_sample(root, line)
            except (ValueError, OSError) as error:
                report["errors"].append({
                    "split": split,
                    "line_number": line_number,
                    "record": line,
                    "reason": str(error),
                })
            else:
                passed += 1
                classes.update(sample_classes)

        report["splits"][split] = {
            "listed": len(lines),
            "passed": passed,
            "class_counts_valid_samples": {
                str(c): classes[c] for c in range(1, 7)
            },
        }

    output = Path("artifacts/data/audit_initial.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for split, result in report["splits"].items():
        print(f"{split}: {result['passed']}/{result['listed']} kayıt geçti")
        print("Sınıf kutu sayıları:", result["class_counts_valid_samples"])

    print("Hata sayısı:", len(report["errors"]))
    print("Rapor:", output)


if __name__ == "__main__":
    main()
