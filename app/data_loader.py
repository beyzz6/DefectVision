"""DefectVision arayüzü için veri okuma fonksiyonları.

Kişi 4 - Elif Nur Aydın
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np


def load_csv(file_path):
    """CSV dosyasını okuyarak kayıt listesi döndürür."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"CSV dosyası bulunamadı: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_jsonl(file_path):
    """JSONL dosyasındaki kayıtları okur."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"JSONL dosyası bulunamadı: {path}")

    records = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Geçersiz JSONL kaydı: {path}, "
                    f"satır {line_number}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Geçersiz kayıt türü: {path}, "
                    f"satır {line_number}"
                )

            records.append(record)

    return records


def load_json(file_path):
    """JSON yapılandırma ve metadata dosyalarını okur."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"JSON dosyası bulunamadı: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def index_by_sample_id(records):
    """Kayıtları örnek kimliklerine göre indeksler."""
    indexed = {}

    for record in records:
        sample_id = record.get("sample_id")

        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError("Geçerli sample_id bilgisi bulunamadı.")

        if sample_id in indexed:
            raise ValueError(
                f"Tekrarlanan sample_id: {sample_id}"
            )

        indexed[sample_id] = record

    return indexed


def load_manifest(file_path):
    """Manifest dosyasını okur ve örnekleri indeksler."""
    records = load_csv(file_path)

    required_fields = {
        "sample_id",
        "group_id",
        "reference_path",
        "test_path",
        "annotation_path",
        "split",
        "width",
        "height",
    }

    for record in records:
        missing_fields = required_fields - record.keys()

        if missing_fields:
            raise ValueError(
                f"Manifest alanları eksik: {sorted(missing_fields)}"
            )

    return index_by_sample_id(records)


def load_ground_truth(file_path):
    """Gerçek kusur kayıtlarını örnek kimliğine göre okur."""
    return index_by_sample_id(load_jsonl(file_path))


def load_predictions(file_path, method, condition):
    """Belirtilen yöntem ve koşula ait tahminleri okur."""
    records = load_jsonl(file_path)

    methods = (
        {"classical", "K1", "K2", "K3"}
        if method == "classical"
        else {method}
    )

    selected = [
        record
        for record in records
        if record.get("method") in methods
        and record.get("condition") == condition
    ]

    if method == "classical":
        selected_methods = {
            record["method"] for record in selected
        }

        if len(selected_methods) > 1:
            raise ValueError(
                "Tek bir klasik yonteme ait tahmin dosyasi secin."
            )

    return index_by_sample_id(selected)


def load_summary(file_path):
    """Performans değerlendirme sonuçlarını okur."""
    return load_csv(file_path)


def load_run_metadata(file_path):
    """Deney metadata bilgilerini okur."""
    return load_json(file_path)


def load_stage_index(file_path):
    """Görüntü işleme aşamalarının indeksini okur."""
    return load_csv(file_path)


def resolve_path(file_path, data_root):
    """Mutlak ve göreli dosya yollarını çözümler."""
    path = Path(file_path)

    if not path.is_absolute():
        path = Path(data_root) / path

    return path.resolve()


def load_image(file_path, data_root="."):
    """PCB görüntüsünü Streamlit gösterimine uygun okur."""
    path = resolve_path(file_path, data_root)

    if not path.is_file():
        raise FileNotFoundError(f"Görüntü bulunamadı: {path}")

    # Windows OpenCV imread may fail on non-ASCII absolute paths. Read bytes
    # with Python and decode the exact same source image in memory.
    try:
        payload = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(payload, cv2.IMREAD_UNCHANGED) if payload.size else None
    except cv2.error as error:
        raise ValueError(f"Görüntü okunamadı: {path}") from error

    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)

    raise ValueError(f"Desteklenmeyen görüntü biçimi: {path}")


def get_sample_ids(manifest, split="test"):
    """Belirtilen veri bölümündeki örnek kimliklerini döndürür."""
    return sorted(
        sample_id
        for sample_id, record in manifest.items()
        if record.get("split") == split
    )
