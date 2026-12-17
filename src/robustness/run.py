import argparse
import csv
import json
import shutil
from uuid import uuid4
from pathlib import Path, PurePosixPath, PureWindowsPath

import cv2

from src.robustness.transforms import (
    apply_condition,
    is_sample_eligible,
    select_sample_ids,
    clip_bbox_to_roi,
    clip_prediction_boxes,
)

from src.evaluation.evaluate import (
    evaluate,
    read_manifest,
    read_jsonl,
    read_config,
    require_valid_rows,
)
def load_config(
    config_path: str | Path = "configs/robustness.json"
) -> dict:
    """Dayanıklılık deneyinin konfigürasyonunu okur."""

    path = Path(config_path)

    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    return config
def load_manifest(manifest_path: str | Path) -> list[dict]:
    """Manifest CSV dosyasını okur."""

    path = Path(manifest_path)

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_ground_truth(gt_path: str | Path) -> dict:
    """Ground Truth JSONL kayıtlarını örnek kimliğine göre okur."""

    records = {}

    with Path(gt_path).open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            sample_id = record["sample_id"]

            if sample_id in records:
                raise ValueError(
                    f"Tekrarlanan sample_id: {sample_id}"
                )

            records[sample_id] = record

    return records
def find_eligible_samples(
    manifest: list[dict],
    ground_truth: dict,
    config: dict
) -> tuple[list[str], list[str]]:
    """Dayanıklılık deneyine uygun test örneklerini belirler."""

    eligible_ids = []
    excluded_ids = []

    roi = tuple(config["roi"])

    dx = config["conditions"]["shift3"]["dx"]
    dy = config["conditions"]["shift3"]["dy"]

    for row in manifest:

        if row["split"] != "test":
            continue

        sample_id = row["sample_id"]

        if sample_id not in ground_truth:
            raise ValueError(
                f"GT kaydi bulunamadi: {sample_id}"
            )

        boxes = ground_truth[sample_id]["boxes"]

        if is_sample_eligible(boxes, dx, dy, roi):
            eligible_ids.append(sample_id)
        else:
            excluded_ids.append(sample_id)

    return sorted(eligible_ids), sorted(excluded_ids)
def prepare_sample_selection(
    manifest: list[dict],
    ground_truth: dict,
    config: dict
) -> dict:
    """Dayanıklılık deneyinde kullanılacak örnekleri seçer."""

    eligible_ids, excluded_ids = find_eligible_samples(
        manifest,
        ground_truth,
        config
    )

    selected_ids = select_sample_ids(
        eligible_ids,
        limit=config["sample_limit"],
        seed=config["seed"]
    )

    if not selected_ids:
        raise ValueError(
            "Dayanıklılık deneyine uygun örnek bulunamadı."
        )

    return {
        "seed": config["seed"],
        "sample_limit": config["sample_limit"],
        "eligible_ids": eligible_ids,
        "excluded_ids": excluded_ids,
        "selected_ids": selected_ids
    }
def transform_and_save_image(
    image_path: str | Path,
    output_path: str | Path,
    boxes: list[dict],
    condition: str,
    config: dict
) -> list[dict]:
    """PCB görüntüsünü dönüştürür ve güncellenmiş GT kutularını döndürür."""

    image_path = Path(image_path)
    output_path = Path(output_path)

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise ValueError(
            f"Görüntü okunamadı: {image_path}"
        )

    parameters = config["conditions"][condition]

    transformed_image, transformed_boxes = apply_condition(
        image=image,
        boxes=boxes,
        condition=condition,
        dx=parameters["dx"],
        dy=parameters["dy"],
        brightness_factor=parameters["brightness_factor"]
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not cv2.imwrite(str(output_path), transformed_image):
        raise IOError(
            f"Görüntü kaydedilemedi: {output_path}"
        )

    return transformed_boxes
def save_manifest(
    records: list[dict],
    output_path: str | Path
) -> None:
    """Dönüştürülmüş manifest kayıtlarını CSV dosyasına yazar."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "sample_id",
        "group_id",
        "reference_path",
        "test_path",
        "annotation_path",
        "split",
        "width",
        "height"
    ]

    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)


def save_ground_truth(
    records: list[dict],
    output_path: str | Path
) -> None:
    """Güncellenmiş Ground Truth kayıtlarını JSONL dosyasına yazar."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:

        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False
                ) + "\n"
            )

def save_condition_metadata(
    condition: str,
    selection: dict,
    config: dict,
    output_path: str | Path
) -> None:
    """Deney koşullarını JSON dosyasına kaydeder."""

    parameters = config["conditions"][condition]

    metadata = {
        "condition": condition,
        "seed": selection["seed"],
        "sample_limit": selection["sample_limit"],
        "dx": parameters["dx"],
        "dy": parameters["dy"],
        "brightness_factor": parameters["brightness_factor"],
        "roi": config["roi"],
        "eligible_ids": selection["eligible_ids"],
        "excluded_ids": selection["excluded_ids"],
        "selected_ids": selection["selected_ids"],
        "parent_sample_id": {
            sample_id: sample_id
            for sample_id in selection["selected_ids"]
        },
        "data_root": ".",
        "manifest": "manifest.csv",
        "ground_truth": "ground_truth.jsonl",
        "path_policy": "relative_posix_from_condition_directory",
        "annotation_policy": "condition_gt_xyxy_source_class_ids_1_to_6",
        "input_policy": {
            "reference": "unchanged",
            "test": condition,
            "classical_roi_mask": True,
            "yolo_full_image": True,
            "clip_predictions_to_roi": True,
            "padding": "constant_zero"
        }
    }

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )
def _relative_path(value: str) -> Path:
    """Ortak manifest sözleşmesindeki göreli POSIX yollarını doğrular."""
    if (not value or "\\" in value or ":" in value
            or PureWindowsPath(value).anchor
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError(f"Göreli POSIX yolu bekleniyor: {value!r}")
    return Path(*PurePosixPath(value).parts)


def _source_path(root: Path, value: str) -> Path:
    path = (root / _relative_path(value)).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Kaynak dosya bulunamadı veya veri kökü dışında: {value}")
    return path


def prepare_condition(
    condition: str,
    manifest: list[dict],
    ground_truth: dict,
    selection: dict,
    config: dict,
    data_root: str | Path,
    output_root: str | Path
) -> Path:
    """Tek bir deney koşulunun çıktılarını hazırlar."""

    data_root = Path(data_root).resolve()
    condition_dir = Path(output_root).resolve() / condition

    condition_dir.mkdir(parents=True, exist_ok=False)

    manifest_by_id = {
        row["sample_id"]: row
        for row in manifest
    }

    transformed_manifest = []
    transformed_gt = []

    for sample_id in selection["selected_ids"]:

        row = manifest_by_id[sample_id]
        gt_record = ground_truth[sample_id]

        source_path = _source_path(data_root, row["test_path"])
        reference_source = _source_path(data_root, row["reference_path"])
        _source_path(data_root, row["annotation_path"])

        output_path = (
            condition_dir / "images" / _relative_path(f"{sample_id}.png")
        )

        boxes = transform_and_save_image(
            image_path=source_path,
            output_path=output_path,
            boxes=gt_record["boxes"],
            condition=condition,
            config=config
        )

        new_row = dict(row)

        reference_path = condition_dir / "reference" / _relative_path(row["reference_path"])
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference_source, reference_path)

        annotation_path = condition_dir / "annotations" / _relative_path(f"{sample_id}.txt")
        annotation_path.parent.mkdir(parents=True, exist_ok=True)
        annotation_path.write_text("".join(
            " ".join(str(value) for value in (*box["bbox"], box["class_id"] + 1)) + "\n"
            for box in boxes
        ), encoding="utf-8", newline="\n")

        new_row["test_path"] = output_path.relative_to(condition_dir).as_posix()
        new_row["reference_path"] = reference_path.relative_to(condition_dir).as_posix()
        new_row["annotation_path"] = annotation_path.relative_to(condition_dir).as_posix()

        transformed_manifest.append(new_row)

        new_gt = dict(gt_record)
        new_gt["boxes"] = boxes

        transformed_gt.append(new_gt)

    save_manifest(
        transformed_manifest,
        condition_dir / "manifest.csv"
    )

    save_ground_truth(
        transformed_gt,
        condition_dir / "ground_truth.jsonl"
    )

    save_condition_metadata(
        condition,
        selection,
        config,
        condition_dir / "condition.json"
    )

    return condition_dir        
def prepare_robustness_run(
    manifest_path: str | Path,
    gt_path: str | Path,
    data_root: str | Path,
    output_root: str | Path,
    config_path: str | Path = "configs/robustness.json"
) -> Path:
    """Tüm dayanıklılık deneylerinin girdilerini hazırlar."""

    config = load_config(config_path)

    manifest = load_manifest(manifest_path)

    ground_truth = load_ground_truth(gt_path)

    selection = prepare_sample_selection(
        manifest,
        ground_truth,
        config
    )

    run_id = f"robustness_{uuid4().hex}"

    run_dir = Path(output_root).resolve() / run_id

    run_dir.mkdir(parents=True, exist_ok=False)

    for condition in config["conditions"]:

        prepare_condition(
            condition=condition,
            manifest=manifest,
            ground_truth=ground_truth,
            selection=selection,
            config=config,
            data_root=data_root,
            output_root=run_dir
        )

    return run_dir
def prepare_roi_predictions(
    records: dict,
    roi: tuple[int, int, int, int],
    output_path: str | Path
) -> dict:
    """Doğrulanmış tahminleri ROI sınırlarına göre düzenler."""

    processed_records = []
    statistics = {
        "input_count": 0,
        "output_count": 0,
        "clipped_count": 0,
        "removed_count": 0,
        "processed_images": 0,
        "error_images": 0
    }

    for sample_id in sorted(records):
        record = records[sample_id]

        if record.get("status", "ok") == "error":
            processed_records.append(dict(record))
            statistics["error_images"] += 1
            continue

        boxes, counts = clip_prediction_boxes(
            record["boxes"],
            roi
        )

        processed_record = {
            **record,
            "boxes": boxes
        }

        processed_records.append(processed_record)

        for key in counts:
            statistics[key] += counts[key]

        statistics["processed_images"] += 1

    output_path = Path(output_path)

    if output_path.exists():
        raise FileExistsError(
            f"Çıktı dosyası zaten mevcut: {output_path}"
        )

    save_ground_truth(
        processed_records,
        output_path
    )

    return statistics
def evaluate_robustness_condition(
    condition_dir: str | Path,
    predictions_path: str | Path,
    config_path: str | Path,
    output_root: str | Path,
    *,
    prediction_errors: str | Path | None = None,
    method_config: str | Path | None = None,
    model: str | Path | None = None
) -> tuple[Path, dict]:
    """Bir dayanıklılık koşulunu ortak evaluator ile değerlendirir."""

    from hashlib import sha256

    condition_dir = Path(condition_dir)
    predictions_path = Path(predictions_path)
    config_path = Path(config_path)
    output_root = Path(output_root)

    manifest_path = condition_dir / "manifest.csv"
    gt_path = condition_dir / "ground_truth.jsonl"
    condition_path = condition_dir / "condition.json"

    with condition_path.open("r", encoding="utf-8") as file:
        condition_metadata = json.load(file)

    config = read_config(config_path)

    if config["condition"] != condition_metadata["condition"]:
        raise ValueError("Deney koşulları birbiriyle uyuşmuyor.")

    if config["split"] != "test":
        raise ValueError("Dayanıklılık deneyi test kümesinde yapılmalıdır.")

    if config["seed"] != condition_metadata["seed"]:
        raise ValueError("Deney seed değerleri uyuşmuyor.")

    roi = tuple(condition_metadata["roi"])

    if roi != (8, 8, 632, 632):
        raise ValueError("Geçersiz dayanıklılık ROI sınırları.")

    manifest = read_manifest(manifest_path)

    scope = {
        sample_id: row
        for sample_id, row in manifest.items()
        if row["split"] == "test"
    }

    selected = condition_metadata["selected_ids"]

    if (
        not selected
        or len(selected) != len(set(selected))
        or set(selected) != set(scope)
    ):
        raise ValueError("Seçilen örnekler manifest ile uyuşmuyor.")

    gt_records = read_jsonl(gt_path)
    predictions = read_jsonl(predictions_path)

    require_valid_rows(gt_records, scope, config)

    require_valid_rows(
        predictions,
        scope,
        config,
        prediction=True
    )

    for record in gt_records.values():
        for box in record["boxes"]:
            if clip_bbox_to_roi(box["bbox"], roi) != box["bbox"]:
                raise ValueError("GT kutusu ROI sınırları dışında.")

    evaluation_dir = output_root / config["experiment_id"]

    if evaluation_dir.exists():
        raise FileExistsError(
            f"Değerlendirme zaten mevcut: {evaluation_dir}"
        )

    preparation_dir = (
        output_root / "_prepared" / config["experiment_id"]
    )

    preparation_dir.mkdir(parents=True, exist_ok=False)

    clipped_path = preparation_dir / "predictions_roi.jsonl"

    statistics = prepare_roi_predictions(
        predictions,
        roi,
        clipped_path
    )

    statistics.update({
        "method": config["method"],
        "condition": config["condition"],
        "is_mock": config["is_mock"],
        "roi": list(roi),
        "selected_ids": selected,
        "original_predictions_sha256": sha256(
            predictions_path.read_bytes()
        ).hexdigest(),
        "clipped_predictions_sha256": sha256(
            clipped_path.read_bytes()
        ).hexdigest()
    })

    with (preparation_dir / "roi_statistics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            statistics,
            file,
            ensure_ascii=False,
            indent=4
        )

    result_dir, metadata = evaluate(
        manifest_path=manifest_path,
        gt_path=gt_path,
        predictions_path=clipped_path,
        config_path=config_path,
        output_root=output_root,
        prediction_errors=(
            Path(prediction_errors) if prediction_errors else None
        ),
        method_config=(
            Path(method_config) if method_config else None
        ),
        model=Path(model) if model else None
    )

    return result_dir, metadata
def validate_paired_results(metadata_records: list[dict]) -> list[str]:
    """Dayanıklılık sonuçlarının aynı örnek kümesine ait olduğunu doğrular."""

    conditions = {
        "clean_subset",
        "shift3",
        "brightness80"
    }

    if not metadata_records:
        raise ValueError("Değerlendirme sonuçları bulunamadı.")

    reference_ids = None
    reference_mode = metadata_records[0]["is_mock"]
    methods = {}

    for metadata in metadata_records:

        if metadata.get("status") != "complete":
            raise ValueError("Tamamlanmamış değerlendirme mevcut.")

        if metadata.get("split") != "test":
            raise ValueError("Sonuçlar test kümesine ait olmalıdır.")

        if metadata.get("is_mock") is not reference_mode:
            raise ValueError("MOCK ve gerçek sonuçlar karıştırılamaz.")

        if metadata.get("seed") != 42:
            raise ValueError("Deney seed değeri uyuşmuyor.")

        method = metadata["method"]
        condition = metadata["condition"]

        if condition not in conditions:
            raise ValueError(f"Geçersiz deney koşulu: {condition}")

        measured_ids = metadata.get("measured_ids", [])

        if (
            not measured_ids
            or len(measured_ids) != len(set(measured_ids))
            or len(measured_ids) > 50
        ):
            raise ValueError("Geçersiz örnek kümesi.")

        current_ids = set(measured_ids)

        if reference_ids is None:
            reference_ids = current_ids

        elif current_ids != reference_ids:
            raise ValueError(
                "Değerlendirmelerde farklı örnekler kullanılmış."
            )

        method_conditions = methods.setdefault(method, set())

        if condition in method_conditions:
            raise ValueError("Tekrarlanan değerlendirme sonucu.")

        method_conditions.add(condition)

    for method, method_conditions in methods.items():

        if method_conditions != conditions:
            raise ValueError(
                f"{method} için deney koşulları eksik."
            )

    return sorted(reference_ids)
def combine_robustness_results(
    result_dirs: list[str | Path],
    output_dir: str | Path
) -> Path:
    """Doğrulanmış dayanıklılık sonuçlarını tek CSV dosyasında birleştirir."""

    metadata_records = []
    combined_rows = []
    fieldnames = None

    if len(result_dirs) != 6:
        raise ValueError("Altı değerlendirme sonucu gereklidir.")

    for result_dir in result_dirs:

        result_dir = Path(result_dir)

        with (result_dir / "run_meta.json").open(
            "r", encoding="utf-8"
        ) as file:
            metadata = json.load(file)

        metadata_records.append(metadata)

        with (result_dir / "summary.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:

            reader = csv.DictReader(file)

            if fieldnames is None:
                fieldnames = reader.fieldnames

            elif fieldnames != reader.fieldnames:
                raise ValueError("Summary CSV sütunları uyuşmuyor.")

            rows = list(reader)

        if len(rows) != 2:
            raise ValueError("Beklenen IoU sonuçları eksik veya fazla.")

        thresholds = {
            float(row["iou_threshold"]) for row in rows
        }

        if thresholds != {0.5, 0.33}:
            raise ValueError("IoU eşikleri uyuşmuyor.")

        for row in rows:

            for key in ("method", "condition", "split", "status"):
                if row[key] != metadata[key]:
                    raise ValueError(
                        f"Summary ve metadata uyuşmuyor: {key}"
                    )

            if int(row["n_images"]) != len(metadata["measured_ids"]):
                raise ValueError("Değerlendirilen görüntü sayısı uyuşmuyor.")

            if row["is_mock"].lower() != str(
                metadata["is_mock"]
            ).lower():
                raise ValueError("MOCK ve gerçek veri uyuşmazlığı.")

            combined_rows.append(row)

    selected_ids = validate_paired_results(metadata_records)

    methods = {record["method"] for record in metadata_records}

    if len(methods) != 2:
        raise ValueError("İki farklı yöntem gereklidir.")

    for method in methods:
        kinds = {
            record["prediction_kind"]
            for record in metadata_records
            if record["method"] == method
        }

        if len(kinds) != 1:
            raise ValueError("Yöntem türleri tutarsız.")

    prediction_kinds = {
        record["prediction_kind"]
        for record in metadata_records
    }

    if prediction_kinds != {"classical", "yolo"}:
        raise ValueError("Klasik ve YOLO sonuçları birlikte gereklidir.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    summary_path = output_dir / "summary.csv"

    with summary_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(combined_rows)

    combined_metadata = {
        "schema_version": "1.0",
        "is_mock": metadata_records[0]["is_mock"],
        "status": "complete",
        "split": "test",
        "seed": 42,
        "measured_ids": selected_ids,
        "n_images": len(selected_ids),
        "methods": sorted(methods),
        "conditions": [
            "clean_subset",
            "shift3",
            "brightness80"
        ],
        "paired_results_verified": True,
        "evaluations": metadata_records
    }

    with (output_dir / "run_meta.json").open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            combined_metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    return summary_path
def main() -> None:
    """Dayanıklılık deneyini terminalden başlatır."""

    parser = argparse.ArgumentParser(
        description="DefectVision dayanıklılık deneyi"
    )

    parser.add_argument(
        "--manifest",
        required=True,
        help="Manifest CSV dosyasının yolu"
    )

    parser.add_argument(
        "--gt",
        required=True,
        help="Ground truth JSONL dosyasının yolu"
    )

    parser.add_argument(
        "--data-root",
        required=True,
        help="Veri setinin ana klasörü"
    )

    parser.add_argument(
        "--output-root",
        default="artifacts/robustness",
        help="Deney çıktılarının kaydedileceği klasör"
    )

    parser.add_argument(
        "--config",
        default="configs/robustness.json",
        help="Deney konfigürasyon dosyası"
    )

    args = parser.parse_args()

    run_dir = prepare_robustness_run(
        manifest_path=args.manifest,
        gt_path=args.gt,
        data_root=args.data_root,
        output_root=args.output_root,
        config_path=args.config
    )

    print("Deney girdileri başarıyla hazırlandı.")
    print(f"Çıktı klasörü: {run_dir}")


if __name__ == "__main__":
    main()
