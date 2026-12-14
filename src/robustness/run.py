import argparse
import csv
import json
from uuid import uuid4
from pathlib import Path

import cv2

from src.robustness.transforms import (
    apply_condition,
    is_sample_eligible,
    select_sample_ids,
    clip_bbox_to_roi,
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

        source_path = data_root / row["test_path"]

        output_path = (
            condition_dir / "images" / f"{sample_id}.png"
        )

        boxes = transform_and_save_image(
            image_path=source_path,
            output_path=output_path,
            boxes=gt_record["boxes"],
            condition=condition,
            config=config
        )

        new_row = dict(row)

        new_row["test_path"] = output_path.as_posix()

        new_row["reference_path"] = (
            data_root / row["reference_path"]
        ).as_posix()

        new_row["annotation_path"] = (
            data_root / row["annotation_path"]
        ).as_posix()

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