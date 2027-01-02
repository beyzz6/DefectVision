"""Örnek kimliği, grup ve görüntü tekrarlarının denetimi."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2


def sha256_bytes(content):
    return hashlib.sha256(content).hexdigest()


def repeated_groups(index):
    return [
        {"hash": digest, "samples": samples}
        for digest, samples in sorted(index.items())
        if len(samples) > 1
    ]


def main():
    root = Path("data/raw/PCBData")
    records = []
    ids = {}
    groups = {}
    indexes = {
        f"{kind}_{representation}": defaultdict(list)
        for kind in ("reference", "inspected")
        for representation in ("file", "pixels")
    }

    for split in ("trainval", "test"):
        split_ids = []
        split_groups = set()

        for line in (root / f"{split}.txt").read_text(
            encoding="utf-8-sig"
        ).splitlines():
            image_base, annotation = line.split()
            base = Path(image_base)
            group_id = base.parts[0]
            sample_id = f"{group_id}/{base.stem}"

            split_ids.append(sample_id)
            split_groups.add(group_id)
            record = {
                "sample_id": sample_id,
                "split": split,
                "files": {},
            }

            for kind, suffix in (
                ("reference", "_temp.jpg"),
                ("inspected", "_test.jpg"),
            ):
                relative = base.with_name(base.stem + suffix)
                path = root / relative
                image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise ValueError(f"Görüntü okunamadı: {relative}")

                file_hash = sha256_bytes(path.read_bytes())
                header = f"{image.shape}|{image.dtype}|".encode("ascii")
                pixel_hash = sha256_bytes(header + image.tobytes())

                record["files"][kind] = {
                    "path": relative.as_posix(),
                    "file_sha256": file_hash,
                    "pixel_sha256": pixel_hash,
                }
                identity = {"sample_id": sample_id, "split": split}
                indexes[f"{kind}_file"][file_hash].append(identity)
                indexes[f"{kind}_pixels"][pixel_hash].append(identity)

            record["files"]["annotation"] = {
                "path": annotation,
                "file_sha256": sha256_bytes(
                    (root / annotation).read_bytes()
                ),
            }
            records.append(record)

        ids[split] = split_ids
        groups[split] = split_groups

    duplicates = {
        name: repeated_groups(index)
        for name, index in indexes.items()
    }
    cross_split = {
        name: [
            group for group in matches
            if len({s["split"] for s in group["samples"]}) > 1
        ]
        for name, matches in duplicates.items()
    }

    report = {
        "duplicate_ids_within_split": {
            split: {
                sample_id: count
                for sample_id, count in Counter(values).items()
                if count > 1
            }
            for split, values in ids.items()
        },
        "cross_split_ids": sorted(set(ids["trainval"]) & set(ids["test"])),
        "groups_by_split": {
            split: sorted(values) for split, values in groups.items()
        },
        "cross_split_groups": sorted(groups["trainval"] & groups["test"]),
        "duplicate_images": duplicates,
        "cross_split_duplicate_images": cross_split,
        "records": records,
    }

    output = Path("artifacts/data/audit_duplicates.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Bölüm içi yinelenen ID:", report["duplicate_ids_within_split"])
    print("Bölümler arası aynı ID:", report["cross_split_ids"])
    print("Ortak klasör grupları:", report["cross_split_groups"])
    for name, matches in cross_split.items():
        print(f"{name}: bölümler arası {len(matches)} tekrar kümesi")
    print("Rapor:", output)


if __name__ == "__main__":
    main()