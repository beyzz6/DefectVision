"""Freeze shared CPU IDs from the official test pool without reading GT or images."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from src.evaluation.evaluate import digest, read_manifest


def prepare_ids(manifest, output, *, manifest_sha256):
    if output.suffix != ".txt":
        raise ValueError("Benchmark delivery must use a .txt filename")
    if digest(manifest) != manifest_sha256:
        raise ValueError("Manifest differs from the approved frozen delivery")
    rows = read_manifest(manifest)
    pool = sorted(sid for sid, row in rows.items() if row["split"] == "test")
    if len(pool) != 500:
        raise ValueError("Expected the complete official 500-ID test pool")
    selected = random.Random(42).sample(pool, 30)
    content = ("\n".join(selected) + "\n").encode("utf-8")
    checksum = hashlib.sha256(content).hexdigest()
    receipt_path = output.with_suffix(".json")
    checksum_path = output.with_suffix(".sha256")
    if len({output, receipt_path, checksum_path}) != 3:
        raise ValueError("Output must have a distinct .txt filename")
    for path in (output, receipt_path, checksum_path):
        if path.exists():
            raise FileExistsError(f"Benchmark delivery already exists: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt = {"seed": 42, "sample_count": 30, "pool_count": 500,
               "manifest_sha256": manifest_sha256, "ids_sha256": checksum,
               "population_order": "sorted sample_id", "sample_order": "random.Random(42).sample",
               "encoding": "UTF-8 without BOM, LF, one sample_id per line, no header",
               "ground_truth_used": False, "images_or_predictions_used": False,
               "ids": selected}
    with output.open("xb") as stream:
        stream.write(content)
    checksum_path.write_text(f"{checksum}  {output.name}\n", encoding="ascii", newline="\n")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    try:
        receipt = prepare_ids(args.manifest, args.output, manifest_sha256=args.manifest_sha256)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Benchmark IDs rejected: {error}\n")
    print(receipt["ids_sha256"])


if __name__ == "__main__":
    main()
