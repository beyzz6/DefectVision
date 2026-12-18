"""Synthetic input packages exercise real-mode data validation, without predictions."""

import csv
import io
import json
import random
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src.evaluation.evaluate import digest
from src.evaluation.robustness_inputs import CONDITIONS, ROI, SOURCE_PREFIX, member_index, verify_package


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode()


class RobustnessInputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "manifest.csv"
        self.gt = self.root / "ground_truth.jsonl"
        self.source = self.root / "source.zip"
        self.package = self.root / "package.zip"
        rows = [{"sample_id": f"synthetic/{i:03d}", "group_id": "synthetic",
                 "reference_path": f"synthetic/{i:03d}_temp.jpg", "test_path": f"synthetic/{i:03d}_test.jpg",
                 "annotation_path": f"synthetic/{i:03d}.txt", "split": "test", "width": 640, "height": 640}
                for i in range(500)]
        truth = {r["sample_id"]: {"schema_version": "1.0", "sample_id": r["sample_id"],
                 "split": "test", "width": 640, "height": 640, "is_mock": False,
                 "boxes": [{"bbox": [100, 100, 120, 120], "class_id": 0}]} for r in rows}
        self.manifest.write_bytes(csv_bytes(rows))
        self.gt.write_text("".join(json.dumps(r) + "\n" for r in truth.values()))
        self.selected = sorted(random.Random(42).sample(sorted(truth), 50))
        selected_rows = [r for r in rows if r["sample_id"] in self.selected]
        image = np.full((640, 640), 200, np.uint8)
        image[90:130, 105:115] = 20
        jpeg = cv2.imencode(".jpg", image)[1].tobytes()
        source_image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_UNCHANGED)
        self.files = {}
        with zipfile.ZipFile(self.source, "w", zipfile.ZIP_DEFLATED) as source:
            for r in selected_rows:
                for key in ("reference_path", "test_path", "annotation_path"):
                    content = b"100 100 120 120 1\n" if key == "annotation_path" else jpeg
                    source.writestr(SOURCE_PREFIX + r[key], content)
                    if key != "test_path": self.files["source/" + r[key]] = content
        for condition, (dx, dy, factor) in CONDITIONS.items():
            if condition == "shift3":
                transformed = cv2.warpAffine(source_image, np.float32([[1, 0, 3], [0, 1, 3]]),
                                             (640, 640), flags=cv2.INTER_NEAREST,
                                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            elif condition == "brightness80":
                transformed = cv2.convertScaleAbs(source_image, alpha=0.8)
            else:
                transformed = source_image.copy()
            transformed_png = cv2.imencode(".png", transformed)[1].tobytes()
            manifest, records = [], []
            for r in selected_rows:
                row = dict(r, reference_path="source/" + r["reference_path"],
                           test_path=condition + "/images/" + r["sample_id"] + ".png",
                           annotation_path="source/" + r["annotation_path"])
                manifest.append(row)
                record = dict(truth[r["sample_id"]])
                if condition == "shift3":
                    record["boxes"] = [{"bbox": [103, 103, 123, 123], "class_id": 0}]
                records.append(record)
                self.files[row["test_path"]] = transformed_png
            meta = {"condition": condition, "seed": 42, "sample_limit": 50, "roi": ROI,
                    "dx": dx, "dy": dy, "brightness_factor": factor,
                    "eligible_ids": sorted(truth), "excluded_ids": [], "selected_ids": self.selected,
                    "parent_sample_id": {sid: sid for sid in self.selected},
                    "input_policy": {"reference": "unchanged", "test": condition,
                        "classical_roi_mask": True, "yolo_full_image": True,
                        "clip_predictions_to_roi": True, "padding": "constant_zero"}}
            self.files[condition + "/manifest.csv"] = csv_bytes(manifest)
            self.files[condition + "/ground_truth.jsonl"] = "".join(json.dumps(r) + "\n" for r in records).encode()
            self.files[condition + "/condition.json"] = json.dumps(meta).encode()

    def run_package(self, windows=False):
        with zipfile.ZipFile(self.package, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, content in self.files.items():
                raw_name = name.replace("/", "\\") if windows else name
                info = zipfile.ZipInfo(raw_name)
                # Keep the on-disk name raw even when Windows sanitizes the constructor input.
                info.filename = raw_name
                info.compress_type = zipfile.ZIP_DEFLATED
                bundle.writestr(info, content)
        before = digest(self.package)
        report = verify_package(self.package, self.manifest, self.gt, self.source,
                                archive_sha256=before, manifest_sha256=digest(self.manifest),
                                ground_truth_sha256=digest(self.gt), source_archive_sha256=digest(self.source))
        self.assertEqual(digest(self.package), before)
        return report

    def test_pixels_gt_and_official_membership_pass_without_predictions(self):
        report = self.run_package()
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["selected_ids"], self.selected)
        self.assertEqual(report["selected"], 50)
        self.assertTrue(all(c["n_images"] == c["n_gt"] == 50 for c in report["conditions"]))
        self.assertFalse(report["prediction_or_scoring_performed"])

    def test_windows_zip_names_are_reported_without_repacking(self):
        report = self.run_package(windows=True)
        self.assertEqual(report["data_status"], "passed")
        self.assertEqual(report["status"], "passed_with_warning")
        self.assertEqual(report["warnings"][0]["owner"], "Elif")
        with zipfile.ZipFile(self.package) as z:
            self.assertIn("clean_subset\\manifest.csv", [entry.orig_filename for entry in z.infolist()])

    def test_normalized_filename_does_not_hide_raw_windows_separators(self):
        # Model Windows' reader independently of the OS running this test.
        entry = SimpleNamespace(filename="clean_subset/manifest.csv",
                                orig_filename="clean_subset\\manifest.csv",
                                external_attr=0, is_dir=lambda: False)
        bundle = SimpleNamespace(infolist=lambda: [entry])
        index, backslashes = member_index(bundle)
        self.assertEqual(index, {"clean_subset/manifest.csv": "clean_subset/manifest.csv"})
        self.assertEqual(backslashes, ["clean_subset\\manifest.csv"])

    def test_a_single_wrong_brightness_pixel_is_rejected(self):
        name = "brightness80/images/" + self.selected[0] + ".png"
        image = cv2.imdecode(np.frombuffer(self.files[name], np.uint8), cv2.IMREAD_UNCHANGED)
        image[10, 10] = 0
        self.files[name] = cv2.imencode(".png", image)[1].tobytes()
        with self.assertRaisesRegex(ValueError, "transformed pixels differ"):
            self.run_package()

    def test_shift_gt_and_absolute_manifest_path_are_rejected(self):
        path = "shift3/ground_truth.jsonl"
        original = self.files[path]
        records = [json.loads(r) for r in original.decode().splitlines()]
        records[0]["boxes"][0]["bbox"] = [100, 100, 120, 120]
        self.files[path] = "".join(json.dumps(r) + "\n" for r in records).encode()
        with self.assertRaisesRegex(ValueError, "transformed GT differs"):
            self.run_package()
        self.files[path] = original
        path = "clean_subset/manifest.csv"
        rows = list(csv.DictReader(io.StringIO(self.files[path].decode())))
        rows[0]["reference_path"] = "C:/private/reference.jpg"
        self.files[path] = csv_bytes(rows)
        with self.assertRaisesRegex(ValueError, "relative POSIX"):
            self.run_package()

    def test_changed_seed_selection_metadata_is_rejected(self):
        path = "shift3/condition.json"
        meta = json.loads(self.files[path]); meta["seed"] = 43
        self.files[path] = json.dumps(meta).encode()
        with self.assertRaisesRegex(ValueError, "condition metadata differs"):
            self.run_package()
