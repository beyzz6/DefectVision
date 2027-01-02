"""Gerçek veri gerektirmeyen hata ve tekrar kontrolleri."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.data.audit import inspect_sample
from src.data import audit_duplicates


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.line = "group1/images/001.jpg group1/labels/001.txt"
        self.folder = self.root / "group1/images"
        self.folder.mkdir(parents=True)
        self.label = self.root / "group1/labels/001.txt"
        self.label.parent.mkdir()
        self.label.write_text("100 100 120 120 1\n", encoding="utf-8")
        for suffix in ("_temp.jpg", "_test.jpg"):
            cv2.imwrite(str(self.folder / f"001{suffix}"), np.zeros((640, 640), np.uint8))

    def test_valid_space_and_comma_labels(self):
        self.label.write_text("100 100 120 120 1\n0,0,640,640,6\n", encoding="utf-8")
        self.assertEqual(inspect_sample(self.root, self.line), {1: 1, 6: 1})

    def test_rejects_invalid_classes(self):
        for class_id in (0, 7, -1):
            with self.subTest(class_id=class_id):
                self.label.write_text(f"1 1 2 2 {class_id}\n")
                with self.assertRaises(ValueError):
                    inspect_sample(self.root, self.line)

    def test_rejects_zero_reversed_and_outside_boxes(self):
        for box in ("1 1 1 2", "5 1 2 2", "-1 1 2 2", "1 1 641 2"):
            with self.subTest(box=box):
                self.label.write_text(f"{box} 1\n")
                with self.assertRaises(ValueError):
                    inspect_sample(self.root, self.line)

    def test_rejects_malformed_or_noninteger_labels(self):
        for row in ("1 2 3 4", "1.5 2 3 4 1", "1 2 3 4 1 6"):
            with self.subTest(row=row):
                self.label.write_text(row)
                with self.assertRaises(ValueError):
                    inspect_sample(self.root, self.line)

    def test_flags_empty_annotation_for_review(self):
        self.label.write_text("")
        with self.assertRaisesRegex(ValueError, "Boş etiket"):
            inspect_sample(self.root, self.line)

    def test_rejects_wrong_image_dimensions(self):
        cv2.imwrite(str(self.folder / "001_test.jpg"), np.zeros((10, 10), np.uint8))
        with self.assertRaisesRegex(ValueError, "Beklenmeyen boyut"):
            inspect_sample(self.root, self.line)

    def test_rejects_missing_annotation(self):
        self.label.unlink()
        with self.assertRaises(OSError):
            inspect_sample(self.root, self.line)

    def test_rejects_malformed_list_record(self):
        with self.assertRaises(ValueError):
            inspect_sample(self.root, "only-one-path.jpg")


class DuplicateTests(unittest.TestCase):
    def test_detects_same_pixels_with_different_file_bytes(self):
        # İki farklı ID, aynı klasör grubu, farklı dosya baytları, aynı pikseller.
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            root = work / "data/raw/PCBData/group1"
            root.mkdir(parents=True)
            for stem in ("001", "002"):
                for suffix in ("_temp.jpg", "_test.jpg"):
                    path = root / f"{stem}{suffix}"
                    cv2.imwrite(str(path), np.zeros((640, 640), np.uint8))
                    if stem == "002":
                        path.write_bytes(path.read_bytes() + b"different trailing bytes")
                (root / f"{stem}.txt").write_text("1 1 2 2 1\n")
            (root.parent / "trainval.txt").write_text("group1/001.jpg group1/001.txt\n")
            (root.parent / "test.txt").write_text("group1/002.jpg group1/002.txt\n")
            previous = Path.cwd()
            try:
                os.chdir(work)
                with contextlib.redirect_stdout(io.StringIO()):
                    audit_duplicates.main()
            finally:
                os.chdir(previous)
            report = json.loads((work / "artifacts/data/audit_duplicates.json").read_text())
            self.assertEqual(report["cross_split_ids"], [])
            self.assertEqual(report["cross_split_groups"], ["group1"])
            for kind in ("reference", "inspected"):
                self.assertEqual(report["cross_split_duplicate_images"][f"{kind}_file"], [])
                self.assertEqual(len(report["cross_split_duplicate_images"][f"{kind}_pixels"]), 1)

    def test_reports_only_repeated_hashes(self):
        result = audit_duplicates.repeated_groups({
            "unique": [{"sample_id": "a"}],
            "repeated": [{"sample_id": "b"}, {"sample_id": "c"}],
        })
        self.assertEqual([item["hash"] for item in result], ["repeated"])


if __name__ == "__main__":
    unittest.main()
