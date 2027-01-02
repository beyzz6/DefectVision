import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.data.benchmark_ids import prepare_ids
from src.evaluation.evaluate import digest


class BenchmarkIdTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "manifest.csv"
        self.write_manifest()

    def write_manifest(self, count=500, reverse=False):
        rows = [(f"synthetic/test{i:03d}", "test") for i in range(count)]
        rows += [("synthetic/train", "train"), ("synthetic/val", "val")]
        if reverse: rows.reverse()
        with self.manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sample_id", "group_id", "reference_path", "test_path",
                             "annotation_path", "split", "width", "height"))
            writer.writerows((sid, "synthetic", "", "", "", split, 640, 640) for sid, split in rows)

    def test_exact_format_membership_and_order_independence(self):
        out = self.root / "first.txt"
        receipt = prepare_ids(self.manifest, out, manifest_sha256=digest(self.manifest))
        content = out.read_bytes()
        ids = content.decode("utf-8").splitlines()
        self.assertFalse(content.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r", content)
        self.assertTrue(content.endswith(b"\n"))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 30)
        self.assertTrue(all(s.startswith("synthetic/test") for s in ids))
        self.assertFalse(receipt["ground_truth_used"])
        self.assertEqual(hashlib.sha256(content).hexdigest(), receipt["ids_sha256"])
        self.write_manifest(reverse=True)
        second = self.root / "second.txt"
        prepare_ids(self.manifest, second, manifest_sha256=digest(self.manifest))
        self.assertEqual(content, second.read_bytes())

    def test_wrong_hash_or_incomplete_pool_cannot_produce_ids(self):
        out = self.root / "ids.txt"
        with self.assertRaisesRegex(ValueError, "Manifest differs"):
            prepare_ids(self.manifest, out, manifest_sha256="0" * 64)
        self.write_manifest(count=499)
        with self.assertRaisesRegex(ValueError, "500-ID"):
            prepare_ids(self.manifest, out, manifest_sha256=digest(self.manifest))
        self.assertFalse(out.exists())

    def test_receipt_and_output_are_never_overwritten(self):
        out = self.root / "ids.txt"
        prepare_ids(self.manifest, out, manifest_sha256=digest(self.manifest))
        original = out.read_bytes()
        with self.assertRaises(FileExistsError):
            prepare_ids(self.manifest, out, manifest_sha256=digest(self.manifest))
        self.assertEqual(original, out.read_bytes())
        blocked = self.root / "blocked.txt"
        blocked.with_suffix(".json").write_text("existing")
        with self.assertRaises(FileExistsError):
            prepare_ids(self.manifest, blocked, manifest_sha256=digest(self.manifest))
        self.assertFalse(blocked.exists())

    def test_non_txt_output_is_rejected(self):
        with self.assertRaises(ValueError):
            prepare_ids(self.manifest, self.root / "ids.json", manifest_sha256=digest(self.manifest))
