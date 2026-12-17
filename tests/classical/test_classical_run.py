import csv
import hashlib
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np

from src.classical.run import run_batch


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TestBatch(unittest.TestCase):
    def setUp(self):
        # Windows'ta proje dizininin erişim izinlerini devral.
        self.root = Path(__file__).resolve().parent / f".batch-{uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        self.data = self.root / "data"
        (self.data / "mock").mkdir(parents=True)
        ref = np.zeros((24, 40), np.uint8)
        ref[6:12, 2:37] = 255
        img = ref.copy()
        img[6:12, 10:18] = 0
        for name, image in (("ref", ref), ("gap", img)):
            cv2.imencode(".png", image)[1].tofile(self.data / "mock" / f"{name}.png")
        self.manifest = self.root / "manifest.csv"
        self.header = "sample_id,group_id,reference_path,test_path,annotation_path,split,width,height"
        self.rows = [
            ["mock/001", "mock", "mock/ref.png", "mock/gap.png", "mock/001.txt", "val", 40, 24],
            ["mock/002", "mock", "mock/ref.png", "mock/ref.png", "mock/002.txt", "val", 40, 24],
            ["mock/003", "mock", "mock/ref.png", "mock/gap.png", "mock/003.txt", "train", 40, 24],
        ]
        self.write_manifest()
        self.config = self.root / "config.json"
        self.cfg = dict(variant="K1", threshold=30, min_area=5, connectivity=8, padding=0,
                        grayscale=True, gaussian_enabled=False, gaussian_kernel=[3, 3],
                        gaussian_sigma=0, morphology_enabled=False, morphology_kernel=[3, 3],
                        morphology_operation=None, roi=None)
        self.write_config()
        self.args = dict(manifest=self.manifest, config=self.config, data_root=self.data,
                         experiment_id="trial", split="val", condition="clean",
                         is_mock=True, output_dir=self.root / "out")

    def write_manifest(self):
        with self.manifest.open("w", encoding="utf-8", newline="") as stream:
            stream.write(self.header + "\n")
            csv.writer(stream).writerows(self.rows)

    def write_config(self, **changes):
        self.config.write_text(json.dumps(self.cfg | changes), encoding="utf-8")

    def batch(self, **changes):
        return run_batch(**(self.args | changes))

    def test_prediction_contract_without_annotations(self):
        out = self.batch()
        gap, identical = records(out / "predictions.jsonl")
        self.assertEqual(gap, {
            "schema_version": "1.0", "sample_id": "mock/001", "split": "val",
            "method": "K1", "condition": "clean", "width": 40, "height": 24,
            "boxes": [{"bbox": [10, 6, 18, 12], "class_id": None, "confidence": None}],
            "elapsed_ms": None, "is_mock": True,
        })
        self.assertEqual(identical, dict(gap, sample_id="mock/002", boxes=[]))
        self.assertEqual(records(out / "errors.jsonl"), [])

    def test_variants_and_selected_stages(self):
        for variant, operation in (("K1", None), ("K2", None), ("K3", "opening"), ("K3", "closing")):
            with self.subTest(variant=variant, operation=operation):
                self.write_config(variant=variant, gaussian_enabled=variant == "K2",
                                  morphology_enabled=variant == "K3", morphology_operation=operation)
                out = self.batch(experiment_id=variant + (operation or ""), stage_ids=["mock/001"])
                gap, identical = records(out / "predictions.jsonl")
                self.assertEqual(gap["method"], variant)
                self.assertEqual(gap["boxes"][0]["bbox"],
                                 [9, 5, 19, 13] if variant == "K2" else [10, 6, 18, 12])
                self.assertEqual(identical["boxes"], [])
                folder = out / "stages"
                with (folder / "stage_index.csv").open(encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    self.assertEqual(reader.fieldnames, ["sample_id", "stage", "path"])
                    rows = list(reader)
                expected = ["reference_gray", "test_gray", "difference", "binary"]
                if variant == "K3":
                    expected.append("cleaned")
                self.assertCountEqual([r["stage"] for r in rows], expected)
                self.assertEqual(len(list(folder.glob("*.png"))), len(rows))
                for row in rows:
                    self.assertEqual(row["sample_id"], "mock/001")
                    png = np.fromfile(out / row["path"], dtype=np.uint8)
                    self.assertEqual(cv2.imdecode(png, cv2.IMREAD_UNCHANGED).shape, (24, 40))

    def check_incomplete(self):
        self.write_manifest()
        out = self.batch()
        errors = records(out / "errors.jsonl")
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["sample_id"], "mock/001")
        self.assertTrue(errors[0]["error"])
        self.assertEqual([r["sample_id"] for r in records(out / "predictions.jsonl")], ["mock/002"])
        meta = json.loads((out / "run_meta.json").read_bytes())
        self.assertFalse(meta["complete"])
        self.assertEqual((meta["n_expected"], meta["n_processed"], meta["n_errors"]), (2, 1, 1))

    def test_missing(self):
        self.rows[0][2] = "mock/missing.png"
        self.check_incomplete()

    def test_all_images_invalid(self):
        (self.data / "mock/ref.png").write_bytes(b"broken")
        out = self.batch()
        self.assertEqual(records(out / "predictions.jsonl"), [])
        self.assertEqual([e["sample_id"] for e in records(out / "errors.jsonl")],
                         ["mock/001", "mock/002"])
        meta = json.loads((out / "run_meta.json").read_bytes())
        self.assertFalse(meta["complete"])
        self.assertEqual((meta["n_errors"], meta["n_processed"]), (2, 0))

    def test_missing_manifest_fields(self):
        for row in (self.rows[0][:-1], self.rows[0][:3] + [""] + self.rows[0][4:]):
            self.rows[0] = row
            self.write_manifest()
            with self.assertRaises(ValueError):
                self.batch()
        self.assertFalse(self.args["output_dir"].exists())

    def test_png_failure_keeps_predictions(self):
        write = Path.write_bytes

        def fail_one(path, data):
            if path.name.endswith("_difference.png"):
                raise OSError("PNG write failed")
            return write(path, data)

        with patch.object(Path, "write_bytes", fail_one):
            out = self.batch(stage_ids=["mock/001"])
        gap, identical = records(out / "predictions.jsonl")
        self.assertEqual(gap["boxes"][0]["bbox"], [10, 6, 18, 12])
        self.assertEqual(identical["boxes"], [])
        self.assertEqual(records(out / "errors.jsonl"), [])
        self.assertEqual(records(out / "stage_errors.jsonl"), [
            {"sample_id": "mock/001", "stage": "difference", "error": "PNG write failed"}
        ])
        meta = json.loads((out / "run_meta.json").read_bytes())
        self.assertTrue(meta["complete"])
        self.assertEqual((meta["n_processed"], meta["n_errors"], meta["n_stage_errors"]), (2, 0, 1))
        with (out / "stages/stage_index.csv").open(encoding="utf-8") as stream:
            self.assertCountEqual([r["stage"] for r in csv.DictReader(stream)],
                                  ["reference_gray", "test_gray", "binary"])

    def test_roi_batch(self):
        self.write_config(roi=[12, 4, 35, 20], padding=3)
        out = self.batch(condition="clean_subset")
        gap, identical = records(out / "predictions.jsonl")
        self.assertEqual(gap["boxes"][0]["bbox"], [12, 4, 21, 15])
        self.assertEqual(identical["boxes"], [])
        self.assertNotIn("n_clipped_predictions", gap)
        meta = json.loads((out / "run_meta.json").read_bytes())
        self.assertEqual(meta["n_clipped_predictions"], 1)
        self.assertEqual(meta["config"]["roi"], [12, 4, 35, 20])

    def test_corrupt(self):
        (self.data / "mock/gap.png").write_bytes(b"not a png")
        self.check_incomplete()

    def test_size_mismatch(self):
        self.rows[0][6] = 41
        self.check_incomplete()

    def test_duplicate_across_splits(self):
        self.rows[2][0] = "mock/001"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "sample_id"):
            self.batch()

    def test_invalid_header(self):
        self.header = self.header.replace("annotation_path", "label")
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.batch()

    def test_paths_outside_root(self):
        for name in ("../gap.png", "/gap.png", "C:/gap.png"):
            self.rows[0][3] = name
            self.write_manifest()
            with self.assertRaises(ValueError):
                self.batch()

    def test_split_selection(self):
        out = self.batch(split="train")
        self.assertEqual([r["sample_id"] for r in records(out / "predictions.jsonl")], ["mock/003"])
        self.assertFalse(list(out.rglob("*.png")))
        with self.assertRaises(ValueError):
            self.batch(split="test")
        with self.assertRaises(ValueError):
            self.batch(stage_ids=["mock/003"])

    def test_mock_real_timing(self):
        mock = self.batch()
        with patch("src.classical.run.time.perf_counter", side_effect=[1, 1.125, 2, 2.25]):
            real = self.batch(is_mock=False)
        self.assertEqual(mock.parent.name, "mock")
        self.assertEqual(real.parent.name, "real")
        self.assertEqual([r["elapsed_ms"] for r in records(mock / "predictions.jsonl")], [None, None])
        rows = records(real / "predictions.jsonl")
        self.assertEqual([r["elapsed_ms"] for r in rows], [125, 250])
        self.assertTrue(all(r["is_mock"] is False for r in rows))

    def test_metadata(self):
        out = self.batch(is_mock=False)
        self.assertTrue(all(r["elapsed_ms"] >= 0 for r in records(out / "predictions.jsonl")))
        meta = json.loads((out / "run_meta.json").read_bytes())
        self.assertTrue(meta["complete"])
        self.assertEqual(meta["config"], self.cfg)
        self.assertEqual(meta["manifest_sha256"], hashlib.sha256(self.manifest.read_bytes()).hexdigest())
        self.assertEqual(meta["config_sha256"], hashlib.sha256(self.config.read_bytes()).hexdigest())
        for key in ("commit_sha", "code_dirty", "python", "numpy", "opencv", "hardware", "timing_scope"):
            self.assertIn(key, meta)

    def test_no_overwrite(self):
        out = self.batch()
        meta = (out / "run_meta.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.batch()
        self.assertEqual((out / "run_meta.json").read_bytes(), meta)

    def test_cli(self):
        args = [sys.executable, "-B", "-m", "src.classical.run", "--mock",
                "--manifest", str(self.manifest), "--config", str(self.config),
                "--data-root", str(self.data), "--output-dir", str(self.root / "out"),
                "--split", "val", "--experiment-id", "cli", "--condition", "clean",
                "--stage-id", "mock/001"]
        result = subprocess.run(args, cwd=Path(__file__).resolve().parents[2], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / "out/mock/cli/predictions.jsonl").is_file())
