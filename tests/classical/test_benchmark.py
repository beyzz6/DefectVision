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

from src.classical import benchmark


class TestBenchmark(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent / f".benchmark-{uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        self.manifest = self.root / "manifest.csv"
        self.manifest.write_text(
            "sample_id,group_id,reference_path,test_path,annotation_path,split,width,height\n"
            "g/a,g,r.png,a.png,a.txt,val,24,16\n"
            "g/b,g,r.png,b.png,b.txt,val,24,16\n"
            "g/c,g,r.png,c.png,c.txt,train,24,16\n", encoding="utf-8")
        for name, value in (("r", 0), ("a", 100), ("b", 255)):
            image = np.full((16, 24), value, np.uint8)
            (self.root / f"{name}.png").write_bytes(cv2.imencode(".png", image)[1].tobytes())
        self.ids = self.root / "ids.txt"
        self.ids.write_text("g/b\ng/a\n", encoding="utf-8")
        self.config = self.root / "cfg.json"
        self.cfg = dict(variant="K1", threshold=30, min_area=5, connectivity=8, padding=0,
                        grayscale=True, gaussian_enabled=False, morphology_enabled=False, roi=None)
        self.config.write_text(json.dumps(self.cfg), encoding="utf-8")
        self.args = dict(data_root=self.root, manifest=self.manifest, config=self.config,
                         sample_ids=self.ids, split="val", experiment_id="trial", is_mock=True,
                         output_dir=self.root / "out")

    def run_case(self, **changes):
        return benchmark.run_benchmark(**(self.args | changes))

    def read(self, out):
        with (out / "measurements.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        return json.loads((out / "run_meta.json").read_bytes()), rows

    def test_warmup_excluded(self):
        with patch.object(benchmark, "detect", wraps=benchmark.detect) as detect:
            meta, rows = self.read(self.run_case())
        self.assertEqual(detect.call_count, 5 + 3 * 2)
        self.assertEqual(len(rows), 6)
        self.assertEqual((meta["warmup"], meta["repeats"], meta["n_images"]), (5, 3, 2))
        self.assertEqual(meta["n_measurements"], 6)

    def test_statistics_and_preload(self):
        # Okuma saati 100 s ilerletir. Isınma çağrısı 10 s sürer.
        now = 0
        durations = iter([10, 0.125, 0.25, 0.5, 2])
        read_image = benchmark._read_image
        events = []

        def read(*args):
            nonlocal now
            events.append("read")
            now += 100
            return read_image(*args)

        def detect(*args):
            nonlocal now
            events.append("detect")
            now += next(durations)
            return [], {}

        with (
            patch.object(benchmark, "_read_image", read),
            patch.object(benchmark, "detect", detect),
            patch.object(benchmark.time, "perf_counter", side_effect=lambda: now) as clock,
        ):
            meta, rows = self.read(self.run_case(warmup=1, repeats=2))
        self.assertEqual(events, ["read"] * 4 + ["detect"] * 5)
        self.assertEqual(clock.call_count, 8)
        self.assertEqual([float(r["elapsed_ms"]) for r in rows], [125, 250, 500, 2000])
        self.assertEqual(meta["mean_ms"], 718.75)
        self.assertEqual(meta["median_ms"], 375)

    def test_fixed_order_all_methods(self):
        for variant in ("K1", "K2", "K3"):
            cfg = dict(self.cfg, variant=variant, gaussian_enabled=variant == "K2",
                       gaussian_kernel=[3, 3], gaussian_sigma=0, morphology_enabled=variant == "K3",
                       morphology_kernel=[3, 3], morphology_operation="opening" if variant == "K3" else None)
            self.config.write_text(json.dumps(cfg), encoding="utf-8")
            meta, rows = self.read(self.run_case(experiment_id=variant))
            self.assertEqual(meta["sample_ids"], ["g/b", "g/a"])
            self.assertEqual([(r["sample_id"], int(r["repeat"])) for r in rows],
                             [(sid, i) for i in (1, 2, 3) for sid in ("g/b", "g/a")])

    def test_invalid_ids(self):
        for value in ("", "g/a\ng/a", "g/missing", "g/c", "g/a\n\ng/b"):
            self.ids.write_text(value, encoding="utf-8")
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.run_case()

    def test_bad_image_stops_before_warmup(self):
        (self.root / "a.png").write_bytes(b"broken")
        with patch.object(benchmark, "detect") as detect:
            with self.assertRaisesRegex(ValueError, "g/a"):
                self.run_case()
            detect.assert_not_called()
        self.assertFalse(self.args["output_dir"].exists())

    def test_invalid_settings(self):
        for key, value in (("warmup", -1), ("warmup", 1.5), ("repeats", 0),
                           ("repeats", True), ("threads", 0), ("threads", -2), ("threads", 1.5)):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                self.run_case(**{key: value})

    def test_metadata(self):
        before = cv2.getNumThreads()
        meta, _ = self.read(self.run_case(threads=1))
        self.assertEqual(cv2.getNumThreads(), before)
        self.assertEqual(meta["hardware"]["opencv_threads"], 1)
        self.assertEqual(meta["batch_size"], 1)
        for key in ("manifest", "sample_ids", "config"):
            self.assertEqual(meta[key + "_sha256"], hashlib.sha256(self.args[key].read_bytes()).hexdigest())
        for key in ("python", "numpy", "opencv", "commit_sha", "code_dirty"):
            self.assertIn(key, meta)
        for key in ("cpu", "logical_cpus", "ram_bytes"):
            self.assertIn(key, meta["hardware"])

    def test_restore_threads_on_failure(self):
        before = cv2.getNumThreads()
        with patch.object(benchmark, "detect", side_effect=ValueError("failed")):
            with self.assertRaisesRegex(ValueError, "failed"):
                self.run_case(threads=1)
        self.assertEqual(cv2.getNumThreads(), before)

    def test_no_overwrite_and_separate_modes(self):
        out = self.run_case()
        original = self.read(out)
        with self.assertRaises(FileExistsError):
            self.run_case()
        self.assertEqual(self.read(out), original)
        self.assertEqual(out.parent.name, "mock")
        # Yalnız geçici sentetik verilerle dizin ayrımını doğrula.
        other = self.run_case(is_mock=False)
        self.assertEqual(other.parent.name, "real")
        self.assertFalse(self.read(other)[0]["is_mock"])

    def test_cli(self):
        cmd = [sys.executable, "-B", "-m", "src.classical.benchmark", "--mock"]
        for key, value in self.args.items():
            if key != "is_mock":
                cmd.extend(["--" + key.replace("_", "-"), str(value)])
        subprocess.run(cmd, cwd=Path(__file__).resolve().parents[2], capture_output=True, check=True)
        meta, rows = self.read(self.root / "out/mock/trial")
        self.assertEqual(len(rows), 6)
        self.assertTrue(meta["is_mock"])
        self.assertTrue(all(float(row["elapsed_ms"]) >= 0 for row in rows))
