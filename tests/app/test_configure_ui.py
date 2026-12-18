"""Portable setup regression tests: synthetic delivery only, no inference."""
import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from app.configure_ui import (FileIndex, bind_profiles, digest, extract_archive,
                              write_settings, rel_member, EVIDENCE, verify_visual_inputs)
from app.presentation_data import METHOD_RUNS, ROBUST_CONDITIONS, STAGE_ORDER


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


def csv_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def jsonl(path, rows):
    return put(path, "".join(json.dumps(r) + "\n" for r in rows))


def predictions(path, ids, method, condition):
    return jsonl(path, [dict(sample_id=i, method=method, condition=condition,
                            split="test", is_mock=False, boxes=[]) for i in ids])


def stages(root, ids, evidence=False):
    rows = []
    for i in ids[:3]:
        for stage in STAGE_ORDER:
            path = "stages/" + i + "_" + stage + ".png"
            put(root / path, root.name + "/" + path)
            rows.append(dict(sample_id=i, stage=stage, path=path))
    index = csv_file(root / "stages/stage_index.csv", rows)
    if evidence:
        for name in EVIDENCE:
            put(root / name, "<svg></svg>")
    return index, rows


class PortableUI(unittest.TestCase):
    def test_all_profiles_bind_to_exact_hashed_deliveries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art = root / "artifacts"
            raw = root / "data/PCBData"
            ids = [f"id{i:04}" for i in range(1500)]
            test = ids[:500]
            selected = test[:50]

            def manifest_row(i, split, prefix=""):
                return dict(sample_id=i, split=split, reference_path=prefix + i + "_ref.png",
                            test_path=prefix + i + "_test.png", width=640, height=640)

            mf = csv_file(art / "metadata/manifest.csv", [
                manifest_row(i, "test" if n < 500 else "train") for n, i in enumerate(ids)])
            for i in test:
                for suffix in ("_ref.png", "_test.png"):
                    put(raw / (i + suffix), b"fixture")
            gt = jsonl(art / "metadata/ground_truth.jsonl", [
                dict(sample_id=i, is_mock=False, boxes=[{}] * (7 if n < 140 else 6))
                for n, i in enumerate(test)])
            classic = {}
            for method, run in METHOD_RUNS.items():
                key = run + "/predictions.jsonl"
                classic[key] = digest(predictions(art / "classic" / key, test, method, "clean"))
            yn = predictions(art / "yolo/predictions.jsonl", test, "yolo", "clean")
            # A same-name decoy, not the frozen file.
            put(art / "aaa/predictions.jsonl", "wrong")
            stages(art / "evidence/final_test_evidence", test, evidence=True)

            prefix = "evaluations_real_2c9c2feb/"
            payload = {}
            runs = []
            condition_reports = []
            stage_hashes = {}
            for condition in ROBUST_CONDITIONS:
                run_root = art / "robust_inputs"
                cm = csv_file(run_root / condition / "manifest.csv", [
                    manifest_row(i, "test", condition + "/") for i in selected])
                for i in selected:
                    for suffix in ("_ref.png", "_test.png"):
                        put(run_root / condition / (i + suffix), b"fixture")
                cg = jsonl(run_root / condition / "ground_truth.jsonl", [
                    dict(sample_id=i, is_mock=False, boxes=[{}] * 6) for i in selected])
                condition_reports.append(dict(condition=condition, manifest_sha256=digest(cm),
                                              ground_truth_sha256=digest(cg)))
                classical_run = "robustness-K3-closing-" + condition.replace("_", "-") + "-v1"
                for kind, method, run in (("classical", "K3", classical_run),
                                          ("yolo", "yolo", "yolo11n_robust_001-" + condition)):
                    key = prefix + "_prepared/" + run + "/predictions_roi.jsonl"
                    payload[key] = digest(predictions(art / key, selected, method, condition))
                    runs.append(dict(condition=condition, prediction_kind=kind, experiment_id=run))
                sr = art / "robust_stages" / classical_run
                si, rows = stages(sr, selected)
                stage_hashes[classical_run + "/stages/stage_index.csv"] = digest(si)
                for row in rows:
                    stage_hashes[classical_run + "/" + row["path"]] = digest(sr / row["path"])
            key = prefix + "combined/run_meta.json"
            payload[key] = digest(put(art / key, json.dumps(dict(
                status="complete", paired_results_verified=True, is_mock=False, evaluations=runs))))
            key = prefix + "combined/summary.csv"
            payload[key] = digest(put(art / key, "method,f1\nK3,0.1\n"))
            reports = {
                "test_delivery": {"full_data": dict(manifest_sha256=digest(mf), ground_truth_sha256=digest(gt))},
                "classical_clean_test": {"payload_sha256": classic},
                "yolo_clean_test_check": {"payload_sha256": {"predictions.jsonl": digest(yn)}},
                "robustness_posix_inputs": {"selected_ids": selected, "conditions": condition_reports},
                "robustness_result_check": {"payload_sha256": payload},
                "robustness_delivery_check": {"payload_sha256": {"classical": stage_hashes}},
            }
            index = FileIndex([art, root / "data"])
            profiles = bind_profiles(root, reports, index)
            self.assertEqual(len(profiles), 6)
            # Inject a stub decoder to test complete visual traversal without
            # requiring OpenCV on the test runner; Windows uses the UI reader.
            class Decoded:
                shape = (640, 640, 3)
                dtype = "uint8"
            def reader(path):
                self.assertTrue(path.is_file())
                return Decoded()
            def draw(image, predictions, method, **kwargs):
                self.assertIn(method, ("classical", "yolo"))
                return image
            raster_count, svg_count, overlay_count = verify_visual_inputs(
                root, profiles, reader=reader, draw=draw)
            self.assertEqual(raster_count, 1360)
            self.assertEqual(svg_count, 4)
            self.assertEqual(overlay_count, 16)
            for condition in ROBUST_CONDITIONS:
                self.assertIn("robustness-K3-closing-" + condition.replace("_", "-") + "-v1",
                              profiles["real_" + condition]["stage_root"])
            def invalid_reader(path):
                return type("WrongSize", (), {"shape": (10, 10, 3), "dtype": "uint8"})()
            with self.assertRaisesRegex(ValueError, "boyut"):
                verify_visual_inputs(root, profiles, reader=invalid_reader, draw=draw)

            self.assertIn("clean-test-K1-v1", profiles["real_clean_K1"]["classical_path"])
            self.assertIn("clean-test-K2-v1", profiles["real_clean_K2"]["classical_path"])
            self.assertEqual(profiles["real_clean"]["data_root"], "data/PCBData")
            self.assertTrue(profiles["real_shift3"]["classical_path"].endswith("predictions_roi.jsonl"))
            self.assertTrue(profiles["real_clean"]["stage_root"].endswith("final_test_evidence"))
            cfg = put(root / "settings.json", '{"real":{"old":"value"},"mock":{"keep":"yes"}}')
            write_settings(cfg, json.loads(cfg.read_text()), profiles)
            saved = json.loads(cfg.read_text())
            self.assertIn("real", saved)
            self.assertEqual(saved["mock"], {"keep": "yes"})
            self.assertEqual(saved["real_clean_K1"], profiles["real_clean_K1"])
            self.assertEqual(len(list(root.glob("ui_settings.backup-*.json"))), 1)
            # A modified ROI artifact cannot be substituted by metadata or a raw prediction.
            put(root / profiles["real_shift3"]["classical_path"], "bad")
            with self.assertRaisesRegex(ValueError, "ROI"):
                bind_profiles(root, reports, FileIndex([art, root / "data"]))

    def test_verified_zip_unpack_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "good.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("nested/data.txt", "original")
            dest = root / "out"
            extract_archive(archive, dest)
            self.assertEqual((dest / "nested/data.txt").read_text(), "original")
            put(dest / "nested/data.txt", "keep")
            extract_archive(archive, dest)
            self.assertEqual((dest / "nested/data.txt").read_text(), "keep")

    def test_reject_unsafe_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../escape.txt", "bad")
            with self.assertRaises(ValueError):
                extract_archive(archive, root / "out")
            self.assertFalse((root / "escape.txt").exists())
            self.assertFalse((root / "out").exists())
            with self.assertRaises(ValueError):
                rel_member("C:/Windows/example")


if __name__ == "__main__":
    unittest.main()
