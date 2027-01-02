"""Archive and exact-selection checks use generated synthetic records only."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.evaluation.evaluate import digest
from src.evaluation.k1_validation import (
    CANDIDATES, REFERENCE_CONFIG, extract_verified, rank_candidates, run_validation, selection_key,
    reference_config_path,
)


def count_row(candidate, tp=0, fp=0, fn=2):
    return {"threshold": candidate[0], "min_area": candidate[1], "tp": tp, "fp": fp,
            "fn": fn, "n_gt": tp + fn, "n_pred": tp + fp, "n_images": 200,
            "n_errors": 0, "status": "complete", "is_mock": False}


class ExactRankingTests(unittest.TestCase):
    def test_frozen_k1_is_preferred_when_default_classic_becomes_k3(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy = root / "configs/classic.json"
            legacy.parent.mkdir(); legacy.write_text('{"variant":"K3"}')
            self.assertEqual(reference_config_path(root), legacy)
            frozen = root / "configs/classical/K1.json"
            frozen.parent.mkdir(); frozen.write_text('{"variant":"K1"}')
            self.assertEqual(reference_config_path(root), frozen)

    def test_float_rounding_cannot_override_exact_counts(self):
        size = 10 ** 20
        rows = [count_row(c, fn=size) for c in CANDIDATES]
        rows[0] = count_row(CANDIDATES[0], tp=size // 2, fp=size // 2, fn=size // 2)
        rows[1] = count_row(CANDIDATES[1], tp=size // 2 + 1, fp=size // 2, fn=size // 2 - 1)
        self.assertEqual(float(-selection_key(rows[0])[0]), float(-selection_key(rows[1])[0]))
        self.assertEqual(rank_candidates(rows)[0], rows[1])

    def test_equal_f1_uses_recall_before_candidate_order(self):
        rows = [count_row(c) for c in CANDIDATES]
        rows[0] = count_row(CANDIDATES[0], tp=1, fp=0, fn=1)
        rows[1] = count_row(CANDIDATES[1], tp=2, fp=2, fn=0)
        self.assertEqual(selection_key(rows[0])[0], selection_key(rows[1])[0])
        self.assertEqual(rank_candidates(rows)[0], rows[1])

    def test_fp_rule_and_fixed_order_are_deterministic(self):
        low = count_row(CANDIDATES[1], tp=1, fp=1, fn=1)
        high = count_row(CANDIDATES[0], tp=2, fp=2, fn=2)
        self.assertLess(selection_key(low), selection_key(high))
        rows = [count_row(c) for c in reversed(CANDIDATES)]
        self.assertEqual(rank_candidates(rows)[0]["threshold"], 15)
        self.assertEqual(rank_candidates(rows)[0]["min_area"], 2)

    def test_partial_duplicate_and_inconsistent_results_cannot_select(self):
        rows = [count_row(c) for c in CANDIDATES]
        bad_lists = [rows[:-1], rows[:-1] + [rows[0]],
                     [rows[0] | {"status": "incomplete"}, *rows[1:]],
                     [rows[0] | {"n_images": 199}, *rows[1:]],
                     [rows[0] | {"is_mock": True}, *rows[1:]],
                     [rows[0] | {"n_pred": 10}, *rows[1:]],
                     [count_row(CANDIDATES[0], fn=3), *rows[1:]]]
        for bad in bad_lists:
            with self.subTest(bad=bad[0]), self.assertRaises(ValueError):
                rank_candidates(bad)


class ArchiveWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / "delivery.zip"
        self.manifest = self.root / "manifest.csv"
        self.gt = self.root / "gt.jsonl"
        self.output = self.root / "evaluation"
        self.ids = [f"synthetic/{i:03d}" for i in range(200)]
        with self.manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sample_id", "group_id", "reference_path", "test_path",
                             "annotation_path", "split", "width", "height"))
            writer.writerows((sid, "synthetic", "", "", "", "val", 640, 640) for sid in self.ids)
        self.gt.write_text("".join(json.dumps(self.record(sid) | {"boxes": [
            {"bbox": [20, 20, 40, 40], "class_id": 0}]}) + "\n" for sid in self.ids))
        baseline = json.loads(REFERENCE_CONFIG.read_text())
        self.files = {}
        technical = []
        for index, (threshold, area) in enumerate(CANDIDATES, 1):
            name = f"candidate-{index}"
            config = baseline | {"threshold": threshold, "min_area": area}
            config_bytes = (json.dumps(config) + "\n").encode()
            config_hash = hashlib.sha256(config_bytes).hexdigest()
            predictions = [self.record(sid) | {"method": "K1", "condition": "clean",
                "elapsed_ms": 1.0, "boxes": ([{"bbox": [20, 20, 40, 40],
                "class_id": None, "confidence": None}] if position < index else [])}
                for position, sid in enumerate(self.ids)]
            meta = {"experiment_id": name, "method": "K1", "condition": "clean", "split": "val",
                    "is_mock": False, "config": config, "config_sha256": config_hash,
                    "manifest_sha256": digest(self.manifest), "n_expected": 200,
                    "n_processed": 200, "n_errors": 0, "complete": True}
            self.files[name + "/config.json"] = config_bytes
            self.files[name + "/predictions.jsonl"] = "".join(json.dumps(p) + "\n" for p in predictions).encode()
            self.files[name + "/run_meta.json"] = json.dumps(meta).encode()
            self.files[name + "/errors.jsonl"] = b""
            technical.append({"experiment_id": name, "threshold": threshold, "min_area": area,
                              "n_expected": 200, "n_processed": 200, "n_errors": 0, "complete": True,
                              "total_predicted_boxes": index, "mean_elapsed_ms": 1.0,
                              "median_elapsed_ms": 1.0, "manifest_sha256": digest(self.manifest),
                              "config_sha256": config_hash})
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(technical[0])); writer.writeheader(); writer.writerows(technical)
        self.files["summary.csv"] = stream.getvalue().encode()

    def record(self, sid):
        # Synthetic data exercise real-mode metadata validation without a detector.
        return {"schema_version": "1.0", "sample_id": sid, "split": "val", "is_mock": False,
                "width": 640, "height": 640}

    def package(self):
        sums = "".join(hashlib.sha256(content).hexdigest() + "  " + name + "\n"
                       for name, content in self.files.items())
        with zipfile.ZipFile(self.archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, content in self.files.items(): bundle.writestr(name, content)
            bundle.writestr("SHA256SUMS.txt", sums)

    def run_delivery(self):
        return run_validation(self.archive, self.manifest, self.gt, self.output,
                              manifest_sha256=digest(self.manifest), ground_truth_sha256=digest(self.gt))

    def test_nine_candidates_end_to_end_and_no_overwrite(self):
        self.package()
        originals = digest(self.manifest), digest(self.gt), digest(self.archive)
        result = self.run_delivery()
        self.assertEqual(result["protocol_best"]["threshold"], 60)
        self.assertEqual(result["protocol_best"]["min_area"], 10)
        self.assertFalse(result["test_evaluated"])
        self.assertEqual(len(result["ranking"]), 9)
        self.assertEqual(originals, (digest(self.manifest), digest(self.gt), digest(self.archive)))
        decision_hash = digest(self.output / "decision.json")
        with self.assertRaises(FileExistsError): self.run_delivery()
        self.assertEqual(decision_hash, digest(self.output / "decision.json"))

    def test_missing_prediction_blocks_decision_even_if_other_candidates_are_valid(self):
        name = "candidate-1/predictions.jsonl"
        self.files[name] = b"\n".join(self.files[name].splitlines()[:-1]) + b"\n"
        self.package()
        with self.assertRaisesRegex(ValueError, "preflight blocked"):
            self.run_delivery()
        self.assertFalse((self.output / "decision.json").exists())
        self.assertFalse((self.output / "evaluations").exists())

    def test_non_grid_setting_cannot_be_changed_under_a_valid_hash(self):
        name = "candidate-1/config.json"
        config = json.loads(self.files[name]); config["padding"] = 2
        self.files[name] = json.dumps(config).encode()
        self.package()
        with self.assertRaisesRegex(ValueError, "Non-grid settings"):
            self.run_delivery()
        self.assertFalse((self.output / "decision.json").exists())

    def test_tampered_archive_and_unsafe_paths_are_rejected(self):
        for files, sums, pattern in [({"payload": b"data"}, "0" * 64 + "  payload\n", "hash mismatch"),
                                     ({"payload": b"data"}, "", "cover every"),
                                     ({"../outside": b"data"}, "", "Invalid archive path")]:
            with self.subTest(pattern=pattern):
                with zipfile.ZipFile(self.archive, "w") as bundle:
                    for name, content in files.items(): bundle.writestr(name, content)
                    bundle.writestr("SHA256SUMS.txt", sums)
                with self.assertRaisesRegex(ValueError, pattern):
                    extract_verified(self.archive, self.root / pattern.replace(" ", "_"))
        self.assertFalse((self.root / "outside").exists())


if __name__ == "__main__":
    unittest.main()
