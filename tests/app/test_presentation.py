"""Sunum paneli: gerçek kayıtları değiştirmeyen veri eşleme testleri."""
import tempfile
import unittest
from pathlib import Path
from app.presentation_data import (
    name_method, name_class, pct, metric_rows, mode_records, exact_method,
    profile_key, merge_profile, same_scope, ordered_stages, stage_root_for,
    default_profiles,
)

class TestPresentation(unittest.TestCase):
    def test_labels_and_low_values(self):
        self.assertEqual(name_method("K3"), "K3-Closing")
        self.assertIn("mousebite", name_class(2))
        self.assertIn("open", name_class("open"))
        self.assertEqual(pct(0.004517866673286251), "%0.4518")
        self.assertEqual(pct(""), "—")

    def test_threshold_and_mock_are_not_mixed(self):
        common = {"method":"K3", "condition":"clean","split":"test", "is_mock":"False"}
        rows = [
            {**common, "iou_threshold":"0.5"},
            {**common, "iou_threshold":"0.33"},
            {**common, "iou_threshold":"0.5", "is_mock":"True"},
            {**common, "iou_threshold":"0.5", "condition":"shift3"},
        ]
        self.assertEqual(metric_rows(rows, "clean", 0.5), [rows[0]])
        self.assertEqual(metric_rows(rows, "clean", 0.33), [rows[1]])
        self.assertEqual(metric_rows(rows, "clean", 0.5, mock=True), [rows[2]])

    def test_exact_method_and_mode(self):
        rows = {"a":{"method":"K3","is_mock":False}, "b":{"method":"K1","is_mock":False},
                "c":{"method":"K3","is_mock":True}}
        self.assertEqual(set(exact_method(mode_records(rows, False), "K3")), {"a"})
        self.assertEqual(set(exact_method(mode_records(rows, False), "K1")), {"b"})

    def test_profiles_do_not_reuse_wrong_classical_file(self):
        defaults = default_profiles(Path("/project"))
        settings = {"real_clean":{"classical_path":"my-k3.jsonl"},
                    "real_shift3":{"test":"ignored","data_root":"other-root"}}
        self.assertEqual(profile_key("clean","K3"), "real_clean")
        self.assertEqual(profile_key("clean","K1"), "real_clean_K1")
        k1 = merge_profile(defaults, settings, "clean", "K1")
        self.assertIn("clean-test-K1-v1", k1["classical_path"])
        self.assertEqual(merge_profile(defaults,settings,"clean","K3")["classical_path"], "my-k3.jsonl")
        self.assertEqual(merge_profile(defaults,settings,"shift3","K3")["data_root"], "other-root")

    def test_same_scope(self):
        self.assertTrue(same_scope([["b","a"],["a","b"],["a","b"]]))
        self.assertFalse(same_scope([["a"],["b"],["a"]]))
        self.assertFalse(same_scope([[],[],[]]))

    def test_stage_order_never_substitutes_other_sample(self):
        rows = [{"sample_id":"a","stage":"cleaned"},{"sample_id":"b","stage":"binary"},
                {"sample_id":"a","stage":"reference_gray"},{"sample_id":"a","stage":"difference"}]
        self.assertEqual([r["stage"] for r in ordered_stages(rows,"a")],
                         ["reference_gray","difference","cleaned"])
        self.assertEqual(ordered_stages(rows,"missing"), [])

    def test_stage_root_checks_actual_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            stage=root/"stages"
            (stage/"901").mkdir(parents=True)
            (stage/"901/binary.png").touch()
            index=stage/"stage_index.csv"
            rows=[{"path":"901/binary.png"}]
            self.assertEqual(stage_root_for(index, rows, root), stage)
            self.assertIsNone(stage_root_for(index,[{"path":"missing.png"}],root))

if __name__ == "__main__":
    unittest.main()
