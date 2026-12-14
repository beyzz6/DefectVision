"""Contract tests for split selection and the serialized YOLO label."""

import unittest

from src.data.audit_final import Sample
from src.data.export_yolo import decode_label, sample_stem, to_yolo_label
from src.data.prepare import partition


def sample(group, number, split, checksum):
    return Sample(
        f"{group}/{number}", group, "", "", "", split,
        tuple((0, 0, 1, 1, c) for c in range(1, 7)),
        (checksum + "-ref", checksum), (checksum + "-ref", checksum),
    )


class PartitionTests(unittest.TestCase):
    def test_groups_and_test_order_are_preserved_and_test_duplicate_is_excluded(self):
        trainval = [sample("a", 1, "trainval", "shared"), sample("a", 2, "trainval", "a2"),
                    sample("b", 1, "trainval", "b1"), sample("b", 2, "trainval", "b2"),
                    sample("c", 1, "trainval", "c1")]
        test = [sample("z", 2, "test", "shared"), sample("z", 1, "test", "z1")]
        report = {"cross_split_ids": [], "duplicate_images": {
            "file": [{"samples": [{"sample_id": "a/1", "split": "trainval"},
                                  {"sample_id": "z/2", "split": "test"}]}]}}
        assigned, meta = partition(trainval + test, report, {"validation_fraction": .2, "seed": 42})
        self.assertEqual(meta["split_policy"], "group_preserving")
        self.assertEqual(set(meta["excluded_development"]), {"a/1"})
        self.assertEqual([s.sample_id for s, split in assigned if split == "test"], ["z/2", "z/1"])
        self.assertEqual(len({split for s, split in assigned if s.group_id == "b"}), 1)

    def test_same_image_across_groups_stays_in_one_split(self):
        data = [sample("a", 1, "trainval", "shared"), sample("b", 1, "trainval", "shared"),
                sample("c", 1, "trainval", "distinct")]
        report = {"cross_split_ids": [], "duplicate_images": {}}
        assigned, _ = partition(data, report, {"validation_fraction": .2, "seed": 42})
        self.assertEqual(len({split for s, split in assigned if s.group_id in {"a", "b"}}), 1)

    def test_group_fallback_is_deterministic_when_single_group_spans_all_classes(self):
        data = [sample("a", i, "trainval", str(i)) for i in range(5)]
        config = {"validation_fraction": .2, "seed": 42}
        report = {"cross_split_ids": [], "duplicate_images": {}}
        result, meta = partition(data, report, config)
        self.assertEqual(meta["split_policy"], "seeded_sample_fallback")
        self.assertEqual(result, partition(list(reversed(data)), report, config)[0])
        self.assertEqual(sum(split == "val" for _, split in result), 1)


class ExportTests(unittest.TestCase):
    def test_prd_round_trip_and_upper_image_edges(self):
        for bbox in ([409, 394, 435, 422], [639, 639, 640, 640], [0, 0, 640, 640]):
            with self.subTest(bbox=bbox):
                line, error = to_yolo_label({"bbox": bbox, "class_id": 2}, 640, 640)
                self.assertLessEqual(error, .01)
                restored = decode_label(line, 640, 640)
                self.assertEqual(restored["class_id"], 2)
                for expected, actual in zip(bbox, restored["bbox"]):
                    self.assertAlmostEqual(expected, actual, places=5)
        example, _ = to_yolo_label({"bbox": [409, 394, 435, 422], "class_id": 2}, 640, 640)
        self.assertEqual(example, "2 0.65937500 0.63750000 0.04062500 0.04375000")

    def test_invalid_class_and_coordinates_are_rejected(self):
        for class_id, bbox in ((6, [0, 0, 20, 20]), (True, [0, 0, 20, 20]),
                               (0, [1, 1, 1, 2]), (0, [0, 0, 641, 640])):
            with self.subTest(class_id=class_id, bbox=bbox):
                with self.assertRaises(ValueError):
                    to_yolo_label({"bbox": bbox, "class_id": class_id}, 640, 640)

    def test_stem_is_reversible_and_rejects_ambiguous_ids(self):
        self.assertEqual(sample_stem("group20085/20085000").split("__"), ["group20085", "20085000"])
        with self.assertRaises(ValueError):
            sample_stem("group__a/001")


if __name__ == "__main__":
    unittest.main()
