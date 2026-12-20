import json
import unittest
from pathlib import Path

import numpy as np

from src.classical.detector import detect


class TestDensity(unittest.TestCase):

    def setUp(self):
        self.cfg = json.loads(
            Path("configs/classical/K1.json").read_text()
        )
        self.cfg.update({
            "threshold": 40,
            "min_area": 1,
            "padding": 0
        })

        self.ref = np.zeros((64, 64), dtype=np.uint8)
        self.img = self.ref.copy()

    def boxes(self, density):
        cfg = dict(self.cfg)
        cfg["min_component_density"] = density
        boxes, _ = detect(self.ref, self.img, cfg)
        return boxes

    def test_dense_component_preserved(self):
        self.img[10:20, 10:20] = 255
        self.assertEqual(len(self.boxes(0.19)), 1)

    def test_sparse_component_removed(self):
        for i in range(10, 30):
            self.img[i, i] = 255
        self.assertEqual(len(self.boxes(0.19)), 0)

    def test_filter_disabled(self):
        for i in range(10, 30):
            self.img[i, i] = 255
        self.assertEqual(len(self.boxes(None)), 1)

    def test_negative_density(self):
        with self.assertRaises(ValueError):
            self.boxes(-0.1)

    def test_density_above_one(self):
        with self.assertRaises(ValueError):
            self.boxes(1.1)

    def test_density_boundary(self):
        self.img[10:20, 10:20] = 255
        self.assertEqual(len(self.boxes(1.0)), 1)


if __name__ == "__main__":
    unittest.main()
