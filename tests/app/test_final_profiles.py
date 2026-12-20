import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import optimized_data as data
from app import team_results as team
from app.final_dashboard import stage_files, read_image


class FinalProfiles(unittest.TestCase):
    def test_presentation_labels(self):
        self.assertEqual([data.LABELS[key] for key in data.EXPERIMENTS],
                         ["K1", "K2", "K3", "Advanced V3", "Advanced V5"])
        self.assertEqual(data.EXPERIMENTS["K3T15"]["config"].name, "K3T15.json")

    def test_mapping(self):
        self.assertEqual(team.KEYS, dict(K1="K1", K2="K2", K3="K3T15",
                                         V3="K1-Advanced-V3", V5="K1-Advanced-V5"))
        self.assertEqual(set(team.KEYS.values()), set(data.EXPERIMENTS))
        self.assertEqual(len({x["predictions"] for x in data.EXPERIMENTS.values()}), 5)
        self.assertEqual(data.CPU.parent.name, "final_benchmark_robustness_v1")

    def test_stage_isolation(self):
        with TemporaryDirectory() as d:
            root = Path(d) / "Örnek"
            (root / "stages").mkdir(parents=True)
            index = root / "stages/stage_index.csv"
            header = "sample_id,stage,path\n"
            with patch.dict(data.EXPERIMENTS, {"A": {"predictions": root / "a"},
                                               "B": {"predictions": root.parent / "b"}}):
                index.write_text(header+"one,binary,stages/ışık.png", encoding="utf8")
                self.assertEqual(stage_files("A")["one"][0][1], root / "stages/ışık.png")
                self.assertEqual(stage_files("B"), {})
                index.write_text(header+"one,binary,../old.png", encoding="utf8")
                with self.assertRaises(ValueError):
                    stage_files("A")

    @unittest.skipUnless(data.CPU.exists(), "Local results required")
    def test_sources(self):
        self.assertEqual(len(team.combined_cpu()), 6)
        self.assertEqual(len(team.combined_robustness()), 18)
        scores = {r["method"]: round(float(r["f1"])*100, 2)
                  for r in team.combined_summary() if float(r["iou_threshold"]) == .5}
        self.assertEqual(scores, {"K1":65.64, "K2":47.89, "K3T15":51.37,
                                   "K1-Advanced-V3":74.67, "K1-Advanced-V5":81.20,
                                   "YOLO11n":93.87})
        for method in data.EXPERIMENTS:
            self.assertEqual(len(data.load_predictions(method)), 500)
            for files in stage_files(method).values():
                for _, path in files:
                    self.assertEqual(read_image(path).shape[:2], (640, 640))
