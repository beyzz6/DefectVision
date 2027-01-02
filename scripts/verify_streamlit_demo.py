"""Check the unpacked DefectVision demo using only recorded data."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import final_dashboard as ui
from app import optimized_data as data
from app import team_results as team
from app.configure_ui import rel_member


LABELS = {
    "K1": "K1", "K2": "K2", "K3T15": "K3",
    "K1-Advanced-V3": "Advanced V3", "K1-Advanced-V5": "Advanced V5",
    "YOLO11n": "YOLO11n",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_image(path, shape):
    check(path.resolve().is_relative_to(ROOT), f"Paket dışında görüntü: {path}")
    check(ui.read_image(path).shape[:2] == shape, f"Görüntü boyutu uyuşmuyor: {path}")


def check_package():
    profile = ROOT / "demo_profile.json"
    checks = ROOT / "SHA256SUMS.txt"
    if not profile.exists() and not checks.exists():
        return
    check(profile.is_file() and checks.is_file(), "Paket profili veya bütünlük listesi eksik.")
    files = set()
    for line in checks.read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / rel_member(name)
        check(path.resolve().is_relative_to(ROOT) and name not in files, name)
        with path.open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() == digest, name)
        files.add(name)
    settings = json.loads(profile.read_bytes())
    for key, paths in settings["methods"].items():
        check(LABELS[key] == paths["label"], key)
        for field in ("config", "summary", "predictions", "stages"):
            if field in paths:
                check(paths[field] in files, paths[field])
    check(set(settings["methods"]) == set(LABELS), "Profil eksik.")
    print(f"{len(files)} paket dosyasının SHA256 değeri doğrulandı.")


def check_records():
    check(ui.LABELS == LABELS, "Görünen yöntem adlarını kontrol edin.")
    rows = [r for r in data.read_csv(data.MANIFEST) if r["split"] == "test"]
    ids = {r["sample_id"] for r in rows}
    check(len(rows) == len(ids) == 500, "Manifestte 500 farklı test örneği bekleniyor.")
    gt = data.read_jsonl(data.GROUND_TRUTH)
    check({k for k, v in gt.items() if v["split"] == "test"} == ids, "GT kimlikleri uyuşmuyor.")
    check(sum(len(gt[k]["boxes"]) for k in ids) == 3140, "GT kutu sayısı uyuşmuyor.")
    for row in rows:
        for key in ("reference_path", "test_path"):
            check_image(ui.DATA_ROOT / rel_member(row[key]), (int(row["height"]), int(row["width"])))
    print("500 PCB çifti ve 3.140 GT kutusu doğrulandı.")

    summaries = team.combined_summary()
    expected = Counter((k, t) for k in LABELS for t in (0.50, 0.33))
    check(Counter((r["method"], float(r["iou_threshold"])) for r in summaries) == expected,
          "Test sonuçlarında yöntem veya IoU kapsamı eksik.")
    images = set()
    for key, label in LABELS.items():
        pred = team.yolo_predictions() if key == "YOLO11n" else data.load_predictions(key)
        check(set(pred) == ids, f"{label} tahmin kimlikleri uyuşmuyor.")
        count = sum(len(r["boxes"]) for r in pred.values())
        for r in summaries:
            if r["method"] == key:
                check_metrics(r, count, 3140)
        if key == "YOLO11n":
            continue
        files = ui.stage_files(key)
        check(len(files) == 3 and files.keys() <= ids, f"{label} aşama kimlikleri uyuşmuyor.")
        names = {"reference_gray", "test_gray", "difference", "binary"}
        if key == "K3T15":
            names.add("cleaned")
        for sid, stages in files.items():
            check({name for name, _ in stages} == names and len(stages) == len(names),
                  f"{label} / {sid} aşama dizini eksik veya yinelenmiş.")
            for _, path in stages:
                check_image(path, (640, 640))
                images.add(path.resolve())
    check(len(images) == 63, "63 ayrı ara görüntü bulunamadı.")
    print("6 yöntem, 3.000 tahmin kaydı ve 63 ara görüntü doğrulandı.")


def check_metrics(row, predictions, total):
    t, p, n = (int(row[k]) for k in ("tp", "fp", "fn"))
    check(t + p == predictions and t + n == total, "Kutu sayıları uyuşmuyor.")
    for key, expected in (("precision", t / predictions), ("recall", t / total),
                          ("f1", 2 * t / (predictions + total))):
        check(math.isclose(float(row[key]), expected), f"{row['method']} {key}")


def check_charts():
    cpu = team.combined_cpu()
    check(set(cpu.method) == set(LABELS) and (cpu.n == 90).all(), "CPU kapsamı eksik.")
    check(all(math.isfinite(x) and x > 0 for field in ("mean_ms", "median_ms", "fps_from_mean")
              for x in cpu[field]), "CPU ölçümlerini kontrol edin.")
    robust = team.combined_robustness()
    check(len(robust) == 18 and set(robust.method) == set(LABELS.values())
          and robust.f1.between(0, 1).all(), "Dayanıklılık kayıtları eksik.")
    for row in robust.to_dict("records"):
        check_metrics(row, row["tp"] + row["fp"], 300)
    for name in ("test_per_class", "test_size_analysis", "test_error_analysis"):
        check(data.read_csv(team.REPORTS / f"yolo11n_{name}.csv"), f"YOLO kaydı boş: {name}")
    check((team.REPORTS / "yolo11n_test_results_001.json").is_file(), "YOLO özeti eksik.")

    comparison = data.read_csv(data.TRAINVAL / "comparison.csv")
    v5 = [r for r in comparison if r["method"] == "V5"]
    folds = [f"fold{i}" for i in range(1, 6)]
    check(len(v5) == 1 and all(0 <= float(v5[0][k]) <= 1 for k in folds + ["mean", "sd", "f1"]),
          "V5 grup sonuçları eksik.")
    abl = data.read_csv(data.TRAINVAL / "ablation.csv")
    variants = [f"A{i}" for i in range(8)] + ["joint"]
    check(Counter((r["variant"], r["fold"]) for r in abl) ==
          Counter((v, f) for v in variants for f in folds), "Ablasyon kapsamı eksik.")
    sens = data.read_csv(data.TRAINVAL / "sensitivity.csv")
    sens += data.read_csv(data.TRAINVAL / "sensitivity_addendum_v1.csv")
    check(len({(r["parameter"], float(r["value"])) for r in sens}) == 46,
          "Duyarlılık kapsamı eksik.")
    print("CPU, dayanıklılık, YOLO ve V5 kararlılık grafiği kaynakları doğrulandı.")


def check_pages():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=45).run()
    pages = [name for name in ui.PAGES if name != "Canlı kusur tespiti"]
    check(len(pages) == 8, "Sekiz sonuç sayfası bekleniyor.")
    for page in pages:
        app.sidebar.radio[0].set_value(page).run()
        check(not app.exception and not app.error and not app.warning,
              f"{page} sayfasında hata veya uyarı var.")
        if page == "PCB inceleme":
            check(app.selectbox[0].options == list(LABELS.values()), "PCB yöntem listesi hatalı.")
            for key, label in LABELS.items():
                app.selectbox[0].set_value(key).run()
                check(not app.exception and not app.error and not app.warning
                      and len(app.get("imgs")) >= 4, f"{label} PCB görüntüleri yüklenemedi.")
        if page == "Klasik yöntemler":
            for key in data.EXPERIMENTS:
                app.selectbox[0].set_value(key).run()
                check(not app.error and not app.exception and len(app.get("imgs")) >= 4, key)
        if page == "Genel bakış":
            for cutoff in (0.33, 0.5):
                app.radio(key="overview_iou").set_value(cutoff).run()
                check(not app.error and not app.exception, f"IoU {cutoff}")
        print(f"Sayfa doğrulandı — {page}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", action="store_true", help="Streamlit ekranlarını da doğrula")
    args = parser.parse_args()
    check_package()
    check_records()
    check_charts()
    if args.pages:
        check_pages()
