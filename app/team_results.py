import json
import pandas as pd

from app.optimized_data import (
    ROOT, LABELS, CPU, ROBUSTNESS, MANIFEST,
    read_csv, read_jsonl, load_test_summary,
)

YOLO = ROOT / "artifacts/ui_delivery/yolo_verified_v1"
REPORTS = ROOT / "reports/results/yolo"


def combined_summary():
    rows = load_test_summary()

    yolo = [
        dict(r, method="YOLO11n")
        for r in read_csv(YOLO / "summary.csv")
        if r["status"] == "complete"
        and r["is_mock"].lower() == "false"
        and r["split"] == "test"
        and r["condition"] == "clean"
        and int(r["n_images"]) == 500
        and int(r["n_gt"]) == 3140
    ]

    if len(yolo) != 2:
        raise ValueError("YOLO11n test özetleri eksik.")
    return rows + yolo


def yolo_predictions():
    rows = read_jsonl(YOLO / "predictions.jsonl")

    expected = {
        r["sample_id"]
        for r in read_csv(MANIFEST)
        if r["split"] == "test"
    }

    if (len(rows) != 500 or set(rows) != expected or
            any(r["method"] != "yolo" or r["split"] != "test" or r["condition"] != "clean"
                or r["is_mock"] for r in rows.values())):
        raise ValueError("YOLO11n temiz test örnekleri uyuşmuyor.")

    return rows


KEYS = {"K1": "K1", "K2": "K2", "K3": "K3T15",
        "V3": "K1-Advanced-V3", "V5": "K1-Advanced-V5"}


def combined_cpu():
    rows = []
    for r in read_csv(CPU):
        rows.append(dict(method=KEYS[r["method"]], mean_ms=float(r["mean"]),
                         median_ms=float(r["median"]), fps_from_mean=float(r["fps"]),
                         n=int(r["n"])))
    audit = json.loads((REPORTS / "yolo11n_cpu_results_001.json").read_bytes())["team_audit"]
    if (audit["status"] != "passed" or len(rows) != 5 or
            {r["method"] for r in rows} != set(KEYS.values())):
        raise ValueError("CPU yöntem kayıtları eksik.")
    stats = audit["statistics"]
    rows.append(dict(method="YOLO11n", mean_ms=stats["mean_ms"], median_ms=stats["median_ms"],
                     fps_from_mean=stats["fps"], n=audit["protocol"]["measured_calls_per_method"]))
    if any(r["n"] != 90 for r in rows):
        raise ValueError("CPU ölçüm sayısı beklenenden farklı.")
    return pd.DataFrame(rows)


def combined_robustness():
    rows = []
    for r in read_csv(ROBUSTNESS):
        rows.append(dict(r, method=LABELS[KEYS[r["method"]]]))
    for r in read_csv(REPORTS / "yolo11n_robustness_comparison.csv"):
        if (float(r["iou_threshold"]) == .5 and r["status"] == "complete"
                and r["is_mock"].lower() == "false" and int(r["n_images"]) == 50
                and int(r["n_gt"]) == 300):
            rows.append(dict(r, method="YOLO11n"))
    df = pd.DataFrame(rows)[["method","condition","tp","fp","fn","precision","recall","f1"]]
    for col in df.columns[2:]:
        df[col] = pd.to_numeric(df[col])
    expected = {(m,c) for m in [*LABELS.values(), "YOLO11n"]
                for c in ("clean_subset", "shift3", "brightness80")}
    if (len(df) != 18 or set(zip(df.method, df.condition)) != expected
            or (df.tp + df.fn != 300).any()):
        raise ValueError("Dayanıklılık koşulları veya GT kapsamı eksik.")
    clean = df[df.condition == "clean_subset"].set_index("method").f1
    df["loss_pp"] = (df.method.map(clean) - df.f1) * 100
    return df
