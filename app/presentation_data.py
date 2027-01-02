"""Salt okunur sunum paneli yardımcıları. Elif Nur Aydın."""
from pathlib import Path
import math

CLASS_NAMES = {
    0: "Açık devre (open)", 1: "Kısa devre (short)",
    2: "Kenar oyuntusu (mousebite)", 3: "Çıkıntı (spur)",
    4: "Fazla bakır (copper)", 5: "Delik (pin-hole)",
}
# OpenCV Hershey fontunda Türkçe karakterler desteklenmez.
# Kutularda özgün, ASCII DeepPCB sınıf adları; tabloda Türkçe karşılıkları.
BOX_CLASS_NAMES = {
    0: "open", 1: "short", 2: "mousebite", 3: "spur", 4: "copper", 5: "pin-hole",
}
METHOD_NAMES = {"K1": "K1", "K2": "K2", "K3": "K3-Closing", "yolo": "YOLO11n",
                "classical": "Klasik", "K3-Closing": "K3-Closing", "YOLO11n": "YOLO11n"}
CONDITIONS = {
    "clean": "Temiz test (500)",
    "clean_subset": "Temiz alt küme",
    "shift3": "3 px kaydırma",
    "brightness80": "%80 parlaklık",
}
ROBUST_CONDITIONS = ("clean_subset", "shift3", "brightness80")
STAGE_ORDER = ("reference_gray", "test_gray", "difference", "binary", "cleaned")
STAGE_NAMES = {
    "reference_gray": "Referans", "test_gray": "Test", "difference": "Mutlak fark",
    "binary": "Eşikleme", "cleaned": "Morfoloji",
}
METHOD_RUNS = {"K1": "clean-test-K1-v1", "K2": "clean-test-K2-v1", "K3": "clean-test-K3-closing-v1"}

def name_method(value):
    return METHOD_NAMES.get(value, str(value or "—"))

def name_class(value):
    try:
        return CLASS_NAMES.get(int(value), f"Bilinmeyen sınıf ({value})")
    except (TypeError, ValueError):
        for key, name in BOX_CLASS_NAMES.items():
            if value == name:
                return CLASS_NAMES[key]
        return str(value or "—")

def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None

def pct(value, digits=4):
    value = number(value)
    return "—" if value is None else f"%{value * 100:.{digits}f}"

def decimal(value, digits=3):
    value = number(value)
    return "—" if value is None else f"{value:.{digits}f}"

def count(value):
    value = number(value)
    return "—" if value is None else int(value)

def is_real(record):
    return str(record.get("is_mock", "")).lower() == "false"

def mode_records(records, mock):
    wanted = "true" if mock else "false"
    return {k: r for k, r in records.items()
            if str(r.get("is_mock", "")).lower() == wanted}

def exact_method(records, method, mock=False):
    allowed = {method} if not mock else {method, "classical"}
    return {k: r for k, r in records.items() if r.get("method") in allowed}

def metric_rows(rows, condition, threshold, mock=False):
    wanted = "true" if mock else "false"
    return [r for r in rows if r.get("condition") == condition and r.get("split") == "test"
            and number(r.get("iou_threshold")) == threshold
            and str(r.get("is_mock", "")).lower() == wanted]

def stage_root_for(index_path, rows, preferred=None):
    """Index satırlarını gerçek dosyalarla eşleştirir; olmayan kökü varsaymaz."""
    if not rows:
        return None
    index_path = Path(index_path)
    candidates = ([Path(preferred)] if preferred else []) + [index_path.parent, index_path.parent.parent]
    for root in candidates:
        if all(r.get("path") and (root / r["path"]).is_file() for r in rows):
            return root
    return None

def ordered_stages(rows, sample_id):
    def rank(row):
        stage = row.get("stage")
        return STAGE_ORDER.index(stage) if stage in STAGE_ORDER else len(STAGE_ORDER)
    return sorted((r for r in rows if r.get("sample_id") == sample_id), key=rank)

def profile_key(condition, method, mock=False):
    if mock:
        return "mock"
    if condition == "clean" and method != "K3":
        return f"real_clean_{method}"
    return f"real_{condition}"

def default_profiles(root):
    root = Path(root)
    clean = root / "artifacts/clean_test"
    run = root / "artifacts/robustness/robustness_2c9c2feb813145bfbc539b820959881b"
    evaluation = root / "artifacts/robustness/evaluations_real_2c9c2feb"
    meta = evaluation / "combined/run_meta.json"
    common = {
        "data_root": root / "data/raw/DeepPCB-08e98c4db5922613fb97176eb3d6497d48260cb1/PCBData",
        "manifest_path": root / "artifacts/data/frozen_delivery/manifest.csv",
        "gt_path": root / "artifacts/data/frozen_delivery/ground_truth.jsonl",
        "yolo_path": clean / "yolo/predictions.jsonl",
        "summary_path": clean / "ui_summary.csv",
        "metadata_path": meta,
        "stage_path": clean / "classical_stages/artifacts/classic/final_test_evidence/stages/stage_index.csv",
        "stage_root": clean / "classical_stages/artifacts/classic/final_test_evidence",
    }
    result = {}
    for method, directory in METHOD_RUNS.items():
        result[profile_key("clean", method)] = {
            **common, "classical_path": clean / "classical_predictions" / directory / "predictions.jsonl"
        }
    # Metadata explicitly identifies the six prepared prediction files.
    import json
    try:
        info = json.loads(meta.read_text(encoding="utf-8-sig"))
        if info.get("paired_results_verified") is not True or info.get("status") != "complete":
            info = {}
    except (OSError, ValueError, TypeError, AttributeError):
        info = {}
    for condition in ROBUST_CONDITIONS:
        records = {r.get("prediction_kind"): r.get("experiment_id")
                   for r in info.get("evaluations", []) if r.get("condition") == condition}
        slug = condition.replace("_", "-")
        stage = root / f"artifacts/robustness/deliveries/classical/robustness-K3-closing-{slug}-v1"
        def prediction(kind):
            experiment_id = records.get(kind)
            return evaluation / "_prepared" / experiment_id / "predictions_roi.jsonl" if experiment_id else ""
        result[profile_key(condition, "K3")] = {
            "data_root": run, "manifest_path": run / condition / "manifest.csv",
            "gt_path": run / condition / "ground_truth.jsonl", "classical_path": prediction("classical"),
            "yolo_path": prediction("yolo"), "summary_path": common["summary_path"],
            "metadata_path": meta, "stage_path": stage / "stages/stage_index.csv", "stage_root": stage,
        }
    def rel(path):
        if not path:
            return ""
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            return str(path)
    return {key: {k: rel(v) for k, v in fields.items()} for key, fields in result.items()}

def merge_profile(defaults, settings, condition, method, mock=False):
    key = profile_key(condition, method, mock)
    fields = dict(defaults.get(key, {}))
    stored = settings.get(key, {})
    if isinstance(stored, dict):
        fields.update({k: v for k, v in stored.items() if isinstance(v, str)})
    return fields

def same_scope(scopes):
    """Üç koşulun ID kümeleri aynı değilse karşılaştırmaya izin verme."""
    scopes = [set(s) for s in scopes]
    return bool(scopes and scopes[0] and all(s == scopes[0] for s in scopes))
