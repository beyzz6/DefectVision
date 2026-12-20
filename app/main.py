"""DefectVision — kayıtlı sonuçlar için sunum paneli.

Kişi 4 — Elif Nur Aydın. Eğitim, çıkarım ve değerlendirme bu modülün
kapsamı dışındadır. Bütün grafikler kayıtlı deney dosyalarından okunur.
"""
import sys
import json
import os
from collections import Counter
from pathlib import Path

import altair as alt
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.data_loader import (
    load_manifest, load_ground_truth, load_predictions, load_summary,
    load_stage_index, load_run_metadata, load_image, get_sample_ids,
)
from app.presentation_data import (
    CLASS_NAMES, BOX_CLASS_NAMES, CONDITIONS, ROBUST_CONDITIONS, STAGE_NAMES,
    name_method, name_class, number, pct, decimal, count, mode_records,
    exact_method, metric_rows, stage_root_for, ordered_stages, profile_key,
    default_profiles, merge_profile, same_scope,
)
from app.visualization import draw_comparison, draw_boxes

SETTINGS_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "DefectVision"
SETTINGS_FILE = SETTINGS_DIR / "ui_settings.json"
REPORTS = ROOT / "reports/results"
DATA_REPORTS = REPORTS / "data_evaluation"
YOLO_REPORTS = REPORTS / "yolo"
PAGES = ["Genel bakış", "PCB inceleme", "Klasik yöntemler", "Performans",
         "YOLO analizi", "Dayanıklılık", "Hata analizi"]
PATH_FIELDS = {
    "data_root": "Veri kök dizini",
    "manifest_path": "Manifest CSV",
    "gt_path": "Ground truth JSONL",
    "classical_path": "Klasik tahmin JSONL",
    "yolo_path": "YOLO tahmin JSONL",
    "summary_path": "Yerel Summary CSV (MOCK / yedek kaynak)",
    "metadata_path": "Run metadata JSON",
    "stage_path": "Stage index CSV",
    "stage_root": "Ara görüntü kök dizini",
}
CSS = """
<style>
.stApp { background: #f3f6fa; color: #14283f; }
.block-container { max-width: 1240px; padding-top: 2.4rem; padding-bottom: 2rem; }
[data-testid="stSidebar"] { background: #14273e; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #e2e8f0; }
[data-testid="stSidebar"] [data-testid="stExpander"] { background: #203851; }
[data-testid="stSidebar"] [data-baseweb="select"] { color: #102238; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .2rem 0; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #e1e8f0;
    border-top: 3px solid #2563eb; border-radius: 10px; padding: .85rem 1rem; }
[data-testid="stMetricValue"] { font-size: 1.65rem; }
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
[data-testid="stImage"] img { border: 1px solid #dce5ee; border-radius: 8px; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 11px; }
.dv-header { background: #14273e; color: #fff; border-radius: 13px;
    padding: 22px 27px; margin-bottom: 18px; border-left: 5px solid #38bdf8; }
.dv-header h1 { color: white; font-size: 30px; margin: 0 0 4px 0; padding: 0; }
.dv-header p { color: #cbd5e1; font-size: 14px; margin: 0; }

/* Sunum okunaklilik ayarlari */
.block-container h1 {
    font-size: 34px;
    font-weight: 750;
    color: #102238;
}
.block-container h2 {
    font-size: 25px;
    font-weight: 700;
    color: #14273e;
}
.block-container h3 {
    font-size: 20px;
    font-weight: 650;
}
/* Strong contrast for captions and helper text on the light presentation page. */
.block-container [data-testid="stCaptionContainer"],
.block-container [data-testid="stCaptionContainer"] :is(div, p, span, small),
.block-container [data-testid="stImageCaption"],
.block-container [data-testid="stImageCaption"] :is(div, p, span, small) {
    color: #334155 !important;
    opacity: 1 !important;
    font-size: 15px;
    line-height: 1.6;
}
.block-container [data-testid="stMetricLabel"] p,
.block-container [data-testid="stWidgetLabel"] p {
    color: #334155 !important;
    opacity: 1 !important;
}
[data-testid="stSidebar"] label {
    font-size: 16px;
}
[data-testid="stWidgetLabel"] p {
    font-size: 16px;
    font-weight: 500;
}
.dv-header h1 {
    color: #ffffff;
}

/* Dark sidebar: override the light-page caption color. */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] :is(div, p, span, small),
[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p {
    color: #e2e8f0 !important;
    opacity: 1 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    font-size: 15px;
    line-height: 1.6;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary { color: #f1f5f9 !important; }
[data-testid="stSidebar"] [data-testid="stTextInput"] input { color: #102238; background: #f8fafc; }
</style>
<div class="dv-header"><h1>DefectVision</h1>
<p>PCB kusur tespiti · Klasik görüntü işleme ve YOLO11n · Kayıtlı deney sonuçları</p></div>
"""

def load_settings():
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

def save_settings(settings):
    try:
        SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
        temporary = SETTINGS_FILE.with_suffix(".tmp")
        temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=4), encoding="utf-8")
        temporary.replace(SETTINGS_FILE)
    except OSError as error:
        st.sidebar.warning(f"Ayarlar kaydedilemedi: {error}")

def full_path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p

@st.cache_data(show_spinner=False, max_entries=48)
def cached_file(kind, path, stamp, method="", condition=""):
    loaders = {
        "manifest": load_manifest, "gt": load_ground_truth,
        "summary": load_summary, "stages": load_stage_index, "json": load_run_metadata,
    }
    if kind == "predictions":
        return load_predictions(path, method=method, condition=condition)
    return loaders[kind](path)

def read_file(kind, value, default, quiet=False, **kwargs):
    if not value:
        return default
    path = full_path(value)
    try:
        stat = path.stat()
        return cached_file(kind, str(path), stat.st_mtime_ns, **kwargs)
    except (OSError, ValueError, TypeError, KeyError) as error:
        if not quiet:
            st.warning(f"{path.name}: {error}")
        return default

def report_csv(path):
    return read_file("summary", path, [])
def report_json(path):
    return read_file("json", path, {})

def summary_source(paths, mock):
    if mock:
        return read_file("summary", paths.get("summary_path"), [])
    clean = DATA_REPORTS / "final_clean_test_comparison_2026-12-18.csv"
    robust = DATA_REPORTS / "robustness_result_check_2026-12-18.csv"
    if clean.is_file() and robust.is_file():
        return report_csv(clean) + report_csv(robust)
    if paths.get("summary_path"):
        st.warning("GitHub doğrulama CSV'leri eksik; seçilen yerel Summary CSV okunuyor.")
        return read_file("summary", paths.get("summary_path"), [])
    st.info("Doğrulanmış sonuç CSV'leri bulunamadı.")
    return []

def load_bundle(paths, condition, method, mock=False, quiet=False, stages=True):
    manifest = read_file("manifest", paths.get("manifest_path"), {}, quiet=quiet)
    ids = get_sample_ids(manifest)
    gt = mode_records(read_file("gt", paths.get("gt_path"), {}, quiet=quiet), mock)
    classic = exact_method(mode_records(read_file(
        "predictions", paths.get("classical_path"), {}, quiet=quiet,
        method="classical", condition=condition), mock), method, mock)
    yolo = mode_records(read_file("predictions", paths.get("yolo_path"), {},
                                  quiet=quiet, method="yolo", condition=condition), mock)
    index = read_file("stages", paths.get("stage_path"), [], quiet=True) if stages else []
    root = None
    if index and paths.get("stage_path"):
        root = stage_root_for(full_path(paths["stage_path"]), index,
                              full_path(paths["stage_root"]) if paths.get("stage_root") else None)
    return {"manifest": manifest, "ids": ids, "gt": gt, "classic": classic,
            "yolo": yolo, "stages": index, "stage_root": root, "paths": paths}

def actual_image(bundle, sample_id, field):
    row = bundle["manifest"].get(sample_id)
    if row is None:
        return None, "Bu örnek manifestte bulunmuyor."
    if not bundle["paths"].get("data_root") or not row.get(field):
        return None, "Görüntü yolu eksik."
    try:
        return load_image(row[field], full_path(bundle["paths"]["data_root"])), ""
    except (OSError, ValueError, KeyError) as error:
        return None, str(error)

def successful(record):
    return isinstance(record, dict) and record.get("status", "ok") not in ("error", "failed")

def image_panel(title, img, note="", error=""):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if img is None:
            st.info(error or "Kayıtlı görüntü bulunmuyor.")
        else:
            st.image(img, width=320)
        if note:
            st.caption(note)

def overlay(image, record, kind, gt_boxes, show_gt, show_labels, classical_labels):
    if image is None:
        return None, "Test görüntüsü bulunamadı."
    if record is None:
        return None, "Bu örnek için sonuç üretilmedi."
    if not successful(record):
        return None, "Kayıtlı tahmin bu örnek için hata durumunda."
    try:
        return draw_comparison(image, record["boxes"], kind, gt_boxes=gt_boxes,
                               show_gt=show_gt, show_labels=show_labels,
                               show_classical_labels=classical_labels,
                               class_names=BOX_CLASS_NAMES), ""
    except (ValueError, TypeError, KeyError) as error:
        return None, f"Tahmin gösterilemiyor: {error}"

def box_note(record, unit="kutu"):
    if not successful(record):
        return "Kayıt yok veya başarısız."
    return f"{len(record.get('boxes', []))} {unit}"

def draw_gt_panel(image, gt, show_gt, labels):
    if image is None:
        return None, "Test görüntüsü bulunmuyor."
    if not show_gt:
        return image, ""
    if gt is None:
        return None, "Bu örnek için GT kaydı yok."
    try:
        return draw_boxes(image, gt["boxes"], "gt", show_labels=labels,
                          class_names=BOX_CLASS_NAMES), ""
    except (ValueError, TypeError, KeyError) as error:
        return None, f"GT gösterilemiyor: {error}"

def bar_chart(rows, label, value, title, *, domain=None, suffix="", color="#2563eb", height=None):
    if not rows:
        st.info("Grafik için kayıt bulunamadı.")
        return
    data = [dict(label=str(r[label]), value=number(r[value])) for r in rows
            if r.get(label) is not None and number(r.get(value)) is not None]
    if not data:
        st.info("Grafik için geçerli sayısal değer bulunamadı.")
        return
    chart = alt.Chart(alt.Data(values=data)).mark_bar(color=color, cornerRadiusEnd=4).encode(
        y=alt.Y("label:N", title=None, sort=[d["label"] for d in data], axis=alt.Axis(labelLimit=220)),
        x=alt.X("value:Q", title=title,
                scale=alt.Scale(domain=domain, nice=False) if domain else alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("label:N", title="Yöntem / sınıf"),
                 alt.Tooltip("value:Q", title=title, format=".4f")],
    ).properties(height=height or max(150, len(data) * 39))
    st.altair_chart(chart.configure_axis(labelFontSize=13, titleFontSize=14, labelColor="#334155", titleColor="#334155", gridColor="#DCE4EE").configure_legend(labelFontSize=13, titleFontSize=14, labelColor="#334155", titleColor="#334155"), use_container_width=True, theme=None)

def result_table(rows):
    st.dataframe([{
        "Yöntem": name_method(r.get("method")),
        "Precision": pct(r.get("precision")),
        "Recall": pct(r.get("recall")),
        "Mikro F1": pct(r.get("f1")),
        "Ort. eşleşmiş IoU": decimal(r.get("mean_matched_iou"), 4),
        "TP": count(r.get("tp")), "FP": count(r.get("fp")), "FN": count(r.get("fn")),
        "Durum": "Tamamlandı" if r.get("status") == "complete" else str(r.get("status", "—")),
    } for r in rows], hide_index=True, use_container_width=True)

def cpu_data():
    return report_csv(DATA_REPORTS / "cpu_comparison_2026-12-18.csv")

def cpu_section(cpu):
    st.subheader("Karşılaştırmalı CPU performansı - ilk sürüm")
    if not cpu:
        st.info("Doğrulanmış ortak CPU ölçüm dosyası bulunamadı.")
        return
    table = [{
        "Yöntem": name_method(r.get("method")), "Görüntü": count(r.get("n_images")),
        "Ölçüm": count(r.get("n_measurements")), "Ortalama (ms)": decimal(r.get("mean_ms")),
        "Medyan (ms)": decimal(r.get("median_ms")), "Hesaplanan FPS": decimal(r.get("fps_from_mean"), 2)
    } for r in cpu]
    with st.container(border=True):
        st.dataframe(table, hide_index=True, use_container_width=True)
        bar_chart([{"method": name_method(r.get("method")), "ms": r.get("mean_ms")} for r in cpu],
                  "method", "ms", "Ortalama CPU işlem süresi (ms)", color="#0f766e")
    st.caption("Intel i5-12500H · 16 GB RAM · aynı 30 test görüntüsü · 3 tekrar (90 ölçüm/yöntem) · "
               "5 ısınma çalıştırması · Tek iş parçacığı · Parti boyutu: 1. Okuma ve model yükleme hariç; ön işleme, kusur tespiti ve son işleme dahil. "
               "FPS = 1000 / ortalama ms; uçtan uca video FPS'i değildir. "
               "YOLO güç profili ve klasik yöntemlerin işletim sistemi sürümü ayrı kaydedilmemiştir; fiziksel ölçüm yeniden yapılmadı.")

def performance(rows, mock):
    st.title("Performans")

    if not mock:
        updated_comparison()
        st.subheader("İlk sürüm performans analizi")
        st.caption("İlk sürüme ait F1 ve CPU ölçümleri. Yeni klasik varyantların CPU süreleri henüz doğrulanmadı.")
    st.caption("MOCK · kayıtlı sentetik değerlendirme." if mock else "500 resmî temiz test örneği · sınıftan bağımsız ortak kutu değerlendirmesi.")
    selected = st.radio("IoU eşleştirme eşiği", ["Ana · IoU ≥ 0,50", "Ek · IoU > 0,33"], horizontal=True)
    threshold = 0.5 if selected.startswith("Ana") else 0.33
    selected_rows = metric_rows(rows, "clean", threshold, mock)
    if not selected_rows:
        st.info("Seçilen eşik için kayıtlı temiz test sonucu yok.")
    else:
        if threshold == 0.33:
            st.info("Ek eşik duyarlılık analizi içindir; ana sonuç yerine kullanılmaz.")
        result_table(selected_rows)
        f1_values = [{"method": name_method(r.get("method")), "f1": number(r.get("f1"))}
                     for r in selected_rows]
        st.subheader("Mikro F1")
        bar_chart(f1_values, "method", "f1", "Mikro F1 (0–1)", domain=[0, 1])

        classical_f1 = [
            row for row in f1_values
            if row["method"] in ("K1", "K2", "K3-Closing")
            and row["f1"] is not None
        ]

        if classical_f1:
            with st.container(border=True):
                st.markdown("**Klasik yöntemlerin yakınlaştırılmış karşılaştırması**")
                upper = max(row["f1"] for row in classical_f1)
                bar_chart(
                    classical_f1,
                    "method",
                    "f1",
                    "Mikro F1 - klasik yöntemler",
                    domain=[0, max(upper * 1.15, 0.001)],
                    color="#64748b"
                )
                st.caption("Grafik, klasik yöntemler arasındaki farkları göstermek için yakınlaştırılmıştır.")

        st.caption("Yüzdeler dört ondalıkla gösterilir; özgün CSV değerleri değişmez.")
        with st.expander("Kusur tespit süreleri - ayrı test ölçümleri", expanded=False):
            timings = [{"Yöntem": name_method(r.get("method")),
                        "Ortalama tespit (ms)": decimal(r.get("mean_ms")),
                        "Medyan tespit (ms)": decimal(r.get("median_ms"))} for r in selected_rows]
            st.dataframe(timings, hide_index=True, use_container_width=True)
            bar_chart([{"method": name_method(r.get("method")), "ms": r.get("mean_ms")} for r in selected_rows],
                      "method", "ms", "Kusur tespit süresi (ms)", color="#64748b")
            st.caption("Bu süreler ortak CPU performans ölçümlerinden ayrı değerlendirilmelidir.")
    if not mock:
        cpu_section(cpu_data())

def overview(rows, mock, settings, defaults):
    st.title("Genel bakış")
    if mock:
        st.warning("MOCK modunda gerçek deney özetleri gösterilmez. Gerçek sonuçları seçin.")
        return
    st.markdown("DefectVision, PCB üzerindeki altı görünür kusur türünü **referanslı klasik görüntü işleme** "
                "ve **tek görüntüden çalışan YOLO11n** ile tespit etme başarısı ve CPU gecikmesi açısından karşılaştırır.")
    clean_paths = merge_profile(defaults, settings, "clean", "K3")
    manifest = read_file("manifest", clean_paths.get("manifest_path"), {}, quiet=True)
    split_counts = Counter(row.get("split") for row in manifest.values()) if manifest else {}
    cols = st.columns(4)
    for col, label, key, declared in zip(cols[:3], ["Eğitim", "Doğrulama", "Resmî test"],
                                         ["train", "val", "test"], [800, 200, 500]):
        col.metric(label, split_counts.get(key, "—") if manifest else declared)
    cols[3].metric("Kusur türü", len(CLASS_NAMES))
    st.caption("DeepPCB · 1.500 görüntü çifti · 640 × 640 piksel. "
               + ("Sayılar yerel manifestten okundu." if manifest else "Sayılar dondurulmuş proje protokolünden; yerel manifest bulunamadı."))
    st.markdown("#### Altı kusur türü")
    cols = st.columns(3)
    for i, title in CLASS_NAMES.items():
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(f"**{title}**")
    updated_comparison()
    with st.expander('Başlangıç yöntemleri: Başarı ve işlem süresi', expanded=False):
        st.caption("Bu ölçümler ilk yöntem sürümlerine aittir.")
        st.subheader("Başarı ve hız")
        main_rows = metric_rows(rows, "clean", 0.5)
        cpu = cpu_data()
        cpu_by = {name_method(r.get("method")): r for r in cpu}
        if main_rows:
            st.dataframe([{"Yöntem": name_method(r.get("method")),
                           "Mikro F1 (IoU ≥ 0,50)": pct(r.get("f1")),
                           "Precision": pct(r.get("precision")),
                           "Recall": pct(r.get("recall")),
                           "Ortak CPU ort. (ms)": decimal(cpu_by.get(name_method(r.get("method")), {}).get("mean_ms"))}
                          for r in main_rows], use_container_width=True, hide_index=True)
        l, r = st.columns(2)
        with l:
            with st.container(border=True):
                st.markdown("**Kusur konumu başarısı**")
                bar_chart([{"method": name_method(r.get("method")), "f1": r.get("f1")} for r in main_rows],
                          "method", "f1", "F1 (0–1)", domain=[0, 1])
        with r:
            with st.container(border=True):
                st.markdown("**Ortak CPU gecikmesi**")
                bar_chart([{"method": name_method(r.get("method")), "ms": r.get("mean_ms")} for r in cpu],
                          "method", "ms", "Ortalama (ms)", color="#0f766e")
    st.caption("Klasik yöntem, sağlam referans ile test görüntüsünü; YOLO yalnız test görüntüsünü kullanır. "
            "DeepPCB ön işlenmiş görüntüler içerir. Kontrollü yapay bozulmalar gerçek üretim hattını tamamen temsil etmez.")

def stage_panel(bundle, sample_id, method):
    st.subheader("Kayıtlı işlem aşamaları")
    if method != "K3":
        st.info("Bu teslimde yalnızca K3-Closing için nihai ara görüntüler kayıtlıdır. K1/K2 için K3 görüntüsü gösterilmez.")
        return
    stages = ordered_stages(bundle["stages"], sample_id)
    if not stages:
        st.caption("Bu örnek için kayıtlı işlem görseli bulunmuyor.")
        return
    if bundle["stage_root"] is None:
        st.warning("Stage index mevcut fakat ilgili görüntü yolları doğrulanamadı. Gelişmiş ayarlardan kontrol edin.")
        return
    st.caption(f"Referans → test → mutlak fark → eşikleme → morfoloji. Bu koşulda {len(bundle['stages'])} kayıtlı işlem görseli, "
               f"{len({r.get('sample_id') for r in bundle['stages']})} örnek. Canlı işlem yapılmaz.")
    for start in range(0, len(stages), 3):
        cols = st.columns(3)
        for col, row in zip(cols, stages[start:start+3]):
            with col:
                stage = row.get("stage")
                name = STAGE_NAMES.get(stage, str(stage))
                try:
                    image = load_image(row["path"], bundle["stage_root"])
                    image_panel(name, image)
                except (OSError, ValueError, KeyError) as error:
                    image_panel(name, None, error=str(error))

def sample_picker(bundle, condition, method, prefix):
    ids = bundle["ids"]
    if not ids:
        st.info("Kayıtlı test örneği bulunamadı. Gelişmiş ayarları kontrol edin.")
        return None
    stage_ids = set(row.get("sample_id") for row in bundle["stages"])
    stage_ids.intersection_update(ids)
    if stage_ids and method == "K3":
        only_stages = st.checkbox("Sadece işlem aşaması bulunan örnekler",
                                  key=f"{prefix}_stages_{condition}")
        if only_stages:
            ids = [x for x in ids if x in stage_ids]
    return st.selectbox("PCB örneği", ids, key=f"{prefix}_sample_{condition}_{method}")

def pcb_review(bundle, condition, method, mock):
    st.title("PCB inceleme")

    st.caption("Kayıtlı tahmin kutuları ilk yöntem sürümlerine aittir.")
    overview = st.columns(3)
    overview[0].metric("Test örneği", len(bundle["ids"]))
    overview[1].metric("Klasik tahmin kaydı", len(set(bundle["classic"]) & set(bundle["ids"])))
    overview[2].metric("YOLO tahmin kaydı", len(set(bundle["yolo"]) & set(bundle["ids"])))
    expected = 500 if condition == "clean" else 50
    if not mock and (len(bundle["ids"]) != expected or set(bundle["classic"]) != set(bundle["ids"])
                     or set(bundle["yolo"]) != set(bundle["ids"])):
        st.warning(f"Beklenen kapsam {expected}/{expected}/{expected}. Eksik veya farklı ID kayıtları olabilir; başka örnek kullanılmaz.")
    sample_id = sample_picker(bundle, condition, method, "pcb")
    if sample_id is None:
        return
    toggles = st.columns(3)
    show_gt = toggles[0].checkbox("GT kutularını göster", value=True, key="show_gt")
    labels = toggles[1].checkbox("Kutu etiketleri", value=True, key="show_labels")
    classic_labels = toggles[2].checkbox("Klasik tahmin etiketleri", value=False, key="show_classic_labels", disabled=not labels)
    st.caption("Yeşil: GT · Kırmızı: klasik · Mavi: YOLO. "
               "Klasik kutular sınıf etiketi taşımaz. İngilizce kutu adlarının Türkçe karşılıkları Genel bakış'tadır.")
    if condition in ROBUST_CONDITIONS:
        st.caption("Dayanıklılıkta aynı 50 örneğin tam görüntüsü; tahmin kutuları ortak ROI [8, 8, 632, 632] sonrasıdır.")
    reference, ref_error = actual_image(bundle, sample_id, "reference_path")
    test, test_error = actual_image(bundle, sample_id, "test_path")
    gt = bundle["gt"].get(sample_id)
    gt_boxes = gt.get("boxes", []) if gt else []
    if gt is None:
        st.warning("Seçili örnek için GT kaydı eksik.")
    gt_image, gt_error = draw_gt_panel(test, gt, show_gt, labels)
    classic_record = bundle["classic"].get(sample_id)
    yolo_record = bundle["yolo"].get(sample_id)
    classic_img, classic_error = overlay(test, classic_record, "classical", gt_boxes, show_gt, labels, classic_labels)
    yolo_img, yolo_error = overlay(test, yolo_record, "yolo", gt_boxes, show_gt, labels, classic_labels)
    # Tüm kutular özgün piksel uzayında çizilir, dört görüntü aynı ölçekte sunulur.
    c1, c2 = st.columns(2)
    with c1:
        image_panel("Referans PCB", reference, "Sağlam şablon", ref_error)
    with c2:
        image_panel("Test PCB (GT)", gt_image, box_note(gt, "GT kutusu"), gt_error or test_error)
    c3, c4 = st.columns(2)
    with c3:
        image_panel(f"Klasik · {name_method(method)}", classic_img, box_note(classic_record, "tahmin"), classic_error)
    with c4:
        image_panel("YOLO11n", yolo_img, box_note(yolo_record, "tahmin"), yolo_error)
    with st.expander("YOLO sınıfları ve güven skorları", expanded=False):
        if successful(yolo_record):
            boxes = yolo_record.get("boxes", [])
            if boxes:
                st.dataframe([{"Kusur": name_class(b.get("class_id")),
                               "Güven skoru": decimal(b.get("confidence"), 3),
                               "Kutu (xyxy)": ", ".join(f"{float(v):.2f}" for v in b["bbox"]) if b.get("bbox") else "—"} for b in boxes],
                             hide_index=True, use_container_width=True)
            else:
                st.info("Kayıtlı başarılı tahminde kutu yok.")
        else:
            st.info("Bu örnek için YOLO kaydı yok.")
    stage_panel(bundle, sample_id, method)

def classical_page(bundle, method, condition, mock):
    st.title("Klasik yöntemler")

    st.caption("Aşağıdaki görseller ve kayıtlı parametreler ilk klasik yöntem sürümlerine aittir.")
    with st.expander("Güncellenen klasik yöntemler", expanded=True):
        st.markdown("""
- **Optimize K1:** Toleranslı fark, alan ve geometri filtresi.
- **Optimize K2:** 3×3 Gauss filtresi, fark ve eşikleme.
- **Optimize K3:** Simetrik fark, 5×5 kapama ve açma.
- **Advanced V3:** Çift eşik, kutu genişletme ve şekil filtreleme.
- **Advanced V5:** V3 + düşük yoğunluklu fark bölgelerinin elenmesi (0,19).
        """)
        st.caption('Kaynak: Proje kapsamında geliştirilen klasik yöntemler.')
    st.subheader("İlk sürüm yöntem analizi")
    st.markdown("**K1:** mutlak fark + eşikleme + bağlı bileşenler. **K2:** 3×3 Gauss filtresi ekler. "
                "**K3:** 3×3 morfolojik kapama kullanır.")
    if not mock:
        config_path = ROOT / "configs/classical" / {"K1":"K1.json","K2":"K2.json","K3":"K3-Closing.json"}[method]
        config = report_json(config_path)
        if config:
            cols = st.columns(3)
            cols[0].metric("Seçili ilk sürüm", name_method(method))
            cols[1].metric("Eşik", config.get("threshold", "—"))
            cols[2].metric("Min. alan (px²)", config.get("min_area", "—"))
            with st.expander("Yöntem parametreleri (İlk sürüm)", expanded=False):
                parameter_names = {
                    "variant": "Yöntem",
                    "threshold": "Eşik değeri",
                    "min_area": "Minimum alan (px²)",
                    "connectivity": "Piksel bağlantısı",
                    "padding": "Kutu genişletme (px)",
                    "grayscale": "Gri tonlama",
                    "gaussian_enabled": "Gauss filtresi",
                    "gaussian_kernel": "Gauss çekirdeği",
                    "gaussian_sigma": "Gauss sigma",
                    "morphology_enabled": "Morfolojik işlem",
                    "morphology_operation": "İşlem türü",
                    "morphology_kernel": "Morfoloji çekirdeği",
                    "roi": "ROI"
                }

                def display_parameter(value):
                    if isinstance(value, bool):
                        return "Etkin" if value else "Kapalı"
                    if value is None:
                        return "Tanımlı değil"
                    if isinstance(value, (list, tuple)):
                        return " × ".join(map(str, value))
                    if value == "closing":
                        return "Kapama"
                    if value == "opening":
                        return "Açma"
                    return str(value)

                st.dataframe(
                    [
                        {
                            "Parametre": parameter_names.get(key, key),
                            "Değer": display_parameter(value)
                        }
                        for key, value in config.items()
                    ],
                    hide_index=True,
                    use_container_width=True
                )
        st.subheader("İlk sürüm - Doğrulama · 200 örnek")
        k1 = report_csv(DATA_REPORTS / "k1_validation_2026-12-17.csv")
        k1 = [r for r in k1 if number(r.get("iou_threshold")) == 0.5 and r.get("status") == "complete"]
        if k1:
            plot = [{"label": f"Eşik {r['threshold']} / Alan {r['min_area']}", "f1": r.get("f1")} for r in k1]
            with st.container(border=True):
                st.markdown("**K1 parametre optimizasyonu**")
                bar_chart(plot, "label", "f1", "Mikro F1 (IoU ≥ 0,50)", color="#64748b")
                st.dataframe([{"Eşik": count(r["threshold"]), "Min. alan": count(r["min_area"]),
                               "Mikro F1": pct(r["f1"]), "Recall": pct(r["recall"]),
                               "FP": count(r["fp"])} for r in k1], use_container_width=True, hide_index=True)
        freeze = report_json(REPORTS / "classic/config_freeze.json")
        if freeze.get("validation"):
            candidates = []
            for r in freeze["validation"]:
                eid = r.get("experiment_id", "").lower()
                name = ("K3-Closing" if "closing" in eid else "K3-Opening" if "opening" in eid
                        else "K2" if "k2" in eid else "K1")
                candidates.append({"Aday": name, "f1": r.get("micro_f1"),
                                   "precision": r.get("precision"), "recall": r.get("recall"),
                                   "tp": r.get("tp"), "fp": r.get("fp"), "fn": r.get("fn")})
            with st.container(border=True):
                st.markdown("**Ortak eşik ve alanda aday karşılaştırması**")
                bar_chart(candidates, "Aday", "f1", "Doğrulama mikro F1 (IoU ≥ 0,50)")
                st.dataframe([{"Aday": r["Aday"], "Mikro F1": pct(r["f1"]),
                               "Precision": pct(r["precision"]), "Recall": pct(r["recall"]),
                               "TP": count(r["tp"]), "FP": count(r["fp"]), "FN": count(r["fn"])}
                              for r in candidates], use_container_width=True, hide_index=True)
                st.caption(f"İlk sürüm doğrulama seçimi: {freeze.get('selected', '—')}. {freeze.get('reason', '')}")
                st.caption("İlk sürümün parametreleri testten önce doğrulama kümesiyle seçildi. Sonraki klasik geliştirmeler ilk test sonuçlarından dolaylı olarak etkilenmiştir.")
    sample_id = sample_picker(bundle, condition, method, "classical")
    if sample_id:
        stage_panel(bundle, sample_id, method)

def yolo_page(mock):
    st.title("YOLO11n analizi")
    if mock:
        st.info("Sınıf ve boyut analizi gerçek sonuç modunda kullanılabilir.")
        return
    record = report_json(YOLO_REPORTS / "yolo11n_test_results_001.json")
    classified = record.get("classified", {})
    cols = st.columns(3)
    cols[0].metric("mAP50", pct(classified.get("map50"), 2))
    cols[1].metric("mAP50–95", pct(classified.get("map50_95"), 2))
    cols[2].metric("Güven eşiği", decimal(record.get("operating_confidence"), 2))
    st.caption("YOLO11n test kaydında mAP sınıfları dikkate alır. Ortak mikro F1 yalnız konumu ölçer.")
    if record.get("approval_status") == "unconfirmed":
        st.caption("YOLO11n test kaydında model onayı henüz doğrulanmamış.")
    class_rows = report_csv(YOLO_REPORTS / "yolo11n_test_per_class.csv")
    st.subheader("Sınıf bazında başarı")
    if class_rows:
        st.dataframe([{"Kusur": name_class(r.get("class_name")), "GT": count(r.get("n_gt")),
                       "AP50": pct(r.get("ap50")), "AP50–95": pct(r.get("ap50_95")),
                       "Precision": pct(r.get("precision")), "Recall": pct(r.get("recall"))}
                       for r in class_rows], hide_index=True, use_container_width=True)
        bar_chart([{"class": name_class(r["class_name"]), "ap": r.get("ap50")} for r in class_rows],
                  "class", "ap", "AP50 (0–1)", domain=[0, 1])
    st.subheader("Kusur boyutuna göre konum başarısı")
    sizes = report_csv(YOLO_REPORTS / "yolo11n_test_size_analysis.csv")
    if sizes:
        st.dataframe([{"Boyut": r.get("size_group"), "GT": count(r.get("n_gt")),
                       "TP": count(r.get("tp")), "FN": count(r.get("fn")),
                       "Sınıf uyuşmazlığı": count(r.get("class_mismatch")),
                       "Recall": pct(r.get("recall")), "Ort. alan (px²)": decimal(r.get("mean_area_px2"),2)}
                      for r in sizes], use_container_width=True, hide_index=True)
        bar_chart([{"size": r["size_group"], "recall": r.get("recall")} for r in sizes],
                  "size", "recall", "Konum recall (0–1)", domain=[0,1], color="#0f766e")
        st.caption(f"Boyut sınırları validation GT alanlarından belirlendi: {record.get('area_limits_px2', [])} px². "
                   "Testten boyut eşiği seçilmedi.")
    errors = report_csv(YOLO_REPORTS / "yolo11n_test_error_analysis.csv")
    if errors:
        with st.expander("Sınıf bazında ortak konum değerlendirmesi / hata dağılımı", expanded=False):
            st.dataframe([{"Kusur": name_class(r.get("class_name")), "GT": count(r.get("n_gt")),
                           "TP": count(r.get("tp")), "FN": count(r.get("fn")),
                           "Tahmin sınıfına göre FP": count(r.get("fp_by_predicted_class")),
                           "Sınıf uyuşmazlığı": count(r.get("class_mismatch")),
                           "Konum recall": pct(r.get("recall"))} for r in errors],
                         use_container_width=True, hide_index=True)

def robustness_page(rows, mock, defaults, settings, paths):
    st.title("Dayanıklılık analizi")

    st.caption("Bu deney ilk K3-Closing sürümü ve YOLO11n ile yapılmıştır. Yeni klasik varyantlar için ölçüm mevcut değildir.")
    st.caption("MOCK · sentetik dayanıklılık kayıtları." if mock else
               "Aynı 50 resmî test örneği · aynı ROI [8,8,632,632] · rastgelelik tohumu: 42 · "
               "referans sabit; dönüşümler yalnızca test görüntüsüne uygulanır.")
    threshold = 0.5 if st.radio("Eşleştirme eşiği", ["Ana · IoU ≥ 0,50","Ek · IoU > 0,33"],
                                horizontal=True, key="robust_threshold").startswith("Ana") else 0.33
    selected = [r for condition in ROBUST_CONDITIONS for r in metric_rows(rows, condition, threshold, mock)]
    if not selected:
        st.info("Dayanıklılık sonuçları henüz yüklenmedi.")
        return
    st.dataframe([{"Yöntem": name_method(r.get("method")), "Koşul": CONDITIONS.get(r.get("condition")),
                   "Örnek": count(r.get("n_images")), "Precision": pct(r.get("precision")),
                   "Recall": pct(r.get("recall")), "Mikro F1": pct(r.get("f1")),
                   "TP": count(r.get("tp")), "FP": count(r.get("fp")), "FN": count(r.get("fn"))}
                  for r in selected], use_container_width=True, hide_index=True)
    chart = [{"condition": CONDITIONS[r["condition"]], "method": name_method(r["method"]), "f1": number(r["f1"])}
             for r in selected if number(r.get("f1")) is not None]
    if chart:
        plot = alt.Chart(alt.Data(values=chart)).mark_bar().encode(
            x=alt.X("condition:N", title=None, sort=[CONDITIONS[x] for x in ROBUST_CONDITIONS],
                    axis=alt.Axis(labelAngle=0, labelLimit=200)),
            y=alt.Y("f1:Q", title="Mikro F1 (%)", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0,1], nice=False)),
            color=alt.Color("method:N", title="Yöntem",
                            scale=alt.Scale(domain=["K3-Closing","YOLO11n"], range=["#64748b","#2563eb"])),
            tooltip=["condition:N","method:N",alt.Tooltip("f1:Q",format=".4%")],
        ).properties(height=260)
        if hasattr(alt, "XOffset"):
            plot = plot.encode(xOffset=alt.XOffset("method:N", sort=["K3-Closing","YOLO11n"]))
        else:
            plot = plot.encode(column=alt.Column("method:N", title=None))
        st.altair_chart(plot.configure_axis(labelFontSize=13, titleFontSize=14, labelColor="#334155", titleColor="#334155", gridColor="#DCE4EE").configure_legend(labelFontSize=13, titleFontSize=14, labelColor="#334155", titleColor="#334155"), use_container_width=True, theme=None)
    metadata = read_file("json", paths.get("metadata_path"), {}, quiet=True)
    if not mock and metadata.get("paired_results_verified") is not True:
        # Independent closure records also certify the exact six rows.
        closure = report_json(DATA_REPORTS / "robustness_result_check_2026-12-18.json")
        # No assumption about an undocumented JSON key; local paired metadata is required for drops.
        if closure:
            st.caption("Bağımsız doğrulama kaydı mevcut; yerel eşleşme metadata'sı yüklenemedi.")
    paired = metadata.get("paired_results_verified") is True and metadata.get("status") == "complete" and (
        str(metadata.get("is_mock")).lower() == ("true" if mock else "false"))
    baseline = {r["method"]: number(r["f1"]) for r in selected if r["condition"] == "clean_subset"
                and r.get("status") in ("complete", "ok")}
    if paired:
        drops = []
        for r in selected:
            old = baseline.get(r["method"])
            new = number(r.get("f1"))
            if r["condition"] != "clean_subset" and old is not None and new is not None and r.get("status") in ("complete", "ok"):
                drops.append({"Yöntem": name_method(r["method"]), "Koşul": CONDITIONS[r["condition"]],
                              "Temiz F1": pct(old), "Deney F1": pct(new),
                              "F1 düşüşü (yüzde puan)": f"{(old-new)*100:+.4f}"})
        st.subheader("Temiz alt kümeye göre F1 değişimi")
        st.dataframe(drops, use_container_width=True, hide_index=True)
        st.caption("Pozitif değer düşüş, negatif değer artış demektir. Karşılaştırmalar aynı 50 test örneği üzerinden yapılmıştır.")
    else:
        st.warning("Yerel eşleştirilmiş deney metadata doğrulanmadı; F1 düşüşü gösterilmiyor.")
    st.caption("500 test örneğinin 462'si ROI için uygun, 38'i dışlandı; rastgelelik tohumu: 42 ile 50 seçildi. "
            "Her koşulda 300 GT kutusu. Kaydırmada x/y +3 px ve GT birlikte taşınır; parlaklıkta yalnız piksel ×0,8; "
            "sınır kusurlarına veya gerçek fabrika koşullarına genelleme yapılmaz." if not mock else
            "MOCK sonuçları gerçek deney sonucu değildir.")
    if mock:
        return
    st.subheader("Deney koşullarının görsel karşılaştırması")
    bundles = {c: load_bundle(merge_profile(defaults, settings, c, "K3"), c, "K3", quiet=True, stages=False)
               for c in ROBUST_CONDITIONS}
    if not same_scope([b["ids"] for b in bundles.values()]):
        st.warning("Üç koşulun manifest ID kapsamı eşleşmiyor. Yanlış eşleşme gösterilmeyecek.")
        return
    ids = bundles["clean_subset"]["ids"]
    if len(ids) != 50:
        st.warning(f"Beklenen 50 ortak örnek yerine {len(ids)} bulundu.")
        return
    sample_id = st.selectbox("İncelenecek PCB örneği", ids, key="paired_sample")
    overlay_kind = st.radio("Görüntü katmanı", ["GT", "K3-Closing", "YOLO11n"], horizontal=True)
    cols = st.columns(3)
    for col, condition in zip(cols, ROBUST_CONDITIONS):
        with col:
            b = bundles[condition]
            image, error = actual_image(b, sample_id, "test_path")
            gt = b["gt"].get(sample_id)
            if overlay_kind == "GT":
                result, message = draw_gt_panel(image, gt, True, False)
                note = box_note(gt, "GT kutusu")
            else:
                kind = "classical" if overlay_kind == "K3-Closing" else "yolo"
                pred = b["classic" if kind == "classical" else "yolo"].get(sample_id)
                result, message = overlay(image, pred, kind, gt.get("boxes", []) if gt else [], True, False, False)
                note = box_note(pred)
            image_panel(CONDITIONS[condition], result, note, message or error)

def error_page(mock, defaults, settings):
    st.title("Hata analizi")
    st.caption("Kayitli hata analizi gorsellerinin inceleme onayi henuz dogrulanmamistir.")

    st.caption("İlk K3-Closing sürümüne ait hata analizi.")
    if mock:
        st.info("Hata analizi gerçek sonuçlar için hazırlanmıştır.")
        return
    record = report_json(DATA_REPORTS / "final_joint_error_analysis_2026-12-18.json")
    pairs = record.get("independent_pairs", [])
    fp = record.get("fp_observation")
    if len(pairs) != 3 or not fp:
        st.info("Güncel ortak kapanış kaydı eksik.")
        return
    st.caption("K3-Closing · resmî temiz test · ana IoU ≥ 0,50. Ortak klasik hata analizi kapanış kaydı.")
    cases = [pairs[0], pairs[1], fp, pairs[2]]
    choices = ["TP · iletkenler arası bağlantı", "TP · iletken kopukluğu",
               "FP · kontur boyunca yanlış pozitifler", "FN · yetersiz kutu örtüşmesi"]
    choice = st.selectbox("İncelenecek örnek", range(len(cases)), format_func=lambda i: choices[i])
    case = cases[choice]
    sample_id = case["sample_id"]
    st.markdown(f"**Örnek:** `{sample_id}`")
    bundle = load_bundle(merge_profile(defaults, settings, "clean", "K3"), "clean", "K3", quiet=True)
    image, error = actual_image(bundle, sample_id, "test_path")
    ref, ref_error = actual_image(bundle, sample_id, "reference_path")
    gt = bundle["gt"].get(sample_id)
    pred = bundle["classic"].get(sample_id)
    gt_boxes = gt.get("boxes", []) if successful(gt) else []
    pred_boxes = pred.get("boxes", []) if successful(pred) else []
    if choice == 2:
        cols = st.columns(2)
        cols[0].metric("Görüntüdeki FP", case.get("image_fp_total", "—"))
        cols[1].metric("GT ile kesişmeyen FP", case.get("image_fp_without_gt_intersection", "—"))
        st.warning("Bağımsız kapanış kaydında tek seçilmiş FP'nin indeksi/koordinatı verilmemiştir. "
                   "Aşağıdaki görüntüde örneğe ait tüm kayıtlı K3 ve GT kutuları gösterilir; tek bir FP kutusu seçilmez.")
        rendered, msg = overlay(image, pred, "classical", gt_boxes, True, False, False)
    else:
        i = case["gt_index_zero_based"]
        j = case["prediction_index_zero_based"]
        cols = st.columns(3)
        cols[0].metric("Bağımsız IoU", decimal(case.get("independent_iou"), 6))
        cols[1].metric("GT alanı (px²)", case.get("gt_area_px2", "—"))
        cols[2].metric("Tahmin alanı (px²)", case.get("prediction_area_px2", "—"))
        st.caption(f"GT {i} · tahmin {j} · sıfır tabanlı özgün indeksler · {name_class(case.get('gt_class_id'))}. "
                   f"Ana eşik: {'eşleşti' if case.get('matched_at_main') else 'eşleşmedi'}; "
                   f"ek eşik: {'eşleşti' if case.get('matched_at_secondary') else 'eşleşmedi'}.")
        if image is not None and i < len(gt_boxes) and j < len(pred_boxes) and gt_boxes[i].get("class_id") == case.get("gt_class_id"):
            rendered, msg = overlay(image, {"boxes": [pred_boxes[j]]}, "classical",
                                    [gt_boxes[i]], True, True, False)
        else:
            rendered, msg = None, "Seçili özgün kutu kaydı eksik veya sınıfı uyuşmuyor; başka kutu kullanılmayacak."
    c1,c2 = st.columns(2)
    with c1:
        image_panel("Referans", ref, error=ref_error)
    with c2:
        image_panel("Seçilen kayıt · GT ve K3", rendered, "Yeşil: GT · kırmızı: klasik", msg or error)

    evidence_names = [
        "01_TP_90100059.svg",
        "02_TP_90100009.svg",
        "03_FP_90100059.svg",
        "04_FN_90100010.svg",
    ]

    evidence_root = bundle["stage_root"]
    evidence_file = evidence_root / evidence_names[choice] if evidence_root is not None else None

    with st.expander("Kayıtlı Hata Analizi Kanıtı", expanded=True):
        if evidence_file is not None and evidence_file.is_file():
            try:
                svg = evidence_file.read_text(encoding="utf-8-sig")
                svg = svg[svg.index("<svg"):svg.rindex("</svg>") + 6]
                st.image(svg, use_container_width=True)
            except Exception:
                st.warning("SVG gorseli tarayicida gosterilemedi.")
                st.download_button(
                    "Orijinal kanit gorselini indir",
                    data=evidence_file.read_bytes(),
                    file_name=evidence_file.name,
                    mime="image/svg+xml"
                )
            st.caption(
                "Yontem sahibinin ozgun gorsel kaniti. "
                "Guncel kapanis durumu develop kaydindan okunur."
            )
        else:
            st.info("Bu kanit gorseli bulunamadi.")

    obs = record.get("owner_observations", [])
    if choice < len(obs):
        st.markdown("**Kayıtlı gözlem**")
        st.write(obs[choice])
    st.caption("Görsel yorumlar AI desteklidir. Kontur/hizalama ve morfolojik birleşme gözlemleri kesin fiziksel neden kanıtı değildir. "
               "Özgün kutular, GT ve resmî test sonuçları değişmedi. Durum: ortak hata analizi kapandı; tüm proje kabulü değildir.")

def updated_comparison():
    st.subheader('Karşılaştırmalı yöntem performansı')
    st.caption(
        "DeepPCB | 500 test g\u00f6r\u00fcnt\u00fcs\u00fc | "
        "3.140 ger\u00e7ek kusur | IoU \u2265 0,50"
    )

    methods = [
        "Optimize K1", "Optimize K2", "Optimize K3",
        "Advanced V3", "Advanced V5", "YOLO11n"
    ]

    deep = [65.64, 47.89, 51.37, 74.67, 81.20, 93.87]
    hri = [0.47, 0.18, 35.50, 3.74, 3.69, 0.00]

    results = [
        {
            "method": m,
            "f1": v,
            "label": f"%{v:.2f}".replace(".", ",")
        }
        for m, v in zip(methods, deep)
    ]

    c1, c2, c3 = st.columns(3)
    c1.metric("YOLO11n F1", "%93,87")
    c2.metric("Advanced V5 F1", "%81,20")
    c3.metric("F1 farkı (yüzde puan)", "12,67")

    base = alt.Chart(alt.Data(values=results)).encode(
        x=alt.X(
            "method:N",
            sort=methods,
            title=None,
            axis=alt.Axis(labelAngle=0, labelLimit=160)
        ),
        y=alt.Y(
            "f1:Q",
            title="Mikro F1 (%)",
            scale=alt.Scale(domain=[0, 105])
        )
    )

    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.condition(
            alt.datum.method == "YOLO11n",
            alt.value("#2563eb"),
            alt.value("#0d9488")
        ),
        tooltip=[
            alt.Tooltip("method:N", title="Yontem"),
            alt.Tooltip("f1:Q", title="F1 (%)", format=".2f")
        ]
    )

    labels = base.mark_text(
        dy=-9, fontSize=13, fontWeight="bold",
        color="#14283f"
    ).encode(text="label:N")

    chart = (bars + labels).properties(height=320)

    chart = chart.configure_axis(
        labelColor="#334155",
        titleColor="#334155",
        labelFontSize=12,
        titleFontSize=13,
        gridColor="#dce4ee"
    )

    st.altair_chart(
        chart, use_container_width=True, theme=None
    )

    st.caption(
        'Kaynak: Proje deney sonuçları (ekip tarafından raporlanan).'
    )

    st.caption(
        'Güncel klasik yöntem sonuçları bağımsız kör test niteliğinde değildir. Özgün deney dosyaları henüz doğrulanmamıştır.'
    )

    with st.expander(
        'Veri setleri arası genelleme analizi: HRIPCB',
        expanded=True
    ):
        st.caption(
            "578 g\u00f6r\u00fcnt\u00fc | 13.970 ortak "
            "yama | IoU \u2265 0,50"
        )

        comparison = [
            {
                "Y\u00f6ntem": m,
                "DeepPCB F1": f"%{d:.2f}",
                "HRIPCB F1": f"%{h:.2f}"
            }
            for m, d, h in zip(methods, deep, hri)
        ]

        generalization_data = [
            {"method": m, "dataset": dataset, "f1": value}
            for m, d, h in zip(methods, deep, hri)
            for dataset, value in [("DeepPCB", d), ("HRIPCB", h)]
        ]

        generalization_chart = alt.Chart(
            alt.Data(values=generalization_data)
        ).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("method:N", sort=methods, title=None,
                    axis=alt.Axis(labelAngle=-35, labelOverlap=False, labelLimit=160)),
            xOffset="dataset:N",
            y=alt.Y("f1:Q", title="Mikro F1 (%)",
                    scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "dataset:N",
                title="Veri seti",
                scale=alt.Scale(
                    domain=["DeepPCB", "HRIPCB"],
                    range=["#2563eb", "#0d9488"]
                )
            ),
            tooltip=["method:N", "dataset:N",
                     alt.Tooltip("f1:Q", format=".2f")]
        ).properties(height=280)

        st.altair_chart(
            generalization_chart,
            use_container_width=True
        )

        st.dataframe(
            comparison,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "HRIPCB sonu\u00e7lar\u0131nda en iyi klasik "
            "y\u00f6ntem Optimize K3 (%35,50). "
            "YOLO11n F1 %0,00. Bu fark\u0131n nedeni "
            "tek ba\u015f\u0131na renk veya ezberleme "
            "olarak yorumlanamaz."
        )

        st.caption(
            "Kaynak: Ekip taraf\u0131ndan payla\u015f\u0131lan "
            "d\u0131\u015f veri seti deney sonu\u00e7lar\u0131. "
            "\u00d6zg\u00fcn deney dosyalar\u0131 hen\u00fcz "
            "ba\u011f\u0131ms\u0131z do\u011frulanmad\u0131."
        )

    st.divider()


def main():
    st.set_page_config(page_title="DefectVision | Deney paneli", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    if not st.sidebar.toggle("Ekip paneli · HRIPCB ve profil ayarları", key="team_dashboard"):
        from app.final_dashboard import show as final_show

        final_show()
        return

    defaults = default_profiles(ROOT)
    settings = load_settings()
    original_settings = json.dumps(settings, sort_keys=True, ensure_ascii=False)
    st.sidebar.title("Deney paneli")
    page = st.sidebar.radio("Bölümler", PAGES, index=PAGES.index(settings.get("last_page")) if settings.get("last_page") in PAGES else 0)
    # MOCK is a development-only opt-in; every new presentation session starts real.
    with st.sidebar.expander("Geliştirici modu", expanded=False):
        mock = st.checkbox("Sentetik test (MOCK)", value=False, key="developer_mock_mode")
        st.caption("Yalnız geliştirme ve dosya sözleşmesi testleri içindir. Sunumda gerçek deney sonuçları kullanılır.")
    cond = settings.get("last_condition", "clean")
    condition = st.sidebar.selectbox("Deney koşulu", list(CONDITIONS),
                                     index=list(CONDITIONS).index(cond) if cond in CONDITIONS else 0,
                                     format_func=CONDITIONS.get)
    methods = ["K1", "K2", "K3"]
    if condition == "clean" or mock:
        last_method = settings.get("last_classical", "K3")
        method = st.sidebar.selectbox("Klasik yöntem", methods,
                                       index=methods.index(last_method) if last_method in methods else 2,
                                       format_func=name_method, key="classic_selection")
    else:
        method = "K3"
        st.sidebar.caption("Dayanıklılık: validation ile seçilmiş K3-Closing ve YOLO.")
    mode_key = profile_key(condition, method, mock)
    base_paths = merge_profile(defaults, settings, condition, method, mock)
    with st.sidebar.expander("Gelişmiş ayarlar", expanded=False):
        st.caption("Yollar proje köküne göre göreli olabilir. Ayarlar bu bilgisayarda saklanır.")
        if st.button("Bu profilin yollarını sıfırla", key=f"reset_{mode_key}"):
            settings.pop(mode_key, None)
            save_settings(settings)
            for field in PATH_FIELDS:
                st.session_state.pop(f"{mode_key}_{field}", None)
            st.rerun()
        paths = {field: st.text_input(label, value=base_paths.get(field,""),
                                      key=f"{mode_key}_{field}")
                 for field,label in PATH_FIELDS.items()}
    settings[mode_key] = paths
    settings["last_page"] = page
    settings["last_mode"] = "MOCK" if mock else "Gerçek sonuçlar"
    settings["last_condition"] = condition
    if condition == "clean" or mock:
        settings["last_classical"] = method
    if json.dumps(settings, sort_keys=True, ensure_ascii=False) != original_settings:
        save_settings(settings)
    if mock:
        st.warning("MOCK — sentetik test verileri, gerçek deney sonucu değildir.")
        if not any(paths.get(field) and full_path(paths[field]).is_file()
                   for field in ("manifest_path", "summary_path")):
            st.info("Bu bilgisayarda sentetik demo dosyaları bağlı değil. "
                    "Gelişmiş ayarlardan MOCK manifest/summary yollarını tanımlayın veya "
                    "Geliştirici modu içindeki MOCK seçimini kapatarak gerçek sonuçlara dönün.")
            return
    rows = summary_source(paths, mock) if page in ("Genel bakış","Performans","Dayanıklılık") else []
    if page == "Genel bakış":
        overview(rows, mock, settings, defaults)
    elif page == "PCB inceleme":
        pcb_review(load_bundle(paths, condition, method, mock), condition, method, mock)
    elif page == "Klasik yöntemler":
        classical_page(load_bundle(paths, condition, method, mock), method, condition, mock)
    elif page == "Performans":
        performance(rows, mock)
    elif page == "YOLO analizi":
        yolo_page(mock)
    elif page == "Dayanıklılık":
        robustness_page(rows, mock, defaults, settings, paths)
    elif page == "Hata analizi":
        error_page(mock, defaults, settings)
    st.divider()
    st.caption("DefectVision · Salt okunur kayıtlı deney paneli · Yeni çıkarım/eğitim yapılmaz.")

if __name__ == "__main__":
    main()
