"""DefectVision kayıtlı sonuç görselleştirme arayüzü.

Kişi 4 - Elif Nur Aydın
"""

import sys
import json
import os
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.data_loader import (
    load_manifest,
    load_ground_truth,
    load_predictions,
    load_classical_predictions,
    load_summary,
    load_stage_index,
    load_run_metadata,
    load_image,
    get_sample_ids,
)

from app.visualization import draw_comparison, draw_boxes


SETTINGS_DIR = (
    Path(os.environ.get("LOCALAPPDATA") or Path.home())
    / "DefectVision"
)

SETTINGS_FILE = SETTINGS_DIR / "ui_settings.json"


CONDITIONS = {
    "clean": "Temiz test",
    "clean_subset": "Temiz alt küme",
    "shift3": "3 piksel kaydırma",
    "brightness80": "%80 parlaklık",
}


def load_settings():
    """Kaydedilmiş yerel arayüz ayarlarını okur."""

    if not SETTINGS_FILE.is_file():
        return {}

    try:
        with SETTINGS_FILE.open("r", encoding="utf-8") as file:
            settings = json.load(file)

        if isinstance(settings, dict):
            return settings

        return {}

    except (OSError, ValueError):
        return {}


def save_settings(settings):
    """Arayüz ayarlarını yerel dizine kaydeder."""

    try:
        SETTINGS_DIR.mkdir(parents=True, exist_ok=True)

        temporary_file = SETTINGS_FILE.with_suffix(".tmp")

        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(
                settings,
                file,
                ensure_ascii=False,
                indent=4,
            )

        temporary_file.replace(SETTINGS_FILE)

        return True

    except OSError as error:
        st.warning(f"Ayarlar kaydedilemedi: {error}")
        return False


def read_optional(loader, path, default, **kwargs):
    """Eksik veya hatalı dosyalarda arayüzün kapanmasını önler."""

    if not path.strip():
        return default

    try:
        file_path = Path(path)

        if not file_path.is_absolute():
            file_path = ROOT / file_path

        return loader(file_path, **kwargs)

    except (OSError, ValueError, TypeError, KeyError) as error:
        st.warning(str(error))
        return default


def show_image(path, data_root, caption):
    """Kayıtlı görüntüyü yükler ve arayüzde gösterir."""

    try:
        image = load_image(path, data_root)

        st.image(
            image,
            caption=caption,
            use_container_width=True,
        )

        return image

    except (OSError, ValueError) as error:
        st.warning(str(error))
        return None


def show_prediction(image, record, method, gt_boxes, show_gt):
    """Kayıtlı model tahminlerini görüntüler."""

    if record is None:
        st.info("Sonuç üretilmedi.")
        return

    if image is None:
        st.warning("Test görüntüsü mevcut değil.")
        return

    try:
        boxes = record["boxes"]

        result = draw_comparison(
            image,
            prediction_boxes=boxes,
            method=method,
            gt_boxes=gt_boxes,
            show_gt=show_gt,
        )

        st.image(
            result,
            use_container_width=True,
        )

        st.caption(
            f"Tespit edilen kusur sayısı: {len(boxes)}"
        )

        elapsed = record.get("elapsed_ms")

        if elapsed is not None:
            st.caption(
                f"Kayıtlı işlem süresi: {elapsed} ms"
            )

        if not boxes:
            st.info("Kayıtlı tahminde kusur bulunmuyor.")

        if method == "yolo" and boxes:
            st.dataframe(
                [
                    {
                        "Sınıf": box.get("class_id"),
                        "Güven skoru": box.get("confidence"),
                        "Koordinatlar": box.get("bbox"),
                    }
                    for box in boxes
                ],
                use_container_width=True,
            )

    except (ValueError, TypeError, KeyError) as error:
        st.warning(
            f"Tahmin görüntülenemedi: {error}"
        )


def show_stages(stage_index, sample_id, stage_root):
    """Klasik görüntü işleme aşamalarını gösterir."""

    stages = [
        row
        for row in stage_index
        if row.get("sample_id") == sample_id
    ]

    if not stages:
        st.info(
            "Bu örnek için kayıtlı işlem aşaması bulunmuyor."
        )
        return

    for stage in stages:
        stage_name = stage.get(
            "stage",
            "İşlem aşaması",
        )

        st.markdown(f"**{stage_name}**")

        path = stage.get("path")

        if path:
            show_image(
                path,
                stage_root,
                stage_name,
            )
        else:
            st.warning(
                "Ara görüntünün dosya yolu eksik."
            )


def is_mock_record(record):
    """Kaydın sentetik test verisi olup olmadığını kontrol eder."""

    return str(
        record.get("is_mock", "")
    ).lower() == "true"


def filter_mode(records, mock_mode):
    """Gerçek ve MOCK sonuçlarını birbirinden ayırır."""

    return [
        row
        for row in records
        if is_mock_record(row) == mock_mode
        and str(
            row.get("is_mock", "")
        ).lower() in ("true", "false")
    ]


def show_metrics(summary, condition):
    """Kayıtlı performans metriklerini gösterir."""

    rows = [
        row
        for row in summary
        if row.get("condition") == condition
        and row.get("split") == "test"
        and row.get("iou_threshold") in ("0.5", "0.50")
    ]

    if not rows:
        st.info(
            "Kayıtlı değerlendirme sonucu bulunmuyor."
        )
        return

    fields = [
        "method",
        "precision",
        "recall",
        "f1",
        "mean_matched_iou",
        "mean_ms",
        "median_ms",
        "tp",
        "fp",
        "fn",
        "status",
    ]

    table = [
        {
            field: row.get(field, "")
            for field in fields
        }
        for row in rows
    ]

    st.dataframe(
        table,
        use_container_width=True,
    )

    for metric, title in [
        ("f1", "F1 skoru"),
        ("mean_ms", "Ortalama kayıtlı CPU süresi (ms)"),
    ]:

        chart = []

        for row in rows:
            try:
                chart.append(
                    {
                        "Yöntem": row["method"],
                        "Değer": float(row[metric]),
                    }
                )

            except (ValueError, TypeError, KeyError):
                continue

        if chart:
            st.markdown(f"**{title}**")

            st.bar_chart(
                chart,
                x="Yöntem",
                y="Değer",
            )


def show_robustness(summary, metadata):
    """Dayanıklılık deneylerinin kayıtlı sonuçlarını gösterir."""

    rows = [
        row
        for row in summary
        if row.get("condition") in (
            "clean_subset",
            "shift3",
            "brightness80",
        )
        and row.get("split") == "test"
        and row.get("iou_threshold") in ("0.5", "0.50")
    ]

    if not rows:
        st.info(
            "Dayanıklılık deney sonuçları henüz yüklenmedi."
        )
        return

    st.dataframe(
        [
            {
                "Yöntem": row.get("method"),
                "Koşul": row.get("condition"),
                "Örnek sayısı": row.get("n_images"),
                "Precision": row.get("precision"),
                "Recall": row.get("recall"),
                "F1": row.get("f1"),
                "Durum": row.get("status"),
            }
            for row in rows
        ],
        use_container_width=True,
    )
    if (
        not isinstance(metadata, dict)
        or metadata.get("paired_results_verified") is not True
        or metadata.get("status") != "complete"
    ):
        st.warning(
            "Eşleştirilmiş deney sonuçları doğrulanmadı. "
            "F1 düşüşü hesaplanamıyor."
        )
        return
    baseline = {
        row["method"]: float(row["f1"])
        for row in rows
        if row.get("condition") == "clean_subset"
        and row.get("status") in ("ok", "complete")
        and row.get("f1") not in ("", None)
    }

    drops = []

    for row in rows:
        if row.get("condition") == "clean_subset":
            continue

        if row.get("status") not in ("ok", "complete"):
            continue

        try:
            method = row["method"]
            clean_f1 = baseline[method]
            current_f1 = float(row["f1"])

            drops.append({
                "Yöntem": method,
                "Koşul": CONDITIONS[row["condition"]],
                "Temiz F1": round(clean_f1, 4),
                "Deney F1": round(current_f1, 4),
                "F1 düşüşü (puan)": round(
                    (clean_f1 - current_f1) * 100, 2
                ),
            })

        except (ValueError, TypeError, KeyError):
            continue

    if drops:
        st.markdown("**Temiz alt kümeye göre F1 düşüşü**")
        st.dataframe(drops, use_container_width=True)

    chart = []

    for row in rows:
        try:
            chart.append(
                {
                    "Koşul": row["condition"],
                    "Yöntem": row["method"],
                    "F1": float(row["f1"]),
                }
            )

        except (ValueError, TypeError, KeyError):
            continue

    if chart:
            st.bar_chart(
            chart,
            x="Koşul",
            y="F1",
            color="Yöntem",
            stack=False,
            color_discrete_sequence=["#64748B", "#2563EB"],
        )
    st.caption(
        "Dayanıklılık sonuçları seçilmiş uygun alt kümeye aittir. "
        "Yapay bozulmalar gerçek fabrika koşullarını tamamen temsil etmez."
    )


def main():

    st.set_page_config(
        page_title="DefectVision",
        page_icon="🔍",
        layout="wide",
    )

    st.markdown("""
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    [data-testid="stSidebar"] {
        background: #102238;
    }

    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] summary {
        color: #E2E8F0;
    }

    [data-testid="stSidebar"] input {
        background: #FFFFFF;
        color: #102238;
        border-radius: 8px;
    }

    [data-testid="stSidebar"] button {
        background: #2563EB;
        color: #FFFFFF;
        border-radius: 8px;
        border: none;
    }

    .dv-header {
        background: linear-gradient(120deg, #102238, #23476A);
        border-radius: 14px;
        padding: 28px 32px;
        margin-bottom: 20px;
        border-left: 6px solid #38BDF8;
        box-shadow: 0 5px 18px #10223820;
    }

    .dv-brand {
        color: #FFFFFF;
        font-size: 36px;
        font-weight: 750;
        letter-spacing: -1px;
    }

    .dv-subtitle {
        color: #CBD5E1;
        font-size: 15px;
        margin-top: 6px;
    }

    .dv-tag {
        color: #7DD3FC;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 8px;
    }

    [data-testid="stTabs"] [role="tablist"] {
        gap: 8px;
        background: #FFFFFF;
        padding: 8px;
        border-radius: 12px;
    }

    [data-testid="stTabs"] [role="tab"] {
        border-radius: 8px;
        padding: 12px 18px;
        font-weight: 600;
    }

    [data-testid="stTabs"] [aria-selected="true"] {
        background: #DBEAFE;
        color: #1D4ED8;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        padding: 20px;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2563EB;
        border-radius: 12px;
        box-shadow: 0 3px 12px #10223808;
    }

    [data-testid="stImage"] img {
        border-radius: 10px;
        border: 1px solid #CBD5E1;
    }

    [data-testid="stDataFrame"] {
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #CBD5E1;
    }

    [data-testid="stAlert"] {
        border-radius: 10px;
    }
    </style>

    <div class="dv-header">
        <div class="dv-tag">
            INDUSTRIAL VISUAL INSPECTION
        </div>
        <div class="dv-brand">DefectVision</div>
        <div class="dv-subtitle">
            PCB Kusur Tespiti ve Karşılaştırmalı Performans Analizi
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.header("Kontrol Paneli")

    # Önceden kaydedilmiş ayarları yükle
    settings = load_settings()

    saved_mode = settings.get(
        "last_mode",
        "Gerçek sonuçlar",
    )

    mode_options = [
        "Gerçek sonuçlar",
        "MOCK",
    ]

    if saved_mode not in mode_options:
        saved_mode = "Gerçek sonuçlar"

    mode = st.sidebar.radio(
        "Veri modu",
        mode_options,
        index=mode_options.index(saved_mode),
        key="data_mode",
    )

    mock_mode = mode == "MOCK"

    mode_key = "mock" if mock_mode else "real"

    saved_paths = settings.get(mode_key, {})

    if not isinstance(saved_paths, dict):
        saved_paths = {}

    if mock_mode:
        st.warning(
            "MOCK — Sentetik test verileri, gerçek deney sonucu değildir."
        )

    condition = st.sidebar.selectbox(
        "Deney koşulu",
        options=list(CONDITIONS),
        format_func=lambda value: CONDITIONS[value],
    )

    show_gt = st.sidebar.checkbox(
        "Gerçek kusurları (GT) göster",
        value=True,
    )

    # Dosya yolları ve kalıcı ayarlar
    with st.sidebar.expander(
        "Kayıtlı dosya yolları",
        expanded=True,
    ):

        path_fields = {
            "data_root": (
                "Veri kök dizini",
                str(ROOT),
            ),
            "manifest_path": (
                "Manifest CSV",
                "",
            ),
            "gt_path": (
                "Ground truth JSONL",
                "",
            ),
            "classical_path": (
                "Klasik tahmin JSONL",
                "",
            ),
            "yolo_path": (
                "YOLO tahmin JSONL",
                "",
            ),
            "summary_path": (
                "Summary CSV",
                "",
            ),
            "metadata_path": (
                "Run metadata JSON",
                "",
            ),
            "stage_path": (
                "Stage index CSV",
                "",
            ),
            "stage_root": (
                "Ara görüntü kök dizini",
                str(ROOT),
            ),
        }

        if st.button(
            "Kayıtlı ayarları sıfırla",
            key=f"reset_{mode_key}",
        ):

            settings.pop(mode_key, None)

            if save_settings(settings):

                for field in path_fields:
                    st.session_state.pop(
                        f"{mode_key}_{field}",
                        None,
                    )

                st.rerun()

        current_paths = {}

        for field, (label, default) in path_fields.items():

            saved_value = saved_paths.get(
                field,
                default,
            )

            if not isinstance(saved_value, str):
                saved_value = default

            current_paths[field] = st.text_input(
                label,
                value=saved_value,
                key=f"{mode_key}_{field}",
            )

        if (
            current_paths != saved_paths
            or settings.get("last_mode") != mode
        ):

            settings[mode_key] = current_paths
            settings["last_mode"] = mode

            if save_settings(settings):
                st.success("Ayarlar kaydedildi.")

        st.caption(
            "Dosya yolları yerel olarak otomatik kaydedilir."
        )

        data_root = current_paths["data_root"]
        manifest_path = current_paths["manifest_path"]
        gt_path = current_paths["gt_path"]
        classical_path = current_paths["classical_path"]
        yolo_path = current_paths["yolo_path"]
        summary_path = current_paths["summary_path"]
        metadata_path = current_paths["metadata_path"]
        stage_path = current_paths["stage_path"]
        stage_root = current_paths["stage_root"]

    # Kayıtlı dosyaları oku
    manifest = read_optional(
        load_manifest,
        manifest_path,
        {},
    )

    ground_truth = read_optional(
        load_ground_truth,
        gt_path,
        {},
    )

    classical = read_optional(
        load_classical_predictions,
        classical_path,
        {},
        condition=condition,
    )

    yolo = read_optional(
        load_predictions,
        yolo_path,
        {},
        method="yolo",
        condition=condition,
    )

    summary = read_optional(
        load_summary,
        summary_path,
        [],
    )

    stage_index = read_optional(
        load_stage_index,
        stage_path,
        [],
    )

    metadata = read_optional(
        load_run_metadata,
        metadata_path,
        {},
    )

    # Gerçek ve MOCK kayıtlarını filtrele
    ground_truth = {
        key: value
        for key, value in ground_truth.items()
        if filter_mode([value], mock_mode)
    }

    classical = {
        key: value
        for key, value in classical.items()
        if filter_mode([value], mock_mode)
    }

    yolo = {
        key: value
        for key, value in yolo.items()
        if filter_mode([value], mock_mode)
    }

    summary = filter_mode(
        summary,
        mock_mode,
    )

    # PCB örneği seçimi
    sample_ids = get_sample_ids(manifest)

    sample_id = None

    if sample_ids:

        sample_id = st.sidebar.selectbox(
            "PCB örneği",
            sample_ids,
        )

    else:

        st.sidebar.info(
            "Kayıtlı test örneği bulunmuyor."
        )
    overview = st.columns(4)

    overview[0].metric(
        "Test örneği", len(sample_ids)
    )

    overview[1].metric(
        "Klasik tahmin kaydı", len(classical)
    )

    overview[2].metric(
        "YOLO tahmin kaydı", len(yolo)
    )

    overview[3].metric(
        "Veri modu", "MOCK" if mock_mode else "GERÇEK"
    )

    st.write("")

    # Ana arayüz sekmeleri
    (
        comparison_tab,
        stages_tab,
        metrics_tab,
        robustness_tab,
    ) = st.tabs(
        [
            "Görüntü Karşılaştırması",
            "İşlem Aşamaları",
            "Performans Metrikleri",
            "Dayanıklılık Analizi",
        ]
    )

    # Görüntü karşılaştırması
    with comparison_tab:

        st.subheader("PCB Görüntüleri")

        st.caption(
            "Yeşil: GT | Kırmızı: Klasik yöntem | Mavi: YOLO"
        )

        if sample_id is None:

            st.info(
                "Görüntüleri görmek için manifest dosyasını belirtin."
            )

        else:

            sample = manifest[sample_id]

            gt_record = ground_truth.get(
                sample_id
            )

            gt_boxes = (
                gt_record.get("boxes", [])
                if gt_record
                else []
            )

            if gt_record is None:
                st.warning(
                    "Bu örnek için GT kaydı bulunmuyor."
                )

            col1, col2 = st.columns(2)

            with col1:

                st.markdown(
                    "**Referans Görüntü**"
                )

                show_image(
                    sample["reference_path"],
                    data_root,
                    "Referans PCB",
                )

            with col2:

                st.markdown(
                    "**Test Görüntüsü**"
                )

                test_image = show_image(
                    sample["test_path"],
                    data_root,
                    "Test PCB",
                )

                if (
                    test_image is not None
                    and show_gt
                    and gt_boxes
                ):

                    try:

                        gt_image = draw_boxes(
                            test_image,
                            gt_boxes,
                            method="gt",
                        )

                        st.image(
                            gt_image,
                            caption="Gerçek kusurlar",
                            use_container_width=True,
                        )

                    except (
                        ValueError,
                        TypeError,
                    ) as error:

                        st.warning(str(error))

            st.divider()

            col3, col4 = st.columns(2)

            with col3:

                st.markdown(
                    "**Klasik Yöntem**"
                )

                show_prediction(
                    test_image,
                    classical.get(sample_id),
                    "classical",
                    gt_boxes,
                    show_gt,
                )

            with col4:

                st.markdown("**YOLO**")

                show_prediction(
                    test_image,
                    yolo.get(sample_id),
                    "yolo",
                    gt_boxes,
                    show_gt,
                )

    # Görüntü işleme aşamaları
    with stages_tab:

        st.subheader(
            "Klasik Görüntü İşleme Aşamaları"
        )

        if sample_id is None:

            st.info(
                "Önce bir PCB örneği seçin."
            )

        else:

            show_stages(
                stage_index,
                sample_id,
                stage_root,
            )

    # Performans metrikleri
    with metrics_tab:

        st.subheader(
            "Performans Karşılaştırması"
        )

        show_metrics(
            summary,
            condition,
        )

        if (
            isinstance(metadata, dict)
            and metadata
            and filter_mode([metadata], mock_mode)
        ):

            with st.expander(
                "Deney metadata bilgileri"
            ):

                st.json(metadata)

    # Dayanıklılık analizi
    with robustness_tab:

        st.subheader(
            "Dayanıklılık Deneyleri"
        )

        show_robustness(summary, metadata)

    st.divider()

    st.caption(
        "DefectVision | PCB Kusur Analizi"
    )


if __name__ == "__main__":
    main()
