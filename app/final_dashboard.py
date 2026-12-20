"""Unified DefectVision presentation dashboard."""

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from app.configure_ui import rel_member
from app.optimized_data import (
    ROOT, EXPERIMENTS, TRAINVAL, load_config,
    MANIFEST, GROUND_TRUTH,
    read_csv, read_jsonl, load_predictions,
    load_test_summary,
)
from app.optimized_panel import (
    DISPLAY as LABELS, cpu_panel, cpu_table, grouped, robustness_panel,
    scores_panel, show as overview, test_table,
)
from app.team_results import combined_summary, yolo_predictions

PAGES = [
    "Genel bakış",
    "PCB inceleme",
    "Klasik yöntemler",
    "Performans",
    "YOLO analizi",
    "Dayanıklılık",
    "Hata analizi",
    "Advanced V5 kararlılığı",
    "Canlı kusur tespiti",
]

DATA_ROOT = ROOT / "data/raw/PCBData"


def choose_method(key):
    methods = list(EXPERIMENTS)
    return st.selectbox(
        "Klasik yöntem",
        methods,
        index=len(methods) - 1,
        format_func=LABELS.get,
        key=key,
    )


def read_image(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Görüntü eksik veya boş — {path.name}")
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return image


def display_image(image, caption):
    st.image(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        caption=caption,
        use_container_width=True,
    )


def draw_boxes(image, boxes, color):
    result = image.copy()

    for box in boxes:
        x1, y1, x2, y2 = map(int, box["bbox"])
        cv2.rectangle(
            result, (x1, y1),
            (x2 - 1, y2 - 1), color, 2
        )

    return result


def stage_files(method):
    if method not in EXPERIMENTS:
        return {}
    root = EXPERIMENTS[method]["predictions"].parent
    index = root / "stages/stage_index.csv"
    files = {}
    if index.is_file():
        for row in read_csv(index):
            path = root / rel_member(row["path"])
            if not path.resolve().is_relative_to((root / "stages").resolve()):
                raise ValueError("Aşama yolu bu deneyin dışında.")
            files.setdefault(row["sample_id"], []).append((row["stage"], path))
    return files


def stages(method, files, sample):
    st.subheader("Kayıtlı işlem aşamaları")
    if sample not in files:
        st.info(f"{LABELS[method]} için {sample} örneğinde ara görüntü kaydı yok.")
        return
    names = dict(reference_gray="Gri referans", test_gray="Gri inceleme",
                 difference="Fark", binary="İkili maske", cleaned="Morfoloji sonrası")
    cols = st.columns(3)
    for i, (key, path) in enumerate(files[sample]):
        with cols[i % 3]:
            try:
                display_image(read_image(path), names.get(key, key))
            except (OSError, cv2.error, ValueError):
                st.warning(f"{sample} · {key} görüntüsü okunamadı.")


def inspect_pcb():
    st.title("PCB inceleme")
    method = st.selectbox(
        "Tespit yöntemi",
        list(EXPERIMENTS) + ["YOLO11n"],
        format_func=LABELS.get,
        key="pcb_method",
    )

    rows = {
        r["sample_id"]: r
        for r in read_csv(MANIFEST)
        if r["split"] == "test"
    }

    predictions = (
        yolo_predictions()
        if method == "YOLO11n"
        else load_predictions(method)
    )
    gt = read_jsonl(GROUND_TRUTH)

    ids = sorted(set(rows) & set(predictions) & set(gt))

    if len(ids) != 500:
        raise ValueError(f"{LABELS[method]} için 500 test görüntüsünden {len(ids)} tanesi manifest, GT ve tahminlerle eşleşiyor.")

    files = stage_files(method)
    if files:
        st.caption("● işaretli örneklerde kayıtlı ara görüntüler bulunur.")
        ids.sort(key=lambda sid: sid not in files)
    sample = st.selectbox("Test görüntüsü", ids,
                          format_func=lambda sid: ("● " if sid in files else "") + sid)
    row = rows[sample]

    reference = read_image(
        DATA_ROOT / rel_member(row["reference_path"])
    )
    inspected = read_image(
        DATA_ROOT / rel_member(row["test_path"])
    )

    truth_boxes = gt[sample]["boxes"]
    pred_boxes = predictions[sample]["boxes"]

    a, b = st.columns(2)
    a.metric("Gerçek kusur", len(truth_boxes))
    b.metric("Tahmin edilen kusur", len(pred_boxes))

    c1, c2 = st.columns(2)

    with c1:
        display_image(reference, "Referans PCB")

    with c2:
        display_image(inspected, "İncelenen PCB")

    c3, c4 = st.columns(2)

    with c3:
        display_image(
            draw_boxes(inspected, truth_boxes, (0,255,0)),
            "Gerçek kusurlar - yeşil",
        )

    with c4:
        display_image(
            draw_boxes(inspected, pred_boxes, (0,0,255)),
            LABELS[method] + " - kırmızı",
        )

    st.caption("Kayıtlı test tahminleri · Yeşil gerçek kutuları, kırmızı tahminleri gösterir.")

    if method in EXPERIMENTS:
        stages(method, files, sample)
    else:
        st.caption("YOLO11n için klasik ara işlem görüntüleri bulunmuyor.")


def classical():
    st.title("Klasik görüntü işleme yöntemleri")

    descriptions = {
        "K1": "Toleranslı 3×3 fark, tek eşik, alan ve kutu filtreleri.",
        "K2": "İki görüntüde 3×3 Gauss filtresi, ardından toleranslı fark ve kutu filtreleri.",
        "K3T15": "Simetrik 3×3 fark, 5×5 kapama ve açma, ardından yakın kutuları birleştirme.",
        "K1-Advanced-V3": "Toleranslı fark, histerezis ve geometrik filtreler. Yoğunluk koşulu yok.",
        "K1-Advanced-V5": "Toleranslı fark, histerezis, bileşen yoğunluğu ve geometrik filtreler.",
    }

    method = choose_method("classic_method")

    st.subheader(LABELS[method])
    st.write(descriptions[method])
    st.caption("500 test çifti · IoU ≥ 0,50 · Konum başarısı")

    cfg = load_config(method)

    row = next(
        r for r in load_test_summary()
        if r["method"] == method
        and float(r["iou_threshold"]) == 0.5
    )

    a, b, c = st.columns(3)
    a.metric("Precision", f'{float(row["precision"]):.2%}')
    b.metric("Recall", f'{float(row["recall"]):.2%}')
    c.metric("F1", f'{float(row["f1"]):.2%}')

    names = {
        "threshold": "Eşik değeri",
        "min_area": "Minimum kusur alanı",
        "max_area": "Maksimum kusur alanı",
        "padding": "Kutu genişletme",
        "hysteresis_low": "Histerezis alt eşiği",
        "min_component_density": "Minimum yoğunluk",
        "difference_mode": "Fark alma yöntemi",
        "connectivity": "Piksel bağlantısı",
        "max_padded_side": "Maksimum kutu kenarı",
        "max_padded_aspect": "Maksimum en-boy oranı",
    }

    with st.expander("Parametreler ve kayıt kaynağı"):
        for key in ("config", "predictions"):
            st.code(EXPERIMENTS[method][key].relative_to(ROOT).as_posix(), language=None)
        st.dataframe(
            pd.DataFrame([
                {
                    "Parametre": names.get(k, k),
                    "Değer": str(v)
                }
                for k, v in cfg.items()
            ]),
            hide_index=True,
            use_container_width=True,
        )

    files = stage_files(method)
    if files:
        sample = st.selectbox("Aşama kaydı olan örnek", sorted(files))
        stages(method, files, sample)
    else:
        st.info("Bu yöntemin kayıtlı işlem aşamaları bulunamadı.")


def performance():
    st.title("Performans karşılaştırması")
    st.caption("500 resmî test çifti · 3.140 GT · IoU ≥ 0,50 · Sınıftan bağımsız mikro skorlar")
    scores_panel(test_table(.5))
    cpu_panel(cpu_table())
    st.caption("CPU ve dayanıklılık ölçümlerinde beş yöntem aynı güncel detector ile çalıştırıldı. "
               "Advanced V5 dışındaki dört yöntemin geçmiş kod sürümleriyle eşdeğerliği doğrulanmadı.")


def robustness():
    st.title("Dayanıklılık analizi")
    st.write("Shift3, incelenen görüntüyü iki eksende üçer piksel kaydırır. "
             "Brightness80 parlaklığı %80’e indirir. Referans sabit kalır.")
    robustness_panel()


def stability():
    st.title("Advanced V5 · Kararlılık")
    st.info("1.000 geliştirme çifti · 7 PCB grubu · 5 grup bölümü. Sabit Advanced V5 sonuçları. "
            "Önceki doğrulama örnekleri dahil olduğundan bağımsız genelleme testi sayılmaz.")
    def data(name):
        return pd.read_csv(TRAINVAL / (name + ".csv"))
    row = data("comparison").set_index("method").loc["V5"]
    for col, key, label in zip(st.columns(3), ["mean","sd","f1"],
                              ["Ortalama F1 (%)","Standart sapma (yp)","Mikro F1 (%)"]):
        col.metric(label, f"{row[key]*100:.2f}")
    st.subheader("Grup bölümleri · F1 (%)")
    st.bar_chart(row[[f"fold{i}" for i in range(1,6)]].astype(float)*100)
    st.subheader("Tek parametre duyarlılığı · Mikro F1 (%)")
    sens = pd.concat([data("sensitivity"), data("sensitivity_addendum_v1")])
    sens = sens.drop_duplicates(["parameter","value"])
    key = st.selectbox("Parametre", sorted(sens.parameter.unique()))
    series = sens[sens.parameter == key].sort_values("value").set_index("value").f1 * 100
    st.line_chart(series)
    st.caption("Duyarlılık koşulları parametre seçimi için kullanılmadı.")
    st.dataframe(series.round(3).rename("F1 (%)"))
    st.subheader("Ablasyon · Advanced V5’e katkı (yüzde puan)")
    df = data("ablation")
    names = dict(A1="Toleranslı fark", A2="Histerezis", A3="Yoğunluk", A4="Geometri",
                 A5="Üst alan", A6="Padding", A7="Alt alan", joint="Padding ve geometri")
    chart = df.pivot(index="variant", columns="fold", values="contribution_pp")
    grouped(chart.drop("A0").rename(index=names), "F1 farkı (yp)")
    st.caption("Katkı, sabit Advanced V5 ile bileşenin çıkarıldığı koşul arasındaki F1 farkıdır. "
               "Etkileşimler nedeniyle katkılar toplanamaz.")
    totals = df.groupby("variant")[["tp", "fp", "fn"]].sum()
    totals = totals.loc[list(names)]
    totals["Birleşik F1 (%)"] = 200 * totals.tp / (2 * totals.tp + totals.fp + totals.fn)
    totals["Pozitif bölüm / 5"] = df.contribution_pp.gt(0).groupby(df.variant).sum()
    st.dataframe(totals.rename(index=names).round(2), use_container_width=True)
    with st.expander("Bölüm bazında sayımlar ve oranlar"):
        st.dataframe(df.replace({"variant": {"A0": "Advanced V5", **names}}).round(4), hide_index=True)


def error_analysis():
    st.title("Hata analizi")
    method = st.selectbox(
        "Tespit yöntemi",
        list(EXPERIMENTS) + ["YOLO11n"],
        format_func=LABELS.get,
        key="error_method",
    )

    row = next(
        r for r in combined_summary()
        if r["method"] == method
        and float(r["iou_threshold"]) == 0.5
    )

    a, b, c = st.columns(3)

    a.metric("TP - Doğru tespit", row["tp"])
    b.metric("FP - Yanlış alarm", row["fp"])
    c.metric("FN - Kaçırılan kusur", row["fn"])

    chart = pd.DataFrame({
        "Durum": ["TP", "FP", "FN"],
        "Adet": [
            int(row["tp"]),
            int(row["fp"]),
            int(row["fn"]),
        ],
    })

    st.bar_chart(chart.set_index("Durum"))

    st.caption(
        "500 test görüntüsü, IoU ≥ 0.50. "
        "Ortak değerlendirme sonuçları."
    )


def live_detection():
    st.title("Canlı klasik kusur tespiti")

    st.info(
        "Yüklediğiniz çift, seçtiğiniz yapılandırmayla yerel olarak işlenir. Kayıtlı sonuçlar korunur."
    )

    method = choose_method("live_method")

    ref_file = st.file_uploader(
        "Referans PCB",
        type=["png", "jpg", "jpeg"],
        key="live_ref",
    )

    test_file = st.file_uploader(
        "İncelenecek PCB",
        type=["png", "jpg", "jpeg"],
        key="live_test",
    )

    if ref_file is None or test_file is None:
        return

    from src.classical.detector import detect

    reference = cv2.imdecode(
        np.frombuffer(ref_file.getvalue(), np.uint8),
        cv2.IMREAD_COLOR,
    )

    inspected = cv2.imdecode(
        np.frombuffer(test_file.getvalue(), np.uint8),
        cv2.IMREAD_COLOR,
    )

    if reference is None or inspected is None:
        st.error("Görüntü okunamadı.")
        return

    if reference.shape != inspected.shape:
        st.error("Görüntü boyutları aynı olmalıdır.")
        return

    if reference.shape[:2] != (640, 640):
        st.warning(
            "Parametreler 640×640 PCB görüntülerinde "
            "optimize edilmiştir."
        )

    cfg = load_config(method)

    if st.button("Kusurları tespit et"):
        boxes, stages = detect(reference, inspected, cfg)

        st.metric("Tespit edilen kusur", len(boxes))

        display_image(
            draw_boxes(inspected, boxes, (0,0,255)),
            "Kusur tespit sonucu",
        )

        st.subheader("Görüntü işleme aşamaları")

        names = {
            "reference_gray": "Gri referans",
            "test_gray": "Gri test",
            "difference": "Fark görüntüsü",
            "binary": "Eşikleme",
            "cleaned": "Morfolojik işlem",
        }

        for key, label in names.items():
            image = stages.get(key)

            if image is not None:
                if key in ("binary", "cleaned") and image.max() <= 1:
                    image = image.astype(np.uint8) * 255

                st.image(image, caption=label, clamp=True)


def show():
    st.sidebar.title("DefectVision")

    page = st.sidebar.radio(
        "Bölümler",
        PAGES,
        key="final_page",
    )

    st.sidebar.caption(
        "Endüstriyel PCB kusur tespiti"
    )

    try:
        if page == "Genel bakış":
            overview()
        elif page == "PCB inceleme":
            inspect_pcb()
        elif page == "Klasik yöntemler":
            classical()
        elif page == "Performans":
            performance()
        elif page == "YOLO analizi":
            from app.main import yolo_page
            yolo_page(False)
        elif page == "Dayanıklılık":
            robustness()
        elif page == "Hata analizi":
            error_analysis()
        elif page == "Advanced V5 kararlılığı":
            stability()
        elif page == "Canlı kusur tespiti":
            live_detection()

    except (OSError, ValueError, KeyError, IndexError, StopIteration, cv2.error) as exc:
        st.error(f"Veri veya işlem hatası: {exc}")

    st.divider()
    st.caption(
        "DefectVision | DeepPCB | "
        "Klasik görüntü işleme ve YOLO11n"
    )
