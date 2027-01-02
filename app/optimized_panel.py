"""Presentation views shared by the summary and detailed results pages."""

import altair as alt
import pandas as pd
import streamlit as st

from app.optimized_data import LABELS
from app.team_results import combined_cpu, combined_robustness, combined_summary

DISPLAY = {**LABELS, "YOLO11n": "YOLO11n"}
SCORES = ["Kesinlik", "Duyarlılık", "F1"]
CPU_COLUMNS = ["Ortalama (ms)", "Medyan (ms)"]
CONDITIONS = {"clean_subset": "Temiz alt küme", "shift3": "Shift3", "brightness80": "Brightness80"}


def grouped(frame, unit):
    data = frame.rename_axis("Grup").reset_index().melt(
        id_vars="Grup", var_name="Seri", value_name="Değer")
    chart = alt.Chart(data).mark_bar().encode(
        x=alt.X("Grup:N", sort=list(frame.index), title=None, axis=alt.Axis(labelAngle=-25)),
        xOffset=alt.XOffset("Seri:N", sort=list(frame.columns)),
        y=alt.Y("Değer:Q", title=unit),
        color=alt.Color("Seri:N", sort=list(frame.columns), legend=alt.Legend(orient="bottom")),
        tooltip=["Grup:N", "Seri:N", alt.Tooltip("Değer:Q", format=".3f")],
    ).properties(height=320)
    st.altair_chart(chart, use_container_width=True)


def test_table(threshold):
    rows = [r for r in combined_summary() if float(r["iou_threshold"]) == threshold]
    df = pd.DataFrame(rows).set_index("method").loc[list(DISPLAY)]
    df = df.rename(index=DISPLAY, columns=dict(zip(["precision", "recall", "f1"], SCORES)))
    df[SCORES] = df[SCORES].astype(float) * 100
    counts = ["tp", "fp", "fn"]
    df[counts] = df[counts].astype(int)
    return df[SCORES + counts].rename(columns={x: x.upper() for x in counts}).rename_axis("Yöntem")


def cpu_table():
    return combined_cpu().set_index("method").rename(index=DISPLAY, columns={
        "mean_ms": CPU_COLUMNS[0], "median_ms": CPU_COLUMNS[1],
        "fps_from_mean": "FPS", "n": "Ölçüm",
    }).rename_axis("Yöntem")


def scores_panel(df):
    grouped(df[SCORES], "Konum başarısı (%)")
    st.dataframe(df.round(2), use_container_width=True)


def cpu_panel(cpu):
    st.subheader("CPU süresi")
    st.caption("30 ortak örnek · 5 ısınma · 3 tekrar · Tek iş parçacığı · Disk erişimi hariç")
    grouped(cpu[CPU_COLUMNS], "ms / örnek")
    st.dataframe(cpu.round(3), use_container_width=True)
    st.caption("Klasik yöntemler bir görüntü çiftini, YOLO11n tek görüntüyü işler. "
               "YOLO11n süresi daha önce aynı cihazda ölçüldü. "
               "FPS, 1.000’in ortalama süreye (ms) bölümüdür.")


def robustness_panel(show_loss=True):
    df = combined_robustness().rename(columns={
        "condition": "Koşul", "method": "Yöntem", "precision": "Kesinlik",
        "recall": "Duyarlılık", "f1": "F1", "loss_pp": "Kayıp (yp)",
        "tp": "TP", "fp": "FP", "fn": "FN",
    })
    df[SCORES] *= 100
    df["Koşul"] = df["Koşul"].map(CONDITIONS)
    st.caption("Aynı 50 çift ve 300 GT kutusu · Ortak ROI [8, 8, 632, 632] · IoU ≥ 0,50")
    for field, unit in [("F1", "Mikro F1 (%)"), ("Kayıp (yp)", "Temiz alt kümeye göre kayıp (yüzde puan)")]:
        if field != "F1" and not show_loss:
            continue
        values = df.pivot(index="Koşul", columns="Yöntem", values=field)
        grouped(values.loc[list(CONDITIONS.values()), list(DISPLAY.values())], unit)
    st.caption("Kesinlik, duyarlılık ve F1 yüzde olarak verilir. Kayıp, temiz alt küme F1’inden "
               "ilgili koşulun F1’i çıkarılarak hesaplanır.")
    st.dataframe(df.round(2), hide_index=True, use_container_width=True)


def show():
    st.title("DefectVision")
    st.caption("DeepPCB · 500 test çifti · 3.140 gerçek kusur kutusu · Sınıftan bağımsız konum eşleşmesi")
    st.write("Klasik yöntemler sağlam referans ile incelenen kartı karşılaştırır. "
             "YOLO11n yalnızca incelenen kartı kullanır.")
    threshold = st.radio("Konum eşleşmesi", [0.5, 0.33], horizontal=True, key="overview_iou",
                         format_func=lambda t: "IoU ≥ 0,50 · Ana ölçüt" if t == .5 else "IoU > 0,33 · Ek ölçüt")
    df = test_table(threshold)
    cpu = cpu_table()
    st.subheader("Advanced V5")
    for col, label in zip(st.columns(4), ["F1", "Kesinlik", "Duyarlılık", "CPU"]):
        value = (f"{cpu.loc['Advanced V5', CPU_COLUMNS[0]]:.3f} ms" if label == "CPU"
                 else f"{df.loc['Advanced V5', label]:.2f}%")
        col.metric(label, value)
    st.subheader("Yöntem karşılaştırması")
    scores_panel(df)
    st.caption("Nihai klasik yapılandırmalar, daha önce değerlendirilmiş resmî test listesinde ölçüldü.")
    with st.expander("CPU karşılaştırması"):
        cpu_panel(cpu)
    with st.expander("Dayanıklılık · 50 çift"):
        robustness_panel(show_loss=False)
