"""Headless Matplotlib charts for stored PCB detections."""

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.evaluation.evaluate import CLASSES

from .error_analysis import REASONS

DPI = 300
BLUE, ORANGE, GREEN, PURPLE = "#1462A2", "#C4510D", "#007863", "#754097"
INK = "#132D44"
STATUS = {"correct": ("TP", GREEN), "confusion": ("TP · farklı sınıf", PURPLE),
          "fn": ("FN", "#AC303B"), "fp": ("FP", ORANGE)}


def _figure(title, subtitle, width=10, height=5.6):
    fig = Figure(figsize=(width, height), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.055, 1 - .37 / height, title, fontsize=17, color=INK, weight="bold")
    fig.text(.055, 1 - .67 / height, subtitle, fontsize=11, color="#435971")
    fig.subplots_adjust(left=.095, right=.96, bottom=.16, top=1 - 1.15 / height, wspace=.28)
    return fig


def _save(fig, path, vector=True):
    try:
        fig.savefig(path, dpi=DPI)
        if vector:
            fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    finally:
        fig.clear()


def _axis(ax, percent=False):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE6EE", lw=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=INK, labelsize=10)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def _bars(fig, labels, series, percent=False, xlabel="", highlight=None):
    ax = fig.subplots()
    _axis(ax, percent)
    x = np.arange(len(labels))
    width = .78 / len(series)
    if highlight is not None:
        ax.axvspan(highlight - .48, highlight + .48, color="#E1F4EE", zorder=0)
    for i, (label, values) in enumerate(series.items()):
        bars = ax.bar(x + width * (i - (len(series) - 1) / 2), [v or 0 for v in values],
                      width * .9, label=label, color=(BLUE, ORANGE, GREEN)[i])
        texts = ["—" if v is None else f"{v * 100:.1f}" if percent else str(v) for v in values]
        ax.bar_label(bars, labels=texts, padding=4, fontsize=9, color=INK)
    if len(series) > 1:
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=len(series), frameon=False)
    ax.set_xticks(x, labels)
    ax.set_xlabel(xlabel, labelpad=9)
    ax.set_ylim(0, 1.09 if percent else max(1, ax.get_ylim()[1] * 1.09))
    ax.set_ylabel("Oran (%)" if percent else "Kutu sayısı")
    ax.margins(x=.025)


def normalize(matrix):
    values = np.asarray(matrix, dtype=float)
    sums = values.sum(axis=0)
    return np.divide(values, sums, out=np.zeros_like(values), where=sums != 0)


def _matrix(cm, split, relative):
    title = "Karışıklık matrisi" + (" · sütun yüzdeleri" if relative else " · kutu sayıları")
    fig = _figure(title, f"YOLO11n   /   {split}   /   Ultralytics   •   Confidence {cm['confidence']:.2f}"
                  f"   •   IoU {cm['iou']:.2f}", 9, 8.1)
    fig.subplots_adjust(bottom=.11, left=.19, right=.92, top=.86)
    ax = fig.subplots()
    matrix = normalize(cm["matrix"]) if relative else np.array(cm["matrix"])
    peak = 1 if relative else max(1, matrix.max())
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=peak)
    for (i, j), value in np.ndenumerate(matrix):
        label = f"{value:.1%}" if relative else str(value)
        ax.text(j, i, label, ha="center", va="center", fontsize=11,
                color="white" if value / peak > .6 else INK)
    for setter in (ax.set_xticks, ax.set_yticks):
        setter(range(len(cm["labels"])), cm["labels"])
    ax.tick_params(length=0, pad=9, labelsize=9)
    ax.set_xlabel("Gerçek sınıf", labelpad=12)
    ax.set_ylabel("Tahmin edilen sınıf", labelpad=12)
    ax.spines[:].set_visible(False)
    return fig


def charts(folder, meta, epochs, decision, classes, sizes, limits):
    sources = {}

    def save(name, figure, table):
        sources[name] = table
        _save(figure, folder / f"{name}.png")

    def bars(name, title, subtitle, labels, series, table, **options):
        fig = _figure(title, subtitle, 11, 6)
        _bars(fig, labels, series, **options)
        save(name, fig, table)

    split = "Validation" if meta["split"] == "val" else "Test"
    if meta["split"] == "val":
        subtitle = "YOLO11n   /   Colab eğitimi   •   Ham epoch değerleri"
        x = [r["epoch"] for r in epochs]
        fig = _figure("Eğitim ve validation kayıpları", subtitle, 13, 5.6)
        fig.subplots_adjust(left=.06, right=.98, top=.72)
        for ax, key, title in zip(fig.subplots(1, 3), ("box", "cls", "dfl"),
                                  ("Kutu", "Sınıflandırma", "Distribution Focal Loss (DFL)"), strict=True):
            _axis(ax)
            for part, label, color, style in (("train", "Eğitim", BLUE, "-"), ("val", "Validation", ORANGE, "--")):
                ax.plot(x, [r[f"{part}/{key}_loss"] for r in epochs], style, color=color, label=label, lw=2)
            ax.set_title(title, pad=10, color=INK)
            ax.set_xlabel("Epoch", labelpad=9)
            ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        fig.axes[0].set_ylabel("Kayıp")
        fig.axes[0].legend(frameon=False)
        save("loss", fig, "epochs.csv")
        for name, title, keys in (("map", "Validation mAP gelişimi", ("mAP50", "mAP50-95")),
                                  ("precision_recall", "Validation precision ve recall", ("precision", "recall"))):
            fig = _figure(title, subtitle + "   •   Sınıflı değerlendirme")
            ax = fig.subplots()
            _axis(ax, True)
            for key, color, style in zip(keys, (BLUE, ORANGE), ("-", "--"), strict=True):
                values = [row[f"metrics/{key}(B)"] for row in epochs]
                ax.plot(x, values, style, lw=2, color=color, label=key)
            if name == "map":
                i = int(np.argmax(values))
                ax.scatter(x[i], values[i], s=80, color=GREEN, zorder=4,
                           label=f"CSV maksimumu · epoch {x[i]:g} · {values[i]:.2%}")
            ax.set_ylim(0, 1)
            ax.set_xlabel("Epoch", labelpad=9)
            ax.xaxis.set_major_locator(MaxNLocator(10, integer=True))
            ax.legend(loc="lower right", frameon=False, ncol=3)
            save(name, fig, "epochs.csv")
        candidates = decision["candidates"]
        labels = [f"{r['confidence']:.2f}" for r in candidates]
        selected = [r["confidence"] for r in candidates].index(decision["selected_confidence"])
        labels[selected] += "  ✓"
        for name, title, fields in (
            ("confidence_scores", "Confidence adaylarında tespit başarısı", ("precision", "recall", "f1")),
            ("confidence_errors", "Confidence adaylarında hata sayıları", ("fp", "fn")),
        ):
            bars(name, title, "YOLO11n   /   Validation   /   Sınıftan bağımsız   •   IoU ≥ 0.50   •   ✓ Arşiv kararı",
                 labels, {("Micro F1" if f == "f1" else f.upper() if len(f) == 2 else f.capitalize()):
                          [r[f] for r in candidates] for f in fields},
                 "confidence.csv", percent=len(fields) == 3, xlabel="Confidence", highlight=selected)
    local = f"YOLO11n   /   {split}   /   Ultralytics · CPU   •   Sınıflı değerlendirme"
    rows = meta["per_class"]
    bars("class_pr", "Sınıflara göre precision ve recall",
         local + f"   •   P/R confidence {meta['pr_confidence']:.6f}", CLASSES,
         {k.capitalize(): [r[k] for r in rows] for k in ("precision", "recall")},
         "classified_per_class.csv", percent=True)
    bars("class_ap", "Sınıflara göre ortalama kesinlik", local, CLASSES,
         {k.upper().replace("_", "-"): [r[k] for r in rows] for k in ("ap50", "ap50_95")},
         "classified_per_class.csv", percent=True)
    bars("class_counts", "Gerçek kusurların sınıf dağılımı", local, CLASSES,
         {"GT": [r["n_gt"] for r in rows]}, "classified_per_class.csv")
    for relative in (False, True):
        save("matrix_percent" if relative else "matrix_counts", _matrix(meta["confusion_matrix"], split, relative),
             "classified.json")
    low, high = limits
    labels = [f"Küçük\nA ≤ {low:.2f}", f"Orta\n{low:.2f} < A ≤ {high:.2f}", f"Büyük\nA > {high:.2f}"]
    title = (f"YOLO11n   /   {split}   /   Sınıftan bağımsız   •   Confidence {meta['operating_confidence']:.2f}"
             "   •   IoU ≥ 0.50")
    bars("class_errors", "Gerçek sınıfa göre kaçırmalar ve sınıf karışıklıkları", title, CLASSES,
         {"Kaçırılan (FN)": [r["fn"] for r in classes],
          "Eşleşen, sınıfı farklı (TP)": [r["class_mismatch"] for r in classes]}, "class_errors.csv")
    title += "   •   A = GT alanı (px²)"
    bars("size_counts", "Kutu alanına göre gerçek ve kaçırılan kusurlar", title, labels,
         {"Gerçek (GT)": [r["n_gt"] for r in sizes], "Kaçırılan (FN)": [r["fn"] for r in sizes]},
         "size_errors.csv")
    bars("size_recall", "Kutu alanına göre tespit recall değeri", title, labels,
         {"Recall": [r["recall"] for r in sizes]}, "size_errors.csv", percent=True)
    return sources


def _box(ax, box, color, style="-", width=1.7):
    x, y, x2, y2 = box["bbox"]
    ax.add_patch(Rectangle((x, y), x2 - x, y2 - y, fill=False, edgecolor=color,
                           lw=width, ls=style, zorder=3))


def _panel(ax, image, title, boxes, rows, key):
    h, w = image.shape[:2]
    ax.imshow(image, extent=(0, w, h, 0))
    ax.axis("off")
    ax.set_title(title, color=INK, fontsize=13, pad=9, weight="bold")
    if not boxes:
        return
    occupied = [b["bbox"] for b in boxes]
    for n, row in enumerate(rows, 1):
        if row[key] is None:
            continue
        box = boxes[row[key]]
        color = STATUS[row["status"]][1]
        _box(ax, box, color, "--" if row["status"] in ("fn", "fp") else "-")
        x, y, x2, y2 = box["bbox"]
        r = .032 * max(w, h)
        for distance in (1.2, 2.5, 4, 6, 9):
            points = [(x - r * distance, y), (x2 + r * distance, y),
                      (x, y - r * distance), (x, y2 + r * distance)]
            point = next(((a, b) for a, b in points if r < a < w - r and r < b < h - r
                          and all(a + r < l or a - r > right or b + r < top or b - r > bottom
                                  for l, top, right, bottom in occupied)), None)
            if point:
                break
        if point:
            a, b = point
            occupied.append((a - r, b - r, a + r, b + r))
            ax.plot([a, min(max(a, x), x2)], [b, min(max(b, y), y2)], color=color, lw=1)
            ax.text(a, b, str(n), color="white", ha="center", va="center", size=9, weight="bold",
                    bbox=dict(boxstyle="circle,pad=.26", fc=color, ec="white", lw=.7), zorder=5)


def example(folder, stem, image, gt, pred, reason, focus, rows, meta):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    split = "Validation" if meta["split"] == "val" else "Test"
    title = f"{REASONS[reason]}   /   {focus['sample_id']}"
    subtitle = (f"YOLO11n   /   {split}   •   Confidence {meta['operating_confidence']:.2f}"
                f"   •   Sınıftan bağımsız IoU ≥ 0.50   •   Odak #{rows.index(focus) + 1}")
    height = 6.3 + .27 * ((len(rows) + 1) // 2)
    fig = _figure(title, subtitle, 15, height)
    fig.subplots_adjust(left=.035, right=.965, wspace=.045, top=1 - 1.15 / height, bottom=1 - 5.65 / height)
    original, truth, prediction = fig.subplots(1, 3)
    _panel(original, rgb, "İncelenen PCB", [], rows, "")
    _panel(truth, rgb, "Gerçek kusurlar", gt, rows, "gt_index")
    _panel(prediction, rgb, "YOLO tahminleri", pred, rows, "pred_index")
    for i, row in enumerate(rows):
        label, color = STATUS[row["status"]]
        score = "" if row["pred_index"] is None else f"  ({pred[row['pred_index']]['confidence']:.2f})"
        x = .055 + .47 * (i % 2)
        y = 1 - (6.05 + .27 * (i // 2)) / height
        fig.text(x, y, f"#{i + 1}   {label}", color=color, weight="bold", size=11)
        fig.text(x + .135, y, f"GT  {row['gt_class'] or '—'}     →     YOLO  {row['pred_class'] or '—'}{score}",
                 color=INK, size=11)
    _save(fig, folder / f"{stem}.png", False)
    selected = gt[focus["gt_index"]] if focus["gt_index"] is not None else pred[focus["pred_index"]]
    x, y, x2, y2 = selected["bbox"]
    h, w = image.shape[:2]
    radius = min(max(60, max(x2 - x, y2 - y) * 1.25), min(w, h) / 2)
    cx, cy = np.clip([(x + x2) / 2, (y + y2) / 2], radius, [w - radius, h - radius])
    label, color = STATUS[focus["status"]]
    fig = _figure(title, subtitle, 10, 5.7)
    fig.subplots_adjust(bottom=.14, top=.79, left=.04, right=.96, wspace=.05)
    for ax, text, key, boxes in zip(fig.subplots(1, 2), ("Gerçek", "Tahmin"),
                                     ("gt_index", "pred_index"), (gt, pred), strict=True):
        ax.imshow(rgb, extent=(0, w, h, 0), interpolation="nearest")
        idx = focus[key]
        if idx is not None:
            _box(ax, boxes[idx], BLUE if key == "gt_index" else color, "--" if key == "gt_index" else "-", 2)
        ax.set_xlim(cx - radius, cx + radius)
        ax.set_ylim(cy + radius, cy - radius)
        ax.axis("off")
        desc = CLASSES[boxes[idx]["class_id"]] if idx is not None else "eşleşme yok"
        if key == "pred_index" and idx is not None:
            desc += f"  ({boxes[idx]['confidence']:.2f})"
        ax.set_title(f"{text}  ·  {desc}", color=INK, pad=8)
    detail = f"  /  IoU {focus['iou']:.3f}" if focus["iou"] is not None else ""
    fig.text(.5, .055, f"{label}{detail}   •   Yalnız odak kutuları gösteriliyor", ha="center", color=color,
             fontsize=12, weight="bold")
    _save(fig, folder / f"{stem}_detail.png", False)
