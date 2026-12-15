"""Kayıtlı mock CSV ve PNG dosyalarından altı karşılaştırma görseli üret."""

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np


DEFAULT = Path("artifacts/classic/mock/synthetic-comparison-v1")
SCENES = {"thin": "İnce kusur", "noise": "İzole gürültü", "hole": "İç boşluk",
          "neighbors": "Yakın kusurlar", "broken_trace": "Kopuk iletken"}
# OpenCV renk sırası BGR.
INK, MUTED, RULE = (57, 40, 22), (103, 85, 65), (225, 219, 208)
TEAL = (110, 119, 0)
COLORS = {"K1": (184, 99, 29), "K2": (21, 102, 204),
          "K3-Opening": TEAL, "K3-Closing": (162, 74, 123)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(canvas, text, x, y, scale=0.85, color=INK, align="left", weight=2):
    """Hershey yazı tipinde bulunmayan Türkçe işaretleri çiz."""
    text = str(text)
    plain = text.translate(str.maketrans("İıöüçşğÖÜÇŞĞ", "IioucsgOUCSG"))

    def width(s):
        return cv2.getTextSize(s, FONT, scale, weight)[0][0]

    x -= int(width(plain) * {"left": 0, "center": 0.5, "right": 1}[align])
    cv2.putText(canvas, plain, (x, y), FONT, scale, color, weight, cv2.LINE_AA)
    for i, ch in enumerate(text):
        if ch not in "İıöüçşğÖÜÇŞĞ":
            continue
        cx = x + width(plain[:i]) - weight + round((width(plain[i]) - weight) / 2)
        top = y - round((27 if ch.isupper() else 20) * scale)
        radius = max(1, round(1.7 * scale))
        if ch == "ı":
            cv2.circle(canvas, (cx, y - round(21 * scale)), radius + 2, (255, 255, 255), -1)
        elif ch in "çşÇŞ":
            cv2.line(canvas, (cx, y + 2), (cx - 3, y + round(6 * scale)), color, weight, cv2.LINE_AA)
        elif ch in "ğĞ":
            cv2.ellipse(canvas, (cx, top - 2), (4, 3), 0, 0, 180, color, weight, cv2.LINE_AA)
        else:
            for offset in ([0] if ch == "İ" else [-round(4 * scale), round(4 * scale)]):
                cv2.circle(canvas, (cx + offset, top), radius, color, -1, cv2.LINE_AA)


def page(number, title, note, height=1080):
    canvas = np.full((height, 1920, 3), 255, np.uint8)
    label(canvas, f"DEFECTVISION    /    {number:02d}", 64, 54, 0.78, TEAL)
    label(canvas, "SENTETİK DENEY   /   MOCK", 1856, 54, 0.78, TEAL, "right")
    label(canvas, title, 62, 130, 1.65, weight=3)
    cv2.line(canvas, (64, height - 88), (1856, height - 88), RULE, 2)
    label(canvas, note, 64, height - 36, 0.82, MUTED)
    return canvas


def read_summary(root):
    data = {}
    with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            op = row["morphology_operation"]
            method = row["variant"] + ("-" + op.title() if op else "")
            key = row["scenario"], method
            if row["is_mock"].lower() != "true" or key in data:
                raise ValueError(f"Mock olmayan veya yinelenen kayıt: {key}")
            data[key] = {field: int(row[field]) for field in
                         ("expected_defect_count", "predicted_box_count", "foreground_pixels")}
    if set(data) != {(s, m) for s in SCENES for m in COLORS}:
        raise ValueError("Beş senaryo ve dört adayın her biri için tek kayıt gerekli.")
    for scene in SCENES:
        if len({data[scene, m]["expected_defect_count"] for m in COLORS}) != 1:
            raise ValueError(f"Tutarsız beklenen kusur sayısı: {scene}")
    return data


def chart(data, pixels=False):
    if pixels:
        canvas = page(2, "Ön plan piksel sayıları",
                      "Alan filtresinden önce sayılan pikseller. K1 ve K2 için binary, K3 için cleaned maskesi kullanılır.")
        series = COLORS
        field = "foreground_pixels"
    else:
        canvas = page(1, "Beklenen kusur ve tespit edilen kutu sayıları",
                      "Beklenen değer, senaryoda oluşturulan kusur sayısıdır. Kutu sayısı eşleşmesi konum doğruluğunu göstermez.")
        series = {"Beklenen": INK, **COLORS}
        field = "predicted_box_count"
    groups = [[data[s, m][field] if m in COLORS else data[s, "K1"]["expected_defect_count"]
               for m in series] for s in SCENES]
    peak = max(map(max, groups))
    step = max(1, math.ceil(peak / 6 / 5) * 5) if peak > 6 else 1
    ceiling = max(step, math.ceil(peak / step) * step)
    for i, (method, color) in enumerate(series.items()):
        x = 130 + i * (1700 // len(series))
        cv2.rectangle(canvas, (x, 192), (x + 25, 217), color, -1)
        label(canvas, method, x + 42, 215, 0.9)
    for tick in range(0, ceiling + 1, step):
        y = 880 - round(570 * tick / ceiling)
        cv2.line(canvas, (112, y), (1852, y), RULE if tick else MUTED, 2)
        label(canvas, tick, 92, y + 8, 0.78, MUTED, "right")
    for i, (scene, counts) in enumerate(zip(SCENES.values(), groups)):
        center = 286 + i * 348
        label(canvas, scene, center, 940, 0.9, INK, "center")
        for j, (count, color) in enumerate(zip(counts, series.values())):
            x = center + round((j - (len(series) - 1) / 2) * 54)
            y = 880 - round(570 * count / ceiling)
            if count:
                cv2.rectangle(canvas, (x - 21, y), (x + 21, 879), color, -1)
            label(canvas, count, x, y - 15, 0.82, color, "center")
    return canvas


def panel(canvas, path, x, y, factor):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (40, 60):
        raise ValueError(f"40x60 görüntü bekleniyor: {path}")
    enlarged = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)
    h, w = enlarged.shape[:2]
    canvas[y:y+h, x:x+w] = enlarged


def comparison(root, data, scene, number):
    canvas = page(number, SCENES[scene],
                  "Üst sıra analize giren maskeyi, alt sıra test görüntüsündeki kırmızı tespit kutularını gösterir. Büyütme 7 kat.")
    label(canvas, "Maske", 64, 230, 0.9, MUTED)
    label(canvas, "Tespit", 64, 628, 0.9, MUTED)
    for i, (method, color) in enumerate(COLORS.items()):
        x = 64 + i * 457
        info = data[scene, method]
        label(canvas, method, x + 210, 187, 1.0, color, "center")
        cv2.line(canvas, (x, 202), (x + 419, 202), color, 3)
        mask = "cleaned" if method.startswith("K3") else "binary"
        panel(canvas, root / method / "stages" / f"{scene}_{mask}.png", x, 250, 7)
        panel(canvas, root / method / "overlays" / f"{scene}.png", x, 646, 7)
        label(canvas, f"{info['foreground_pixels']} piksel", x + 210, 577, 0.9, INK, "center")
        label(canvas, f"{info['predicted_box_count']} kutu", x + 210, 972, 0.9, INK, "center")
    return canvas


def pipeline(root):
    canvas = page(6, "Kopuk iletken yol",
                  "Binary, morfoloji öncesi eşik maskesidir. K3 kutuları cleaned maskesinden üretilir. Büyütme 5 kat.", 1210)
    for i, title in enumerate(("Referans", "Test", "Mutlak fark", "Binary", "Tespit")):
        label(canvas, title, 439 + i * 317, 192, 0.9, INK, "center")
    for i, (method, color) in enumerate(COLORS.items()):
        y = 216 + i * 226
        label(canvas, method, 46, y + 108, 0.87, color)
        paths = [root / "inputs" / f"broken_trace_{suffix}.png" for suffix in ("reference", "test")]
        paths += [root / method / "stages" / f"broken_trace_{s}.png" for s in ("difference", "binary")]
        paths.append(root / method / "overlays/broken_trace.png")
        for j, path in enumerate(paths):
            panel(canvas, path, 289 + j * 317, y, 5)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT)
    root = parser.parse_args().experiment_dir
    data = read_summary(root)
    out = root / "figures"
    out.mkdir(exist_ok=True)
    figures = {"01_box_counts": chart(data), "02_foreground_pixels": chart(data, True)}
    for n, scene in enumerate(("thin", "noise", "neighbors"), 3):
        figures[f"{n:02d}_{scene}"] = comparison(root, data, scene, n)
    figures["06_broken_trace"] = pipeline(root)
    for name, image in figures.items():
        path = out / f"{name}.png"
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise OSError(path)
        path.write_bytes(encoded.tobytes())
        print(path, image.shape[1], image.shape[0])


if __name__ == "__main__":
    main()
