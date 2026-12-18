# DefectVision - Dayanıklılık Deneyleri ve Arayüz

**Hazırlayan:** Elif Nur Aydın

## 1. Amaç

Klasik görüntü işleme ve YOLO11n yöntemlerinin kontrollü kaydırma ve parlaklık değişiklikleri karşısındaki kusur tespit başarısını karşılaştırmak.

## 2. Deney protokolü

- Resmî test kümesi: 500 görüntü.
- ROI bakımından uygun örnek: 462; dışlanan örnek: 38.
- Seed 42 ile seçilen aynı 50 test örneği.
- Her koşulda 300 GT kutusu.
- Ortak ROI: [8, 8, 632, 632].
- clean_subset: dönüşümsüz temiz alt küme.
- shift3: test görüntüsü ve GT kutularına x/y yönünde +3 piksel kaydırma.
- brightness80: test görüntüsünün parlaklığının 0.8 ile çarpılması; GT sabit.
- Referans görüntüler değişmez. Tahmin kutuları ortak ROI sınırlarında değerlendirilir.

## 3. Doğrulanmış deney sonuçları

### Ana eşik: IoU >= 0.50

| Yöntem | Koşul | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO11n | clean_subset | 287 | 12 | 13 | 95.9866% | 95.6667% | 95.8264% |
| YOLO11n | shift3 | 284 | 13 | 16 | 95.6229% | 94.6667% | 95.1424% |
| YOLO11n | brightness80 | 287 | 13 | 13 | 95.6667% | 95.6667% | 95.6667% |
| K3-Closing | clean_subset | 18 | 7214 | 282 | 0.2489% | 6.0000% | 0.4780% |
| K3-Closing | shift3 | 6 | 2146 | 294 | 0.2788% | 2.0000% | 0.4894% |
| K3-Closing | brightness80 | 0 | 367 | 300 | 0.0000% | 0.0000% | 0.0000% |

### Ek eşik: IoU > 0.33

| Yöntem | Koşul | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO11n | clean_subset | 288 | 11 | 12 | 96.3211% | 96.0000% | 96.1603% |
| YOLO11n | shift3 | 287 | 10 | 13 | 96.6330% | 95.6667% | 96.1474% |
| YOLO11n | brightness80 | 288 | 12 | 12 | 96.0000% | 96.0000% | 96.0000% |
| K3-Closing | clean_subset | 89 | 7143 | 211 | 1.2306% | 29.6667% | 2.3633% |
| K3-Closing | shift3 | 45 | 2107 | 255 | 2.0911% | 15.0000% | 3.6705% |
| K3-Closing | brightness80 | 8 | 359 | 292 | 2.1798% | 2.6667% | 2.3988% |

## 4. Temiz alt kümeye göre F1 değişimi

| Yöntem | Koşul | F1 düşüşü (yüzde puan) |
|---|---|---:|
| YOLO11n | shift3 | +0.6840 |
| YOLO11n | brightness80 | +0.1597 |
| K3-Closing | shift3 | -0.0114 |
| K3-Closing | brightness80 | +0.4780 |

YOLO11n iki yapay bozulmada da yüksek konum tespit başarısını korumuştur. K3-Closing yönteminin kaydırmadaki küçük F1 artışı, recall değerinin düşmesi ve yanlış pozitiflerin azalmasıyla birlikte değerlendirilmelidir. Parlaklık koşulunda K3-Closing ana eşikte doğru eşleşme üretememiştir.

## 5. Ortak CPU benchmark

| Yöntem | Ortalama ms | Medyan ms | Türetilmiş FPS |
|---|---:|---:|---:|
| K1 | 5.2603 | 5.1679 | 190.1026 |
| K2 | 6.0306 | 5.9927 | 165.8201 |
| K3-Closing | 6.1096 | 5.7008 | 163.6760 |
| YOLO11n | 104.4569 | 103.4330 | 9.5733 |

Ölçümler aynı Intel i5-12500H cihazında 30 ortak test ID'si, üç tekrar, tek thread ve batch=1 protokolüne aittir. FPS, 1000/ortalama ms ile türetilir; uçtan uca video FPS'i değildir. Detect süreleri ortak CPU benchmark ile karıştırılmamıştır.

## 6. Görsel deney paneli

- Yedi kategorili Streamlit arayüzü.
- Hizalı PCB karşılaştırmaları ve GT/etiket görünürlük kontrolleri.
- K1/K2/K3 yöntem seçimi, kayıtlı ara işlem aşamaları.
- Ortak performans, CPU, YOLO sınıf ve boyut analizleri.
- Üç dayanıklılık koşulunun aynı örnek üzerinden karşılaştırılması.
- Bağımsız kapanış kaydından iki TP, bir FP ve bir FN hata incelemesi.
- Temiz testte 500/500/500, dayanıklılık koşullarında 50/50/50 kapsam doğrulaması.
- Yeni eğitim, canlı çıkarım veya sonuç dosyası değişikliği yapılmaz.

## 7. Sınırlılıklar

Klasik yöntem referans ve test görüntüsünü, YOLO yalnız test görüntüsünü kullanır. DeepPCB ön işlenmiş görüntüler içerir. Yapay kaydırma ve parlaklık değişimleri gerçek üretim koşullarının tamamını temsil etmez. ROI uygunluk seçimi nedeniyle sınır kusurlarına genelleme yapılamaz. AI destekli hata yorumları kesin nedensellik kanıtı değildir.

## 8. Kaynak ve doğrulama kayıtları

- [Bağımsız dayanıklılık doğrulaması](../data_evaluation/robustness_result_check_2026-12-18.json)
- [Dayanıklılık sonuç CSV](../data_evaluation/robustness_result_check_2026-12-18.csv)
- [Ortak CPU benchmark CSV](../data_evaluation/cpu_comparison_2026-12-18.csv)
- [Ortak hata analizi kapanışı](../data_evaluation/final_joint_error_analysis_2026-12-18.md)

Sonuçlar özgün kayıtlı dosyalardan okunmuştur; yalnızca gösterim için yuvarlanmıştır.
