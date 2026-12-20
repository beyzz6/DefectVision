# Klasik yöntemler ve deney kayıtları

[Kurulum ve demo komutları](../../README.md) proje kökünden çalıştırılır. Bu rehber IEEE raporunun Tablo II’sindeki yöntemleri mevcut dosyalarla eşleştirir. Rapor V3 ve V5 kısaltmalarını kullanır. Arayüz bunları Advanced V3 ve Advanced V5 olarak gösterir.

## Temiz test dosyaları

Aşağıdaki yollar `artifacts/classic/` köküne göredir. Her koşu dizininde `predictions.jsonl`, `run_meta.json` ve `stages/stage_index.csv` bulunur. Koşu adı deney kimliğidir. Tablo III için grafikler her profilin evaluator özetindeki IoU ≥ 0,50 satırını kullanır.

| Ekran | Yapılandırma | Koşu dizini | Özet CSV adı |
|---|---|---|---|
| K1 | `postopt_v1/configs/K1.json` | `postopt_v1/real/postopt-test-K1-v1` | `K1.csv` |
| K2 | `postopt_v1/configs/K2.json` | `postopt_v1/real/postopt-test-K2-v1` | `K2.csv` |
| K3 | `postopt_v1/configs/K3T15.json` | `postopt_v1/real/postopt-test-K3T15-v1` | `K3T15.csv` |
| Advanced V3 | `advanced_opt_v3/configs/K1-Advanced.json` | `advanced_opt_v3/real/advanced-K1-test-v1` | `K1-Advanced-V3.csv` |
| Advanced V5 | `advanced_opt_v5/configs/K1-Advanced-V5.json` | `advanced_opt_v5/real/advanced-K1-test-v5` | `K1-Advanced-V5.csv` |

Özet kopyaları `artifacts/ui_delivery/final_summaries_v1/` altındadır. `app/optimized_data.py` özetin SHA256 değerini ve koşu kimliği ile yapılandırmanın eşleşmesini denetler. V3 ve V5, detector içinde K1 varyantı olarak çalıştığından tek başına JSONL `method` alanı bu yöntemleri ayırmaya yetmez. Dondurma kayıtları tam çalışma alanında her yöntem dizininin `freeze.json` dosyasındadır.

- Görüntü listesi ve gerçek kutular `artifacts/classic/frozen_input_v1/manifest.csv` ve `ground_truth.jsonl` dosyalarından gelir. Arayüz `test` bölümünü seçer. Görüntü yollarının kökü `data/raw/PCBData/` dizinidir.
- YOLO11n tahminleri ve özeti `artifacts/ui_delivery/yolo_verified_v1/` altındaki `predictions.jsonl` ve `summary.csv` dosyalarından gelir. Tablo IV’ün sınıflı ölçümleri için `reports/results/yolo/yolo11n_test_results_001.json` kullanılır.
- `group90100/90100009`, `group90100/90100010` ve `group90100/90100059` için toplam 63 PNG vardır. Yollar ilgili koşunun dizinine göredir. Başka bir yöntemden görsel alınmaz.

## Algoritma ve parametreler

`src/classical/detector.py` içindeki `detect(reference, inspected, config)` aynı boyutta uint8 gri veya BGR görüntüler alır, kutuları ve ara görüntüleri döndürür. GT çıkarım girdisi değildir. Toleranslı fark, incelenen pikselin referanstaki 3×3 komşuluğun gri değer aralığına uzaklığıdır. Simetrik fark iki yöndeki uzaklığın büyüğünü kullanır.

| Yöntem | Fark ve işlem | Eşik | Bileşen alanı (piksel) | Padding (piksel) | Kutu filtresi |
|---|---|---:|---:|---:|---|
| K1 | Toleranslı fark | 40 | 75–500 | 10 | Kenar ≤ 65, oran ≤ 2 |
| K2 | İki görüntüye 3×3 Gauss (σ = 0), sonra toleranslı fark | 40 | 150–1.000 | 8 | Kenar ≤ 65, oran ≤ 2 |
| K3 | Simetrik fark, eşikleme, 5×5 kapama ve açma | 15 | 125–2.000 | 8 | Genişletmeden önce 3 piksel aralıkla birleştirme |
| Advanced V3 | Toleranslı fark, histerezis | 10 / 40 | 50–500 | 12 | Kenar ≤ 80, oran ≤ 2 |
| Advanced V5 | V3 akışı ve en az 0,19 yoğunluk | 10 / 40 | 50–500 | 12 | Kenar ≤ 80, oran ≤ 2 |

Histerezis alt eşiği geçen bileşenlerden en az bir pikseli üst eşiği geçenleri tutar. Sekiz komşuluk kullanılır. Alan bağlı piksel sayısıdır. Yoğunluk, bu alanın genişletme öncesi kutu alanına oranıdır. Kenar ve oran filtreleri genişletilmiş, görüntüye sığdırılmış kutuya uygulanır.

Kutu koordinatları orijinal görüntüde yarı açık `[x1, y1, x2, y2]` biçimindedir. Klasik kutularda `class_id` ve `confidence` null kalır. Geçerli boş tahmin `boxes: []` ile gösterilir. Gri görüntüler filtre öncesini, `difference` farkı, `binary` eşik maskesini gösterir. `cleaned` yalnız K3’te morfoloji sonrasını içerir.

## Diğer ölçümler ve sınırlar

**CPU ve dayanıklılık (Tablo V–VI).** Klasik özetler `artifacts/classic/final_benchmark_robustness_v1/cpu_summary.csv` ve `robustness_summary.csv` dosyalarındadır. YOLO11n için `reports/results/yolo/` altında `yolo11n_cpu_results_001.json` ve `yolo11n_robustness_comparison.csv` kullanılır.

- CPU süresi, bellekteki tek örneğin ön işlem, tespit ve son işlemini kapsar. Ortak 30 kimlik, tohum 42, tek iş parçacığı, 5 ısınma ve 3 tekrar ile yöntem başına 90 süre kaydedildi. Batch JSONL süreleri CPU grafiğine girmez. YOLO11n kaydı farklı bir oturuma aittir.
- Beş klasik yöntem CPU ve dayanıklılık için aynı güncel detector ile çalıştı. Advanced V5 dışındaki dört yöntemin tarihsel detector hash’leri farklıdır. Kod sürümlerinin eşdeğerliği doğrulanmadı.
- Temiz testte ROI kapalıdır. Dayanıklılıkta aynı 50 çiftin üç görünümünde `[8, 8, 632, 632]` kullanılır. Referans değişmez. ROI dışı fark, K3’te ayrıca morfoloji çıktısı sıfırlanır ve kutular kırpılır. F1 kaybı temiz alt küme ile bozulmuş koşul arasındaki yüzde puan farkıdır.

**Kararlılık (Bölüm III-D ve Tablo VII).** `artifacts/classic/trainval_cv_supplement_v1/` altında `comparison.csv` içindeki V5 satırı, `sensitivity.csv` ile `sensitivity_addendum_v1.csv` birleşimindeki 46 benzersiz parametre–değer çifti ve `ablation.csv` kullanılır. 1.000 geliştirme çifti yedi PCB grubunu bölmeden beş bölüme ayrılmıştır. Sabit Advanced V5 için eşit ağırlıklı ortalama F1 %81,50, örnek standart sapması 9,66 yüzde puan, sayaçlardan hesaplanan birleşik mikro F1 %79,58’dir.

Ablasyonda pozitif katkı, bileşen kaldırıldığında F1’in düştüğü bölümü ifade eder. Padding, kutu örtüşmesini ve geometrik filtrelerden geçişi birlikte etkiler. Katkılar toplanamaz. Maksimum alan filtresinin kaldırılması birleşik F1’i artırmış olsa da yapılandırma korunmuştur. Geliştirme sonuçları bağımsız test performansı olarak yorumlanmamalıdır.

## Yazılım kontrolleri

Demoda `python -B scripts/verify_streamlit_demo.py --pages` ile dosyaları ve sonuç sayfalarını denetleyin. Tam kaynak deposunda klasik modülün yazılım testleri ve komut seçenekleri aşağıdaki şekilde incelenebilir. `--help` deney başlatmaz.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/classical
.\.venv\Scripts\python.exe -B -m src.classical.run --help
.\.venv\Scripts\python.exe -B -m src.classical.benchmark --help
```

Sentetik örnekler ve mock sonuçları sunum metriklerine girmez. Çıkarım hataları `errors.jsonl`, görsel kaydetme hataları `stage_errors.jsonl` içinde ayrı tutulur. Demo, çalıştırma ortamındaki kişisel klasörlere ihtiyaç duymadan kayıtlı sonuçları okur.
