# DefectVision klasik görüntü işleme modülü

**Teknik kullanım rehberi taslağı** · Beyza Ayan · `feature/02-classical-vision`

Klasik modül, sağlam referans ile incelenen PCB görüntüsünü karşılaştırıp kusur olabilecek bölgelerin konumlarını döndürür. Kutu sayısı, ölçüm süresi ve ara görüntüler deneyleri incelemeye yarar. Bu taslak akademik teslim raporu veya gerçek veri performans değerlendirmesi içermez.

Teknik sözleşmeler için [Ortak PRD v1.2 §3–8](../prd/00_Ortak_PRD.md) ve [kişisel PRD §2–5](../prd/02_Beyza_Ayan_PRD.md) geçerlidir.

## Ortam ve dosyalar

Komutları proje kökünden PowerShell ile çalıştırın. Yerelde doğrulanan ortam Python 3.12.16, NumPy 1.26.4 ve opencv-python 4.10.0.84 kullanıyor. Testler standart kütüphanedeki unittest ile çalışır. Görselleri OpenCV ve NumPy üretir.

| Yol | Görev |
|---|---|
| `src/classical/detector.py` | Tek görüntü çiftinde K1, K2 veya K3 çıkarımı |
| `configs/classic.json` | Validation ile seçilen K3-Closing ayarları |
| `src/classical/synthetic_experiment.py` | Sabit beş senaryo ve dört aday |
| `src/classical/visualize_synthetic.py` | Kayıtlı sentetik çıktılardan altı PNG |
| `src/classical/run.py` | Manifest üzerinden toplu çıkarım |
| `src/classical/benchmark.py` | Sabit ID listesiyle CPU süre ölçümü |
| `tests/classical/` | Detector, batch ve benchmark testleri |
| `artifacts/classic/` | Yerel deney çıktıları |

### Birim ve entegrasyon testleri

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/classical
```

Testlerin başlangıç değerleri deney config dosyasından bağımsızdır. Batch ve benchmark testleri geçici sentetik dosyalar kullanır.

## Sentetik deneyi çalıştırma

Mevcut `synthetic-comparison-v1` sonuçlarından görsel üretmek için doğrudan görselleştirme komutuna geçin. Yeni bir deney için daha önce kullanılmamış bir ID seçin. Aşağıdaki örnek, veri kümesi veya ortak evaluator gerektirmez.

```powershell
.\.venv\Scripts\python.exe -B -m src.classical.synthetic_experiment --experiment-id synthetic-comparison-v2
```

Modül `artifacts/classic/mock/<experiment_id>/` dizinini oluşturur ve mevcut deneyin üzerine yazmayı reddeder. Sabit ayarlarını kendi içinde tutar. Her adayın gerçek ayarları kendi `config.json` dosyasındadır. İnce kusur, izole gürültü, iç boşluk, yakın kusurlar ve kopuk iletken senaryoları 40 satır × 60 sütun olarak üretilir.

- `inputs/` referans ve incelenen PNG çiftlerini içerir.
- `summary.csv` her aday ve senaryo için beklenen kusur, tahmin kutusu ve ön plan piksel sayılarını içerir. Ön plan sayımı minimum alan filtresinden önce yapılır.
- `K1/`, `K2/`, `K3-Opening/` ve `K3-Closing/` içinde config, tahminler, `stages/` ve `overlays/` bulunur. İki K3 ayarı aynı yöntemin adaylarıdır.
- Adayların kendi `predictions.jsonl` dosyalarında aynı beş örnek kimliği korunur. Kök düzeyindeki toplu dosya kimlikleri `mock-{aday}/{senaryo}` biçiminde ayırır. Ortak ID ile inceleme için aday dosyalarını kullanın.
- `run_meta.json` deney kimliklerini, kaynak ve config hash değerlerini, sürümleri ve mock bilgisini kaydeder.

### Görselleştirme

```powershell
.\.venv\Scripts\python.exe -B -m src.classical.visualize_synthetic --experiment-dir artifacts/classic/mock/synthetic-comparison-v1
```

Parametre verilmezse aynı v1 klasörü seçilir. Yeni deney için yolu kendi deney dizininize göre değiştirin. Modül mevcut `summary.csv` ve PNG dosyalarını okur. Yalnızca `figures/` içindeki altı türetilmiş PNG'yi oluşturur veya yeniler. Kaynak CSV ve görüntüler korunur. Deney dosyaları Git dışında tutulduğundan yeni bir çalışma kopyasında önce sentetik deneyi üretmek gerekebilir.

| Dosya | İçerik |
|---|---|
| `01_box_counts.png` | Beklenen kusur sayısı ve dört adayın kutu sayıları |
| `02_foreground_pixels.png` | Analize giren maskenin sıfırdan farklı piksel sayısı |
| `03_thin.png`, `04_noise.png`, `05_neighbors.png` | Maske ve kırmızı kutu çizilmiş test görüntüsü |
| `06_broken_trace.png` | Referans, test, fark, eşik maskesi ve tespit |

Görüntü panelleri en yakın komşu yöntemiyle büyütülür. Tespit görsellerinde dikdörtgenin son pikseli `(x2-1, y2-1)` olarak çizilir. JSON koordinatları değişmez.

## Algoritma ve yapılandırma

`detect(reference, inspected, config)` aynı yükseklik ve genişlikte uint8 gri veya OpenCV BGR görüntüler alır. Sonuç `boxes, stages` çiftidir.

1. Girdileri doğrula ve gerekirse BGR'den griye dönüştür.
2. K1 görüntüleri doğrudan kullanır. K2 iki gri görüntüye aynı Gauss filtresini uygular. K3 bu filtreyi kullanmaz.
3. Mutlak farkı hesapla, varsa ROI dışını sıfırla ve sabit eşikle ikili maske oluştur.
4. Yalnız K3 için açma veya kapama uygula ve varsa ROI dışını tekrar sıfırla.
5. Bağlı bileşenleri bul, arka planı atla ve gerçek bileşen alanına göre filtrele. Kutulara padding uygula ve sınırları denetle.

| Alan | classic.json | Anlamı |
|---|---|---|
| `variant` | K3 | K1, K2 veya K3 |
| `grayscale` | true | Gri seviyede işleme zorunlu |
| `threshold` | 15 | Fark bu değerden büyükse ön plan. Geçerli aralık 0–255 |
| `min_area` | 10 | Kabul edilen en az bağlı piksel sayısı |
| `connectivity` | 8 | 4 veya 8 komşuluk |
| `padding` | 0 | Kutunun her kenarına eklenecek piksel sayısı |
| `gaussian_enabled` | false | Yalnız K2 için true |
| `gaussian_kernel`, `gaussian_sigma` | [3,3], 0 | Filtre boyutu ve sigma. Sıfır, OpenCV'nin otomatik sigma seçimini kullanır |
| `morphology_enabled` | true | Yalnız K3 için true |
| `morphology_operation` | closing | K3 için `opening` veya `closing`, diğerlerinde null |
| `morphology_kernel` | [3,3] | Dikdörtgen yapı elemanı. İki filtrede de etkin kernel boyutları en az 3 ve tek tamsayı olmalı |
| `roi` | null | Tam görüntü veya yarı açık tamsayı kutusu |

Varyant ve etkinlik bayrakları tutarlı olmalı. K1–K2 ve K1–K3 karşılaştırmalarında eşik, alan, bağlantılılık, padding ve kutu çıkarımını sabit tutun.

### Validation ve yöntem seçimi

[Validation karar kaydına](../validation_decision.md) göre toplam **12 koşu** planlanır. Her aday aynı 200 sabit `val` örneği ve aynı GT ile değerlendirilir. Eksik koşular seçime alınmaz.

1. **Dokuz K1 koşusu.** `threshold` değerlerini 15, 30, 60 sırasıyla ele alın. Her eşik için `min_area` değerlerini 2, 5, 10 sırasıyla deneyin. Diğer ayarları sabit tutun. Ortak eşik ve minimum alanı yalnızca K1 sonuçlarından seçin.
2. **Üç ek koşu.** Seçilen ortak değerlerle sırasıyla K2, K3-Opening ve K3-Closing çalıştırın. K3 için iki morfoloji adayından birini seçin. En iyi klasik yöntemi yalnızca validation sonuçlarına göre belirleyin.

IoU ≥ 0,50 için önce en yüksek mikro F1@0.50, eşitlikte en yüksek recall, ardından en düşük FP tercih edilir. Eşitlik sürerse sabit sıradaki ilk aday seçilir. K3 için Opening, Closing'den önce gelir.

Ortak evaluator'ın TP, FP ve FN toplamlarından `F1 = 2TP / (2TP + FP + FN)` ve `recall = TP / (TP + FN)` değerlerini hesaplayın. Oranları kesin kesirlerle veya tamsayı çapraz çarpımıyla karşılaştırın. Payda sıfırsa oranı 0 kabul edin. Yalnızca gösterim için yuvarlayın.

Resmî testten önce K1, K2 ve K3 için nihai config dosyalarını ve SHA256 değerlerini dondurun. Nihai testte parametreleri değiştirmeyin.

### Dondurulan temiz test ayarları · 18 Aralık 2026

[Karar kaydı](../../reports/results/classic/config_freeze.json) dört adayın validation ölçümlerini, kaynak koşularını, kod sürümlerini ve SHA256 değerlerini içerir. Ortak eşik 15 ve minimum alan 10 ile K3-Closing en yüksek mikro F1 değerini aldı (%0,7614). `configs/classic.json` seçilen `configs/classical/K3-Closing.json` dosyasının birebir kopyasıdır.

Resmî temiz test için `configs/classical/` altındaki `K1.json`, `K2.json` ve `K3-Closing.json` ayrı deney kimlikleriyle kullanılacak. Üçünde de ROI null. Opening yalnız validation adayıdır. Çalıştırmadan önce dosyaların SHA256 değerlerini karar kaydıyla karşılaştırın. JSON biçimlendirmesini ve LF satır sonlarını koruyun.

### ROI ve ara görüntüler

Ana temiz deneyde `roi: null` kullanılır. Dayanıklılık deneyinde Elif'in seçtiği ortak 640×640 alt küme için `[8,8,632,632]` değeri temiz alt küme dahil tüm koşullarda aynıdır. Görüntü kesilmez. Sol üst dahil, sağ alt hariçtir. K2 tam görüntüye Gauss uyguladığı için ROI dışındaki farklar ilk iç pikselleri etkileyebilir.

`reference_gray` ve `test_gray` filtre öncesi görüntülerdir. `difference` mutlak farkı, `binary` morfoloji öncesi eşik maskesini tutar. `cleaned` yalnızca K3'te doludur. Bağlı bileşenler K3'te cleaned, diğerlerinde binary üzerinden hesaplanır.

`n_clipped_predictions` görüntü sınırlarına sığdırılmış ve padding uygulanmış kutulardan ROI kesişiminde koordinatları değişip pozitif alanını koruyanları sayar. Maskelemede kaybolan bölgeler sayılmaz.

## Manifest ve batch kullanımı

**Girdi durumu** — Aşağıdaki gerçek veri komutları kullanım örneğidir. Bu çalışma kopyasında gerçek manifest, PCBData görüntüleri ve ortak benchmark ID listesi henüz hazır değil. Sentetik karşılaştırma klasörü tek başına batch manifesti sağlamaz.

Manifest başlığı tam olarak şu sırada olmalıdır.

```csv
sample_id,group_id,reference_path,test_path,annotation_path,split,width,height
```

`sample_id` grup ve örnek kökünden oluşur, manifest genelinde benzersizdir. Dosya yolları veri köküne göre göreli POSIX biçimindedir. Split `train`, `val` veya `test` olmalıdır. Boyutlar her iki görüntüyle eşleşmelidir. `annotation_path` zorunlu bir sütundur. Detector etiket dosyasını okumaz.

```powershell
.\.venv\Scripts\python.exe -B -m src.classical.run `
  --manifest artifacts/data/manifest.csv `
  --config configs/classical/K1.json `
  --data-root data/raw/PCBData `
  --split val --condition clean --experiment-id clean-val-K1-v1 `
  --output-dir artifacts/classic --real
```

Ara görüntüler için seçilen splitte bulunan her kimliğe bir `--stage-id` seçeneği ekleyin. `--condition` koşulu etiketler. Dönüştürülmüş veri ve ROI ayarı ayrıca sağlanmalıdır.

### Tahmin ve hata sözleşmesi

Her geçerli görüntü için `predictions.jsonl` dosyasına bir satır yazılır. Sentetik kayıt örneği aşağıdadır.

```json
{"schema_version":"1.0","sample_id":"mock/thin","split":"val","method":"K1","condition":"clean","width":60,"height":40,"boxes":[{"bbox":[20,10,25,11],"class_id":null,"confidence":null}],"elapsed_ms":null,"is_mock":true}
```

Kutular orijinal koordinatlarda yarı açık xyxy biçimindedir. Geçerli boş tahmin `boxes: []` olarak yazılır. Mock tahminlerde `elapsed_ms` null, gerçek batch çalışmasında yalnız çıkarım süresidir.

Çıktı yolu `<output-dir>/<mock|real>/<experiment_id>/` biçimindedir. Her çalıştırma için yeni deney ID kullanın. Mock veride `--mock`, gerçek veride `--real` seçin. Mock ve gerçek kayıtları birlikte değerlendirmeyin.

- `errors.jsonl` başarısız örnekleri kaydeder. Bu örneklere boş tahmin yazılmaz. `run_meta.json` içinde `complete` false olur ve CLI çıkış kodu 1 döndürür.
- `stages/stage_index.csv` içindeki `sample_id,stage,path` satırları deney dizinine göre PNG yollarını gösterir. Null aşamalar kaydedilmez.
- `stage_errors.jsonl` ve `n_stage_errors` görsel kayıt hatalarını ayrı tutar. Başarılı tahmin korunur.
- Ortak PRD §5'teki `status` alanının konumu Işıl ile netleştirilmelidir. Tahmin satırında ek alan yoktur.

## CPU benchmark

Ortak sabit ID dosyası UTF-8 biçiminde her satırda bir benzersiz `sample_id` içermelidir. Aşağıdaki `benchmark_ids.txt` yolu örnektir. Aynı split ve sıradaki ID'leri, aynı CPU ve kararlaştırılan thread ayarını tüm yöntemlerde kullanın.

```powershell
.\.venv\Scripts\python.exe -B -m src.classical.benchmark `
  --manifest artifacts/data/manifest.csv `
  --data-root data/raw/PCBData --config configs/classical/K1.json `
  --sample-ids artifacts/data/benchmark_ids.txt `
  --split test --experiment-id clean-test-K1-benchmark-v1 `
  --warmup 5 --repeats 3 --real
```

Bu test komutunu ancak veri denetimi ve config dondurma tamamlandığında kullanın. `--threads` verilmezse geçerli OpenCV ayarı korunur. Verilirse ölçüm sonunda eski ayara dönülür. OpenCV ayarı diğer kütüphanelerin thread sayılarını belirlemez.

Görüntüler önce belleğe yüklenir. Beş ısınma çağrısı deney geneli içindir. Her tekrarda ID başına tek çift ölçülür. Ön işleme, çıkarım ve son işlem dahildir. Disk okuma, ısınma ve çıktı yazımı hariçtir. Varsayılan `artifacts/classic/benchmark/<mock|real>/<experiment_id>/` altında `measurements.csv` her tekrarı, `run_meta.json` ortalama, medyan, ID sırası, hash ve ortam bilgilerini tutar. Mock benchmark süreleri yalnız altyapıyı sınamak içindir. Batch süreleri ortak CPU karşılaştırmasında kullanılmaz.

## Ekip entegrasyonu ve sınırlamalar

| Sorumlu | Beklenen girdi veya teslim |
|---|---|
| Işıl | Pilot için `artifacts/data/pilot_manifest.csv` ve `pilot_gt.jsonl`. Ardından doğrulanmış `manifest.csv`, `ground_truth.jsonl`, `dataset_meta.json` ve evaluator çıktıları `summary.csv`, `per_image.csv`, `per_class_recall.csv` |
| Beyza | Pilot görsel incelemesi `pilot_review.csv`, pilot tahminleri `pilot_predictions.jsonl`, aday config ve tahminleri, seçili PNG'ler, benchmark ve hata inceleme kayıtları. Pilot teslim adı batch çıktısından ayrıca düzenlenir |
| Elif | Dayanıklılık koşulu başına `manifest.csv`, `ground_truth.jsonl`, `condition.json`, dönüştürülmüş görüntüler ve ortak ROI. Kayıtlı tahminleri ve aşamaları tüketir |
| Elif ve Nisanur ile ortak | CPU ölçümü için sabit örnek listesi, cihaz ve thread kararı |

Yöntem hizalanmış görüntü çiftleri varsayar. Kayma ve parlaklık farkları yanlış alarm üretebilir. Gauss eşik çevresindeki bölgeleri değiştirebilir, açma ince kusurları silebilir, kapama yakın bölgeleri birleştirebilir. Klasik yöntem sınıf veya güven skoru üretmez. Sentetik sayımlar gerçek veri F1, IoU veya hız ölçümü yerine kullanılamaz.
