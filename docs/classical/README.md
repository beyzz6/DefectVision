# DefectVision klasik görüntü işleme modülü

**Teknik deney notları** · Beyza Ayan · 18 Aralık 2026

Modül, hizalı bir referans ve incelenen PCB çiftinden sınıfsız kusur adayları çıkarır. Bu notlar deneylerin izlenmesi ve tekrarı içindir. Akademik metin ve sunum ekibin sorumluluğundadır.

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

Gri referans R ve incelenen görüntü T için K1 ve K3 farkı `D = absdiff(R,T)` ile hesaplar. Böylece uint8 çıkarmada taşma olmaz. K2 için `D = absdiff(G(R),G(T))`, G ise 3×3 Gauss filtresidir. Her yöntemde `B = 255 × 1[D > threshold]`. K3 açmada önce erozyon sonra genişleme, kapamada önce genişleme sonra erozyon uygular. Yapı elemanı 3×3 dikdörtgendir. Açma ince bölgeleri silebilir, kapama komşu bölgeleri birleştirebilir. Alan, kutunun yüzölçümü yerine bileşenin ön plan piksel sayısıdır. Padding sıfırken kutu `[x,y,x+w,y+h)` biçimindedir.

### Validation ve yöntem seçimi

[Validation karar kaydına](../validation_decision.md) göre toplam **12 koşu** tamamlandı. Her aday aynı 200 sabit `val` örneği ve aynı GT ile değerlendirilir. Eksik koşular seçime alınmaz.

1. **Dokuz K1 koşusu.** `threshold` değerlerini 15, 30, 60 sırasıyla ele alın. Her eşik için `min_area` değerlerini 2, 5, 10 sırasıyla deneyin. Diğer ayarları sabit tutun. Ortak eşik ve minimum alanı yalnızca K1 sonuçlarından seçin.
2. **Üç ek koşu.** Seçilen ortak değerlerle sırasıyla K2, K3-Opening ve K3-Closing çalıştırın. K3 için iki morfoloji adayından birini seçin. En iyi klasik yöntemi yalnızca validation sonuçlarına göre belirleyin.

IoU ≥ 0,50 için önce en yüksek mikro F1@0.50, eşitlikte en yüksek recall, ardından en düşük FP tercih edilir. Eşitlik sürerse sabit sıradaki ilk aday seçilir. K3 için Opening, Closing'den önce gelir.

Ortak evaluator'ın TP, FP ve FN toplamlarından `F1 = 2TP / (2TP + FP + FN)` ve `recall = TP / (TP + FN)` değerlerini hesaplayın. Oranları kesin kesirlerle veya tamsayı çapraz çarpımıyla karşılaştırın. Payda sıfırsa oranı 0 kabul edin. Yalnızca gösterim için yuvarlayın.

Resmî testten önce K1, K2 ve K3 için nihai config dosyalarını ve SHA256 değerlerini dondurun. Nihai testte parametreleri değiştirmeyin.

### Dondurulan temiz test ayarları · 18 Aralık 2026

[Karar kaydı](../../reports/results/classic/config_freeze.json) dört adayın validation ölçümlerini, kaynak koşularını, kod sürümlerini ve SHA256 değerlerini içerir. Ortak eşik 15 ve minimum alan 10 ile K3-Closing en yüksek mikro F1 değerini aldı (%0,7614). `configs/classic.json` seçilen `configs/classical/K3-Closing.json` dosyasının birebir kopyasıdır.

Resmî temiz test için `configs/classical/` altındaki `K1.json`, `K2.json` ve `K3-Closing.json` ayrı deney kimlikleriyle kullanıldı. Üçünde de ROI null. Opening yalnız validation adayıdır. Çalıştırmadan önce dosyaların SHA256 değerlerini karar kaydıyla karşılaştırın. JSON biçimlendirmesini ve LF satır sonlarını koruyun.

### ROI ve ara görüntüler

Ana temiz deneyde `roi: null` kullanılır. Dayanıklılık deneyinde Elif'in seçtiği ortak 640×640 alt küme için `[8,8,632,632]` değeri temiz alt küme dahil tüm koşullarda aynıdır. Görüntü kesilmez. Sol üst dahil, sağ alt hariçtir. K2 tam görüntüye Gauss uyguladığı için ROI dışındaki farklar ilk iç pikselleri etkileyebilir.

`reference_gray` ve `test_gray` filtre öncesi görüntülerdir. `difference` mutlak farkı, `binary` morfoloji öncesi eşik maskesini tutar. `cleaned` yalnızca K3'te doludur. Bağlı bileşenler K3'te cleaned, diğerlerinde binary üzerinden hesaplanır.

`n_clipped_predictions` görüntü sınırlarına sığdırılmış ve padding uygulanmış kutulardan ROI kesişiminde koordinatları değişip pozitif alanını koruyanları sayar. Maskelemede kaybolan bölgeler sayılmaz.

## Manifest ve batch kullanımı

Manifest başlığı tam olarak şu sırada olmalıdır.

```csv
sample_id,group_id,reference_path,test_path,annotation_path,split,width,height
```

`sample_id` grup ve örnek kökünden oluşur, manifest genelinde benzersizdir. Dosya yolları veri köküne göre göreli POSIX biçimindedir. Split `train`, `val` veya `test` olmalıdır. Boyutlar her iki görüntüyle eşleşmelidir. `annotation_path` zorunlu bir sütundur. Detector etiket dosyasını okumaz.

Gerçek girdiler ve komutlar aşağıdaki tekrar bölümünde yer alır.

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
- Tahmin satırlarında ek durum alanı yoktur. Tamlık denetimi koşu metadata’sında yapılır.

## Gerçek sonuçların okunması

[Sayısal kayıtlar](../../reports/results/classic/) sınıftan bağımsız kutu değerlendirmesini içerir. Her CSV'de oranlar 0–1 aralığındadır. Ana kural IoU ≥ 0,50, ek kural IoU > 0,33. IoU kesişim alanının birleşim alanına oranıdır. Precision = TP/(TP+FP). Ortalama eşleşme IoU’su yalnız TP’leri kapsar. TP yoksa alan boştur. Piksel doğruluğu ve sınıflı mAP kullanılmadı.

200 validation çiftinde 1185 GT vardı. K1'in en yüksek ana mikro F1 değeri %0,4854 ile 15/10 ayarında bulundu. Aynı ayarlarda K2 %0,4471, Opening %0,3955, Closing %0,7614 verdi. K3-Closing bu nedenle seçildi. Test verisi ayar seçimine girmedi.

500 ayrı temiz test çiftinde 3140 GT için ana sonuçlar aşağıdadır.

| Yöntem | TP | FP | FN | Precision % | Recall % | Mikro F1 % |
|---|---:|---:|---:|---:|---:|---:|
| K1 | 89 | 55215 | 3051 | 0,1609 | 2,8344 | 0,3046 |
| K2 | 129 | 103371 | 3011 | 0,1246 | 4,1083 | 0,2419 |
| K3-Closing | 182 | 77247 | 2958 | 0,2351 | 5,7962 | 0,4518 |

Çok sayıda yanlış alarm precision değerini düşürdü. GT kutularının büyük kısmı da eşleşmedi. K3 için ek eşikte F1 %2,2490 oldu. Kutu geometrisi bu farkın bir bölümünü açıklayabilir. Kenar kaymaları, parlaklık değişimleri ve bileşen birleşmeleri olası mekanizmalardır. Bu kayıtlarla her hatanın nedeni kesinleştirilemez.

**K3 görsel incelemesi.** `group90100` içinde 90100059 bağlantısı ve 90100009 kopukluğu sırasıyla 0,524949 ve 0,560928 IoU ile eşleşti. İlk görüntüde 602 FP'nin 583'ü GT ile kesişmiyor. Seçilen FP iletken konturunu izliyor. 90100010'da maske sinyali koruduğu halde bağlam kutusu küçük kaldı (0,398922). Bu kutu ana eşikte TP sayılmadı. [İnceleme](../../reports/results/classic/error_review.csv) AI desteklidir. Bağımsız insan incelemesi iddia edilmiyor.

**Dayanıklılık.** Elif'in aynı 50 ID ve 300 GT içeren üç manifesti kullanıldı. K3-Closing ve ROI sabitti. Temiz alt küme, (3,3) kaydırma ve 0,8 parlaklık için ana TP sayıları sırasıyla 18, 6 ve 0 oldu. Her birinde kırpma sayısı sıfırdı. Bu sayı maskeleme etkisini ölçmez. Her koşuda üç ID için 15 PNG ve aşama indeksi teslim paketindedir.

## CPU ölçümü

Intel Core i5-12500H, 16 GiB RAM ve ASUS Recommended profili kullanıldı. Ayrı süreçlerde 1 OpenCV thread, batch 1, toplam 5 ısınma ve aynı sıralı 30 çift üzerinde 3 tekrar uygulandı. Bellekteki detect çağrısı ön ve son işlemleri kapsar. Disk okuma, çıktı yazımı ve ısınma hariçtir. Batch elapsed_ms bu ölçüme katılmaz.

| Yöntem | Ortalama ms | Medyan ms | FPS (1000 / ortalama ms) |
|---|---:|---:|---:|
| K1 | 5,2603 | 5,1679 | 190,10 |
| K2 | 6,0306 | 5,9927 | 165,82 |
| K3-Closing | 6,1096 | 5,7008 | 163,68 |

Windows sürümü ölçümden sonra sorgulandı. `cpu_environment_supplement.json` bu ayrımı ve ID SHA256 değerini kaydeder. Işıl, 270 klasik ve 90 YOLO11n ölçümünü aynı sıralı 30 ID ve ortak protokol üzerinden doğruladı. [CPU karşılaştırması](../../reports/results/data_evaluation/cpu_comparison_2026-12-18.md) ve [sayısal tablo](../../reports/results/data_evaluation/cpu_comparison_2026-12-18.csv) ile hız teslimi kapandı. Fiziksel ölçüm bağımsız olarak tekrarlanmadı. FPS tek çağrı gecikmesinden türetilir, disk ve model yükleme sürelerini içermez.

## Pilot ve nihai inceleme

[Ekip durum kaydı](../../reports/results/data_evaluation/work_status_2026-12-18.json) 12 çiftlik pilot incelemesinin kaynak etiketleri korunarak kapandığını doğruluyor. Özgün pilot gözlemleri ve işaretleri korundu. Işıl, Beyza’nın AI destekli yorumlarını ve sayısal kontrolleri [18 Aralık tarihli kapanış kaydında](../../reports/results/data_evaluation/final_joint_error_analysis_2026-12-18.md) belgeleyerek iki TP, bir FP ve bir FN için ortak hata analizini tamamladı.

## Tek koşuyu yeniden üretme

[run_sources.csv](../../reports/results/classic/run_sources.csv) her koşunun kaynak commit, metadata, manifest ve config yollarını ve SHA256 değerlerini içerir. Detector commit `cd0bda5d7aa83862ebf17321db9f6f771059e7bb`, Git blob `af9d30dfca657ab1befdcffe2bfb75680939da78`. Dondurma kaydındaki dosyalarla birlikte ilgili sürümün yerel girdileri gerekir. GT yalnız değerlendirmeye aittir.

Aşağıdaki PowerShell bloğu tek bir kayıt seçer. Örnek ID yerine tabloda bulunan bir ID girilir. Kod, tekrar çıktısını ayrı bir köke yazar. Kayıtlı resmî koşuları değiştirmeyin. Yeni resmî ölçüm için ekip onayı gerekir.

```powershell
$id = 'clean-test-K3-closing-v1'
$r = @(Import-Csv reports/results/classic/run_sources.csv | Where-Object experiment_id -eq $id)
if ($r.Count -ne 1) { throw 'Deney ID' }
$r = $r[0]
foreach ($k in 'metadata','config','manifest') {
    if ((Get-FileHash $r.$k).Hash -ne $r.($k+'_sha256')) { throw $k }
}
$m = Get-Content -Raw $r.metadata | ConvertFrom-Json
$py = '.\.venv\Scripts\python.exe'
$out = "artifacts/classic/replay/$([guid]::NewGuid())"
$root = 'data/raw/PCBData'
$extra = @()
if ($id -like 'pilot-*') {
    $root = 'artifacts/data/beyza_pilot_data/PCBData'
    foreach ($row in (Import-Csv $r.manifest)) {
        if ($row.split -eq $m.split) { $extra += @('--stage-id',$row.sample_id) }
    }
}
if ($id -like 'robustness-*') {
    $root = 'artifacts/classic/robustness_2c9c2feb_posix_v1/input'
    foreach ($n in '00041203','00041212','00041213') { $extra += @('--stage-id',"group00041/$n") }
}
$common = @('--manifest',$r.manifest,'--config',$r.config,'--data-root',$root,
            '--experiment-id',$id,'--split',$m.split,'--real','--output-dir',$out)
if ($id -like '*-benchmark-*') {
    $ids = 'artifacts/classic/frozen_input_v1/benchmark_test_ids.txt'
    if ((Get-FileHash $ids).Hash -ne $m.sample_ids_sha256) { throw 'ID SHA256' }
    $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
    & $py -B -m src.classical.benchmark @common --sample-ids $ids --threads 1 --warmup 5 --repeats 3
} else {
    & $py -B -m src.classical.run @common --condition $m.condition @extra
}
```

Özgün tahminler `artifacts/classic/real/<experiment_id>/`, CPU ölçümleri `artifacts/classic/benchmark/real/<experiment_id>/` altındadır. Paket ve özet denetimi için [kabul kaydına](../../reports/results/classic/acceptance.md) bakın.
