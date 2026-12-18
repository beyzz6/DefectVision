# YOLO11n yeniden üretim ve teslim

## Gerçek eğitim kaydı

`yolo11n_full_001` Colab'da Tesla T4 üzerinde doğrudan Ultralytics 8.3.202 ile eğitildi. Kaynak commit `59037c60fcfc49b82da8f81fb2a38de73b73f4e0`. Eğitim 800 görüntü, validation 200 görüntü, 30/30 epoch, batch 8, 640 px, seed 42, workers 2, optimizer auto ve deterministic açık olarak kaydedildi. Gerçek ayarlar için `artifacts/yolo/training/yolo11n_full_001/` altında args.yaml, results.csv, colab_run_info.json ve source/configs/yolo.json dosyalarını birlikte okuyun. CSV'nin en yüksek validation mAP50-95 değeri 30. epoch'tadır. Checkpoint'in kesin epoch alanı boş kalır.

[Notebook](../../notebooks/yolo_train.ipynb) ileride izinli eğitim için proje koşucusunu gösterir. Tarihsel oturum doğrudan Ultralytics kullandığından defterin birebir tekrar garantisi yoktur. Onay `unconfirmed`. Başlangıç ağırlığı yolo11n.pt yerelde eksik. Colab'ın bildirdiği hash bağımsız doğrulanamadı. İçe aktarıcı bu beyanı doğrulanmış hash alanından ayrı tutar ve iki Ultralytics sürüm anahtarını kontrol eder. Mevcut model_meta.json ve validation kararı değişmeden kullanılır.

## Çevrimdışı doğrulama

Depo kökünde mevcut .venv ile çalışın. Aşağıdaki ilk iki üretim komutu yalnızca yeni hedefler içindir. Aynı hedefleri yeniden kullanmayın. Resmî dört dosyanın adları ve SHA256 değerleri [teslim kaydı](../../reports/results/data_evaluation/test_delivery_2026-12-18.json), [ID kaydı](../../reports/results/data_evaluation/benchmark_test_ids.json) ve [dayanıklılık kaydından](../../reports/results/data_evaluation/robustness_inputs_2026-12-18.json) alınır. Kaynak konumu Python Path.home() altındaki Documents klasörüdür.

~~~powershell
.\.venv\Scripts\python.exe -m src.yolo.official prepare
.\.venv\Scripts\python.exe -m src.yolo.delivery build
.\.venv\Scripts\python.exe -m src.yolo.delivery verify artifacts/yolo/delivery/yolo_ui_validation_demo_001.zip
~~~

`artifacts/yolo/official_inputs/verification.json` tam veri, arşiv, model ve koşul kontrollerini kaydeder. full ve metadata ayrı tutulur. benchmark dizinindeki 30 ID özgün sıradadır. robustness arşivindeki 271 Windows adı yalnızca çıkarılırken yorumlanır. Manifest, GT ve koşul baytları korunur. Her koşulun kendi GT'sini kullanın. 50 ortak örnek, koşul başına 300 kutu, seed 42 ve ROI [8, 8, 632, 632] kontrol edilir. Kaynak dönüşümü ve piksel karşılaştırması yeniden yapılmaz. YOLO tam görüntüyü alır. ROI işlemi ortak değerlendirme aşamasına aittir.

`artifacts/yolo/delivery/` altında colab_training_001.json arşivdeki kısmi ortamı, windows_cpu_001.json yerel ortam ile eski değerlendirme ortamını, yolo_delivery_inventory_001.json dosya kimliklerini gösterir. Eksik ortam alanları null kalır. Demo ZIP'i 8 seçilmiş gerçek validation örneği içerir. Açılan dizin veri köküdür. README dosyasındaki alanları kullanın. Loader çağrısı `get_sample_ids(manifest, split="val")` olmalı. app/main.py varsayılan test filtresiyle liste boş kalır. Doğrudan görüntülemek için previews klasörünü açın. Referans görüntüleri pakette yoktur. Örneklerden test metriği çıkarılamaz.

## Gelecekteki gerçek deneyler

Aşağıdaki A–D adımlarını yalnızca çalışma kararı verildiğinde, aynı PowerShell oturumunda depo kökünden çalıştırın. Her adım için yeni bir deney kimliği gerekir. Eşik validation üzerinde donduruldu. Confidence 0.50, NMS IoU 0.50, max_det 300, 640 px ve CPU korunur. Teste göre yeniden seçim yapılmaz.

~~~powershell
$ErrorActionPreference = 'Stop'
$py = '.\.venv\Scripts\python.exe'
$base = 'artifacts/yolo'
$full = "$base/official_inputs/full"
$rob = "$base/official_inputs/robustness"
$model = "$base/training/yolo11n_full_001/weights/best.pt"
$meta = "$base/imported/yolo11n_full_001/model_meta.json"
$decision = "$base/real/thresholds/yolo11n_val_sweep_001/threshold_decision.json"
$manifestHash = '594eacf92f2c60a4aedfbba9342122ee6dc0bf09b13870b94e7623cf46f6b0f0'
$modelHash = '7ebc5ac651821f48301a53a67fee6da1a65c49f11738dd593dd43fef8955242a'
$methodHash = '28750d49eb94d2ebe7be7ce8b27b884f00548b1a80ebf543533f1c668d3d9180'
if ((Get-FileHash "$full/manifest.csv").Hash -ne $manifestHash) { throw 'Manifest değişti' }
if ((Get-FileHash "$full/ground_truth.jsonl").Hash -ne '79efe83a6259b7108a3830121f8ca2b5ad0b83ec4cbfd75a4cda4401577a65b9') { throw 'GT değişti' }
if ((Get-Content $decision -Raw | ConvertFrom-Json).method_config_sha256 -ne $methodHash) { throw 'Karar değişti' }

# A — Üç koşul
& $py -m src.yolo.robustness --real --input-root $rob --data-root $rob --condition all --experiment-id yolo11n_robust_001 --model-path $model --training-meta $meta --decision $decision --expected-sha256 $modelHash --expected-method-sha256 $methodHash --official-manifest "$full/manifest.csv" --expected-official-manifest-sha256 $manifestHash
if ($LASTEXITCODE) { throw 'Dayanıklılık çalışması başarısız' }

# B — Elif için üç dizinde beşer dosya, ZIP doğrulaması ve SHA256
& $py -m src.yolo.official package "$base/real/robustness/yolo11n_robust_001" "$base/delivery/yolo11n_robust_001.zip"
if ($LASTEXITCODE) { throw 'Teslim kontrolü başarısız' }

# C — 500 temiz test örneği
& $py -m src.yolo.evaluation --real --split test --experiment-id yolo11n_test_001 --manifest "$full/manifest.csv" --ground-truth "$full/ground_truth.jsonl" --data-root $full --model-path $model --training-meta $meta --decision $decision --expected-sha256 $modelHash
if ($LASTEXITCODE) { throw 'Test değerlendirmesi başarısız' }

# D — Grafikler ve hata analizi
& $py -m src.yolo.results --split test --experiment-id yolo11n_test_results_001 --evaluation "$base/real/evaluation/yolo11n_test_001" --data $full --export $full --official-hash $manifestHash
if ($LASTEXITCODE) { throw 'Sonuç üretimi başarısız' }
~~~

B adımında her koşulun predictions.jsonl, errors.jsonl, run_meta.json, experiment.json ve method_config.json dosyaları kontrol edilir. Hata dosyası boş olmalıdır. D çıktısı `artifacts/yolo/results/test/yolo11n_test_results_001/` altındadır.

## E — Yalnız Beyza'nın bilgisayarında

[Benchmark yönergesindeki](benchmark.md) doğrulanmış paketin package.json bulunan kökünde, mevcut tek thread ortamını kullanın. Beyza'nın bildirdiği kurulum sonucu verified=true, confidence=0.50 ve thread=1. Tam ZIP ile ID dosyasını Documents altında tutun. Aşağıdaki komut tam paketi yeni bir dizine açar. Önceden açılmış doğru dizin varsa açma adımını atlayıp $full değişkenini o dizine ayarlayın.

~~~powershell
$ErrorActionPreference = 'Stop'
$py = '.\.venv\Scripts\python.exe'
$archive = "$HOME\Documents\DefectVision_YOLO_full_frozen.zip"
$full = "$HOME\Documents\DefectVision_YOLO_full_frozen"
$ids = "$HOME\Documents\benchmark_test_ids.txt"
$idsHash = '14c11e2888e5b8c434c0b715c2dee3bb08ed73f5026a405d6a6d31341b356ef1'
if ((Get-FileHash $archive).Hash -ne '96f4867a279e927e3aedf8a21432317d942a07c717212541494418d1ceeec124') { throw 'ZIP değişti' }
if ((Get-FileHash $ids).Hash -ne $idsHash) { throw 'ID dosyası değişti' }
if (Test-Path $full) { throw 'Yeni bir hedef seçin' }
Expand-Archive -LiteralPath $archive -DestinationPath $full
& $py -B -m src.yolo.benchmark --real --package . --manifest "$full\manifest.csv" --data-root $full --sample-ids $ids --ids-sha256 $idsHash --experiment-id yolo11n_clean_cpu_001
if ($LASTEXITCODE) { throw 'CPU ölçümü başarısız' }
~~~
