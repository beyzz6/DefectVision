# Ortak kutu değerlendirmesi

PR doğrulaması proje kökünden `python -m pytest -q` ile yapılır; varsayılan
dosya keşfi de çalışır. Tam koşu, YOLO testlerinin PyTorch/Ultralytics dahil
bağımlılıklarının kurulu olduğu ortamı gerektirir. Daraltılmış data/evaluation
koşusu tek başına kökten keşfin geçtiğini kanıtlamaz.

`tests/evaluation/test_cli_discovery.py`, gerçek pytest keşfinin `src/` altında
test bulmamasını ve `src.evaluation.classical_test_evaluation --help` CLI
çağrısının çalışmasını doğrular. Üretim modüllerinde `test_*.py` / `*_test.py`
adları kullanılmamalıdır. Klasik test teslim CLI'sinin güncel adı
`src.evaluation.classical_test_evaluation` olarak kullanılmalıdır.

`src.evaluation.evaluate` manifest, GT ve tahmin kayıtlarını okur. Yerel
sentetik duman testi herhangi bir görüntüyü veya modeli yüklemez.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -v
.\.venv\Scripts\python.exe -B -m src.evaluation.evaluate --manifest fixtures/mock/evaluation/manifest.csv --ground-truth fixtures/mock/evaluation/ground_truth.jsonl --predictions fixtures/mock/evaluation/predictions.jsonl --config fixtures/mock/evaluation/experiment.json
```

Sentetik örnekte 1 gerçek kutu, 1 aynı tahmin, 1 yinelenen tahmin ve 1 uzak
tahmin vardır. İki eşikte de beklenen TP=1, FP=2, FN=0 ve F1=0,5’tir.
`artifacts/evaluation/mock-clean-val-K1-v1/` altındaki çıktılar `is_mock=true`
olarak işaretlenir. Yeniden koşmak için yeni `experiment_id` veya başka
`--output-root` kullanılır.

`summary.csv` önce `IoU >= 0.50`, sonra `IoU > 0.33` satırını içerir.
`per_image.csv` ve `per_class_recall.csv` ana eşiğe aittir. Ek eşiğin ayrıntıları
`iou_gt_0_33/` altındadır. Eşleşme yoksa ortalama IoU CSV’de boş hücre olarak
kaydedilir. Payda sıfırsa ilgili oran 0’dır. Sınıf bazlı recall GT sınıfına göre
hesaplanır.

Tahmin satırında `status` yoksa değerlendirici `ok` kabul eder. `status`
verilmişse `ok` veya `error` olmalıdır. Gerçek başarılı tahminde `elapsed_ms`
sonlu ve sıfır veya pozitiftir. Geçerli `boxes: []` başarılı bir boş tahmindir.
Başarısız örnek için adaptör `status=error` satırı yazabilir veya tahmin
satırını atlayıp `--prediction-errors` ile verilen JSONL dosyasında hatayı bildirir.
Hata satırında `sample_id` ve boş olmayan bir `error` veya `reason` bulunur.
İki açıklama alanı birden verilirse aynı metni içermelidir. Aynı ID için
başarılı tahmin ve hata kaydı birlikte verilirse koşu reddedilir.
Eksik veya başarısız örnekler ölçülen kapsama alınmaz. Değerlendirici bunları
`errors.jsonl` dosyasına `reason` alanıyla kaydeder ve koşuyu `incomplete`
olarak işaretler.
Farklı yöntemler aynı doğrulanmış kapsamda ölçülecekse her koşuya aynı
`--eligible-ids` JSON listesi verilir.

Gerçek testten önce deney yapılandırmasına `manifest_sha256` ve
`method_config_sha256` yazılır. Son dondurulmuş yöntem yapılandırması
`--method-config` ile verilir. YOLO testinde `model_sha256` ve `--model` de
gerekir. `prediction_kind` değeri `classical` veya `yolo` olur. Adaptörün
kod SHA’sı ve ölçüm koşulları deney ayarında `prediction_code_sha` ve
`timing_scope` alanlarıyla kaydedilebilir.

## Klasik pilot teslimi ve toplu çalıştırma

[Örnek görev listesi](../configs/pilot_evaluation_tasks.example.json) K1, K2
ve K3 için ayrı `train` ve `val` görevleri tanımlar. JSON içindeki göreli
yollar görev listesinin bulunduğu klasöre göre çözülür. `batch_dir` içindeki
`predictions.jsonl`, `errors.jsonl`, `run_meta.json` ve `config.json` teslimin
özgün dosyalarıdır. Config başka konumdaysa göreve `method_config` yolunu ekleyin.
Hata yoksa `errors.jsonl` dosyası boş bırakılır. `experiment_id` değerlendirici
çıktısı için benzersiz bir ad olmalıdır. Batch koşusunun kendi `experiment_id`
değeri ön kontrol raporunda ayrıca kaydedilir.

Örnek JSON’u kendi batch dizinlerinize uyarladıktan sonra proje kökünden
PowerShell ile çalıştırın. `--report` isteğe bağlıdır ve yeni bir dosya yolu alır.

```powershell
.\.venv\Scripts\python.exe -B -m src.evaluation.run_batch --tasks configs/pilot_evaluation_tasks.example.json --check-only --report artifacts/evaluation/pilot-check.json
.\.venv\Scripts\python.exe -B -m src.evaluation.run_batch --tasks configs/pilot_evaluation_tasks.example.json --report artifacts/evaluation/pilot-run.json
```

Ön kontrol beklenen ID’leri ve örnek sayısını seçili manifest bölümünden
çıkarır. Eksik dosyalar ve ID’ler, yöntem/bölüm/koşul uyuşmazlıkları,
mock/real farkları ve batch `run_meta.json` içindeki manifest/config SHA256
uyuşmazlıkları raporlanır. Rapor kullanılan giriş dosyalarının ve görev
listesinin SHA256 değerlerini içerir. Geçerli `boxes: []` başarıyla işlenmiş
bir örnektir. Kayıp tahmin veya bildirilmiş batch hatası görevi engeller.

Çalıştırıcı doğrulanan görevleri ayrı ayrı mevcut değerlendiriciye verir.
Engellenen görev için metrik dosyası üretilmez. Herhangi bir görev engellenirse
genel rapor `incomplete` ve çıkış kodu 1 olur. Hatalı görev listesi gibi CLI
hataları 2 döndürür. `--check-only` ile bütün görevler geçerse durum `ready`
olur. Tam değerlendirilen liste `complete` olur. Mevcut rapor ve deney
dizinlerinin üzerine yazılmaz.

`mean_ms` ve `median_ms`, batch’in `timing_scope` alanıyla birlikte okunur.
Klasik pilotta bunlar batch detect süreleridir. CPU benchmark için PRD §7’deki
ayrı ısınma, tekrar ve ölçüm protokolü uygulanır.

## YOLO validation teslimi — Işıl'ın ortak değerlendirmesi

Bu akış Nisanur'un kaydettiği tahminleri okur; eğitim, çıkarım ve confidence
seçimi yapmaz. `src/yolo`, klasik adaptör, arayüz ve dayanıklılık koşucusunu
değiştirmez. PyTorch, Ultralytics, görüntü dosyaları veya ağırlık dosyası gerekmez.
Ortak sınıftan bağımsız TP/FP/FN ve F1, Nisanur'un sınıflı mAP sonuçlarından
ayrı tutulur. Test ve dayanıklılık görevleri bu toplu validation akışında reddedilir.

[Örnek YOLO görev listesi](../configs/yolo_validation_tasks.example.json),
PRD'deki 0.15/0.25/0.35/0.50 adaylarının her biri için bağımsız bir teslim dizini
tanımlar. Her dizinde Nisanur'un adaptörünün ürettiği şu dört dosya bulunmalı:

- `predictions.jsonl`
- `errors.jsonl` (hata yoksa boş dosya)
- `run_meta.json`
- `method_config.json` (o koşunun çözülmüş inference ayarları)

`method_config.json`, confidence değeri başlangıçta `null` olan kaynak
`configs/yolo.json` ile karıştırılmamalı. Başka konumdaysa göreve `method_config`+yolu yazılabilir. Görevin `method` değeri `yolo`, `split` değeri `val`,
`condition` değeri `clean` olmalıdır. Klasik görev listeleri aynı biçimde çalışır.

Gerçek YOLO tesliminde `expected_manifest_sha256`,
`expected_ground_truth_sha256`, `expected_images` ve `expected_model_sha256`
kilitleri gerekir. Manifest/GT dosyaları bu kilitlerle ve batch metadata'sıyla
karşılaştırılır. Model hash'i Nisanur'un doğruladığı checkpoint kaydından alınır;
adaylar için ortak değer görev listesinin kökünde tanımlanabilir. Örnekte
`expected_model_sha256: null` bilinçli olarak değerlendirmeyi engeller; gerçek
hash gelmeden sahte bir değer girilmez.

Örnekteki manifest/GT hash'leri daha önce kabul edilen **800 train / 200 val**
teslimine aittir; `expected_images: 200` yalnız val kapsamıdır. Kendi tesliminiz
ana 1.500 örneklik manifest/GT ise her iki kilidi de o dosyaların gerçek hash'iyle
değiştirin; kaynak ve alt küme hash'leri birbirinin yerine kullanılamaz.

Ön kontrol gerçek YOLO11n yöntem ayarını, model kimliğini, NMS IoU/max_det,
aday confidence değerini, kutu sınıflarını/skorlarını ve tahminlerin kaydedilen
confidence altında olmadığını kontrol eder. Geçerli `boxes: []` başarıdır;
eksik kayıt, hata, uyuşmayan hash/scope/config ilgili görevi engeller.
Bir adayın engellenmesi diğer geçerli adayın değerlendirmesini engellemez.

```powershell
.\.venv\Scripts\python.exe -B -m src.evaluation.run_batch --tasks configs/yolo_validation_tasks.example.json --check-only --report artifacts/evaluation/yolo-val-check-v1.json
.\.venv\Scripts\python.exe -B -m src.evaluation.run_batch --tasks configs/yolo_validation_tasks.example.json --report artifacts/evaluation/yolo-val-run-v1.json
```

Ön kontrol `ready` olunca ikinci komut her aday için mevcut ortak evaluator ile
ayrı summary/per-image/per-class recall üretir. Otomatik kazanan seçilmez;
Nisanur aday sonuçlarına göre confidence ayarını kesinleştirir. Girdi dosyaları
değiştirilmez, eski sonuç ve raporların üzerine yazılmaz.

`expected_model_sha256` ile `reported_model_sha256` yalnız teslimin model
kimliği tutarlılığını denetler. `model_verification=batch_metadata_only`,
ağırlık baytlarının bu akışta bağımsız doğrulanmadığını açıkça belirtir;
evaluator'ın `model_sha256` alanı bu nedenle `null` kalır. Gerçek test için
mevcut evaluator'ın `--model` ve dondurulmuş config/model hash kontrolleri
aynen geçerlidir; validation akışı bu kapıyı açmaz. `detect only` zamanları
ortak CPU benchmark sonucu olarak gösterilmez.

## Dokuz gerçek K1 validation adayının doğrulanması

`src.evaluation.k1_validation`, Beyza'nın dokuz koşuluk ZIP teslimini mevcut
ortak evaluator ile değerlendirir. Kişisel PRD 01 §3.D ve
`docs/validation_decision.md` protokolünü uygular; klasik algoritma/config
dosyalarını, YOLO, arayüz veya dayanıklılık modüllerini değiştirmez.

Girdiler: özgün ZIP, onaylı manifest/GT ve bunların teslim SHA256 değerleri.
ZIP, `summary.csv`, `SHA256SUMS.txt` ve her deney için `predictions.jsonl`,
`errors.jsonl`, `run_meta.json`, `config.json` içerir. Bütün payload hash'leri,
dokuz kombinasyon ve diğer ayarların sabitliği kontrol edilir. Çözülmüş her
config, K1 referansıyla threshold/min_area dışında aynı olmalıdır. Varsa
`configs/classical/K1.json` tercih edilir; yoksa eski `configs/classic.json`
kullanılır. Böylece kök config K3'e döndüğünde K1 tekrar değerlendirmesi
etkilenmez. Başka özgün sürüm `--reference-config` ile verilebilir.

Örnek yolları kendi indirme/teslim konumlarınıza uyarlayın:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.k1_validation --archive artifacts/classic/incoming/beyza_K1_validation_9runs_v1.zip --manifest artifacts/data/yolo_train_val/manifest.csv --ground-truth artifacts/data/yolo_train_val/ground_truth.jsonl --manifest-sha256 0a8a79621c4dbf230ea5bde29a07348bc679bb3c9df5a014a7cf2de8137c8e80 --ground-truth-sha256 df7ba5e7cd8f44fcd19bbfe65733def061f5759ecdfe3680c20f9e21447129fe --output-root artifacts/evaluation/k1-validation-v1
```

Çıktı dizini yeni olmalıdır. `incoming/` arşivin baytları korunan dosyalarını,
`inputs/` kullanılan manifest/GT kopyalarını içerir; kaynak dosyalar korunur.
`archive_receipt.json` kaynak ve referans config hash'lerini,
`preflight.json` ID/metadata kontrolünü, `evaluation_run.json` koşu durumunu,
`evaluations/` aday başına iki IoU eşiğinin sonuçlarını kaydeder.
`candidate_metrics.csv` bütün adayları içerir. Per-image/per-class toplamları
summary ile; tahmin adetleri ve batch süreleri kaynak teknik CSV ile doğrulanır.

Dokuz adayın tamamı aynı 200 val görüntüsünde hatasız tamamlanmadan
`decision.json` üretilmez. Sıralama yalnız IoU ≥0.50 sonucuna göre:
kesin `Fraction` mikro F1, kesin recall, düşük FP, sabit aday sırası.
Yuvarlanmış CSV oranları sıralama girdisi değildir. Ek IoU >0.33 seçimi etkilemez.
Bu kayıt protokolün en iyi adayını Beyza'ya bildirir; onun config dosyasını
değiştirmez ve parametreleri onun adına dondurmaz. Sonraki K2,
K3-Opening/K3-Closing çıkarımları Beyza'nın kapsamındadır. Test değerlendirilmez;
batch süreleri ortak CPU benchmark olarak sunulmaz.

## Dayanıklılık girdilerinin bağımsız doğrulanması

`src.evaluation.robustness_inputs`, Elif'in paketini salt okunur olarak, tam
donmuş manifest/GT ve kaynak DeepPCB arşiviyle karşılaştırır. Tüm girişler
beklenen SHA256'larla kilitlenir. Resmî test üyeliği, 50 ortak ID, seed 42
seçimi, ROI uygunluğu, koşul metadata'sı, kaynak referans/anotasyon baytları,
150 dönüştürülmüş görüntünün pikselleri ve koşul GT'si doğrulanır. Hiçbir
adaptör, kaynak ZIP veya GT değiştirilmez; tahmin ve başarı metriği üretilmez.

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.robustness_inputs --archive artifacts/robustness/DefectVision_robustness_test_2c9c2feb.zip --archive-sha256 c3854d7f841bec7011f8bec5adc7eabb76df1b5f9650e345d1391594e7306cc1 --manifest artifacts/data/manifest.csv --manifest-sha256 594eacf92f2c60a4aedfbba9342122ee6dc0bf09b13870b94e7623cf46f6b0f0 --ground-truth artifacts/data/ground_truth.jsonl --ground-truth-sha256 79efe83a6259b7108a3830121f8ca2b5ad0b83ec4cbfd75a4cda4401577a65b9 --source-archive data/raw/DeepPCB.zip --source-archive-sha256 e2380725de34ad8e897a51d83a6ced863c95f1c0d2ed25ac9e810903840c9cd4 --report artifacts/evaluation/robustness-input-check-v1.json
```

Paket kökündeki manifest yolları göreli POSIX olmalıdır. ZIP üye adlarında
Windows ters eğik çizgileri bulunursa kontrol bunları yalnız okuma sırasında
bellekte eşler ve `passed_with_warning` kaydeder. Bu durum arşivi düzeltmez:
Python/Linux doğrudan çıkarımında dizinler beklenen biçimde oluşmayabilir.
Elif ZIP üye adlarını `/` ile yeniden paketlemelidir; içerik baytları korunur.
Kaynak anotasyonlar özgündür; puanlama her koşulun `ground_truth.jsonl`
dosyasını kullanmalıdır. ROI tahmin kırpması Elif'in koşucusunda kalır.
