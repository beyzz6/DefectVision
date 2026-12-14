# Ortak kutu değerlendirmesi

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
