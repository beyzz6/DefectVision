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

Gerçek başarılı tahminlerde `status` alanı `ok`, `elapsed_ms` sıfır veya pozitif
olur. Başarısız örnek `status=error` ile işaretlenebilir. Adaptörün hata dosyası
`--prediction-errors` ile verilir ve satırlar `sample_id` ve `reason` alanlarını
içerir. Geçerli `boxes: []` boş tahmindir. Eksik veya başarısız örnekler
`errors.jsonl` dosyasına kaydedilir ve koşu `incomplete` durumuyla çıkar.
Farklı yöntemler aynı doğrulanmış kapsamda ölçülecekse her koşuya aynı
`--eligible-ids` JSON listesi verilir.

Gerçek testten önce deney yapılandırmasına `manifest_sha256` ve
`method_config_sha256` yazılır. Son dondurulmuş yöntem yapılandırması
`--method-config` ile verilir. YOLO testinde `model_sha256` ve `--model` de
gerekir. `prediction_kind` değeri `classical` veya `yolo` olur. Adaptörün
kod SHA’sı ve ölçüm koşulları deney ayarında `prediction_code_sha` ve
`timing_scope` alanlarıyla kaydedilebilir.
