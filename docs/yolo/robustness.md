# YOLO11n dayanıklılık tahminleri

`src.yolo.robustness` hazırlanmış tam görüntüleri okur. Örnek seçmez, dönüşüm
uygulamaz ve GT kutularını değiştirmez. Normal YOLO koşucusu yalnız `clean`
için kullanılmaya devam eder.

## Girdi

`--input-root` üç koşul dizininin üst dizinidir. `prepare_robustness_run()`
bu dizine `robustness_<uuid>` adını verir. `prepare_condition()` çağrısında
ise doğrudan `output_root` kullanılır. Aşağıdaki şema hazırlayıcının düzenidir.

```text
<input-root>/
  clean_subset/
    manifest.csv
    ground_truth.jsonl
    condition.json
    images/<sample_id>.png
  shift3/          (aynı düzen)
  brightness80/    (aynı düzen)
```

`--data-root` hem girdileri hem de manifest yollarını kapsayan ortak köktür.
Üç yol alanı için bu köke göre göreli POSIX yolları kullanın. Mevcut
hazırlayıcı mutlak yollar yazar. Bunlar yalnız aynı makinede, verilen kökün
altında geçerlidir. Taşınmış pakette hazırlayıcıdan göreli yollar içeren
manifest isteyin. Tahmin ve değerlendirme aynı manifest baytlarını kullanır.
Yalnız `test_path` görüntüsü açılır. `reference_path` ve `annotation_path`
için yol denetlenir, içerik okunmaz. Örnek kimliğindeki alt dizinler korunur.

Her koşulda aynı 1–50 test kimliği ve uyumlu GT gerekir. Tek koşu da mevcut
kardeş dizinlerin kimliklerini denetler. Ayrı teslimlerde üçlü eşleştirme
ortak değerlendirmede yapılır. Ayarlar `configs/robustness.json` içindedir.
Seed 42, ROI `[8, 8, 632, 632]` olarak kullanılır.

| Koşul | dx | dy | Parlaklık |
| --- | ---: | ---: | ---: |
| clean_subset | 0 | 0 | 1,0 |
| shift3 | 3 | 3 | 1,0 |
| brightness80 | 0 | 0 | 0,8 |

## Resmi manifest teslimi

Gerçek koşuda veri sorumlusundan iki girdi alın.

- `--official-manifest` için tam veri kümesinin veya yalnız resmi test
  kayıtlarının bulunduğu özgün CSV dosyasını kullanın.
- `--expected-official-manifest-sha256` için bağımsız teslim kaydındaki
  64 haneli onaltılık SHA256 değerini kullanın. Beklenen değeri teslim
  aldığınız CSV üzerinden kendiniz üretmeyin.

Adaptör dosyanın özgün baytlarını doğrular. CSV'yi yeniden kaydetmek,
satır sonlarını veya kodlamayı değiştirmek doğrulamayı bozabilir.
Resmi manifest, validation karar arşivindeki manifest ve dönüştürülmüş
koşul manifesti ayrı ayrı doğrulanır. Hash değerleri farklı olabilir.

Her seçilen kimlik resmi `test` kümesinde bulunmalıdır. Arşivle çelişen
split, yinelenen kimlik, boş test kümesi, farklı boyut veya iki kayıtta da
bulunan `group_id` uyuşmazlığı model yüklenmeden ve çıktı oluşturulmadan
çalışmayı durdurur. Dönüştürülmüş görüntü yolları ve GT kutuları değişebilir.
Mock modunda iki resmi manifest parametresi de yasaktır.

## PowerShell

Depo kökünde çalışın. Yol değişkenlerini teslim edilen pakete göre ayarlayın.
Aşağıdaki gerçek komutları yalnız resmi paket hazır olduğunda kullanın.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src.yolo.robustness --help
$root = "<ortak-veri-koku>"
$inputRoot = "<kosul-dizinlerinin-ust-dizini>"
$officialManifest = "<teslim-edilen-resmi-manifest-csv-yolu>"
$officialManifestSha256 = "<bagimsiz-teslim-kaydindaki-manifest-sha256>"
$realArgs = @(
    "--real", "--data-root", $root, "--input-root", $inputRoot,
    "--official-manifest", $officialManifest,
    "--expected-official-manifest-sha256", $officialManifestSha256,
    "--model-path", "artifacts/yolo/training/yolo11n_full_001/weights/best.pt",
    "--training-meta", "artifacts/yolo/imported/yolo11n_full_001/model_meta.json",
    "--decision", "artifacts/yolo/real/thresholds/yolo11n_val_sweep_001/threshold_decision.json",
    "--expected-sha256", "7ebc5ac651821f48301a53a67fee6da1a65c49f11738dd593dd43fef8955242a",
    "--expected-method-sha256", "28750d49eb94d2ebe7be7ce8b27b884f00548b1a80ebf543533f1c668d3d9180"
)
& $py -m src.yolo.robustness @realArgs --experiment-id yolo_shift_001 --condition shift3
& $py -m src.yolo.robustness @realArgs --experiment-id yolo_all_001 --condition all
```

Karar arşivini tüm aday dizinleri ve seçim dosyalarıyla birlikte koruyun.
Arşivdeki validation dosyaları doğrulama içindir. Dönüştürülmüş pakette YOLO
export dosyaları aranmaz. Model bir kez yüklenir. Confidence doğrulanmış
karardan alınır. Test sonuçlarına göre eşik seçilmez.

Sentetik pakette GT kayıtları `is_mock=true` olmalıdır. Mock modunda model
ve karar verilmez. İlk config adayı yalnız sentetik tahminleri süzer.

```powershell
& $py -m src.yolo.robustness --mock --data-root "<sentetik-kok>" --input-root "<sentetik-kosullar>" --experiment-id demo_001 --condition all
```

Python API'si `src.yolo.robustness.run_robustness` aynı seçenekleri alt çizgili
anahtarlarla alır. Gerçek modda `official_manifest` ve
`expected_official_manifest_sha256` zorunludur. Örneğin mock çağrısı
`run_robustness(input_root=folder, data_root=root,
experiment_id="demo_001", condition="all", real=False)` deney dizinini döndürür.

## Teslim ve değerlendirme

Her koşul için `artifacts/yolo/<real|mock>/robustness/<experiment_id>/<condition>/`
altındaki beş dosyayı birlikte teslim edin. Mevcut deney dizini üzerine yazılmaz.

| Dosya | Kullanım |
| --- | --- |
| `predictions.jsonl` | Tam görüntü koordinatları, `predictions_path` |
| `errors.jsonl` | Boş olsa da teslim edilir, `prediction_errors` |
| `method_config.json` | Gerçek koşuda seçilen adayın özgün baytları, `method_config` |
| `experiment.json` | Koşula özgü deney kimliği ve kilitler, `config_path` |
| `run_meta.json` | Girdi hash değerleri, ayarlar, sayaçlar ve tamamlanma durumu |

Gerçek koşunun `run_meta.json` dosyasında `official_manifest_sha256` teslim
edilen CSV'nin tamamını, `official_test_count` ise yalnız `test` satırlarının
sayısını gösterir. `n_expected` seçilen alt kümenin büyüklüğüdür.
`manifest_sha256` koşul manifestine, `decision_sha256` validation kararına aittir.

`evaluate_robustness_condition()` için `condition_dir` özgün koşul dizinidir.
Gerçek koşuda `model` aynı yerel `best.pt` yoludur. Ortak işlev ROI kırpmasını,
sıfır alanlı kutuların çıkarılmasını ve istatistikleri tek seferde yapar.
Birleştirme üç YOLO ve üç klasik değerlendirme dizini gerektirir.

`boxes=[]` başarılı boş tahmin olabilir. Görüntü veya tahmin hatası ayrı
kaydedilir ve `complete=false` olur. CLI eksik koşuda 1, geçersiz girdide 2
döndürür. Yalnız eksiksiz gerçek koşuları resmi değerlendirmeye iletin.
`elapsed_ms` yalnız `detect()` süresidir, benchmark sonucu değildir.
Mock süreleri `null` kalır.
