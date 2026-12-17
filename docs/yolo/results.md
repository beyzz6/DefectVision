# YOLO11n kayıtlı sonuçları

Bu araç tamamlanmış gerçek deneylerin grafiklerini, sayısal tablolarını ve
hata örneklerini üretir. Ağırlığı SHA256 için bayt olarak okur. Model yüklemez,
tahmin üretmez, eşik seçmez. Mock ve eksik deneyleri reddeder.

## Çalıştırma

Depo kökünde proje ortamını kullanın. Grafikler Matplotlib Agg ile üretilir.
Yeni çalışma için kullanılmamış bir deney kimliği verin.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src.yolo.results --help
& $py -m src.yolo.results --experiment-id yolo11n_val_results_001
```

Python giriş noktası `src.yolo.results.generate(experiment_id="yolo11n_val_results_001")`
çıktı dizinini döndürür. CLI seçeneklerinin Python karşılıklarında tire yerine
alt çizgi kullanılır.

| Seçenek | Varsayılan girdi |
| --- | --- |
| `--training` | `artifacts/yolo/training/yolo11n_full_001` |
| `--imported` | `artifacts/yolo/imported/yolo11n_full_001` |
| `--sweep` | `artifacts/yolo/real/thresholds/yolo11n_val_sweep_001` |
| `--evaluation` | `artifacts/yolo/real/evaluation/yolo11n_val_eval_001` |
| `--data` | `artifacts/data` içindeki manifest.csv ve ground_truth.jsonl |
| `--export` | `data/processed/yolo` içindeki dondurulmuş görüntü ve kimlik paketi |
| `--output` | `artifacts/yolo/results` |

Eğitim klasöründe özgün `source/configs/yolo.json`, `weights/best.pt`,
`results.csv`, `args.yaml` ve `colab_run_info.json` gereklidir. İçe aktarma
klasöründe `model_meta.json` bulunmalıdır. Karar dizinini dört adayın kayıtları
ve seçim dosyalarıyla koruyun. Değerlendirme kökünün adı deney kimliğidir.
Kök metadata sınıflı ölçümleri, `real/<kimlik>/` kayıtlı tahminleri,
`common/<kimlik>/` ortak değerlendirmeyi içerir.

Varsayılan bölüm `val` olur. İleride yalnız tamamlanmış resmi test değerlendirmesi
için aşağıdaki seçenekleri birlikte kullanın. SHA256 değerini bağımsız teslim
kaydından alın. Validation karar arşivini ve eğitim girdilerini değiştirmeyin.

```powershell
& $py -m src.yolo.results --split test --experiment-id "<yeni-kimlik>" `
  --evaluation "<tamamlanmis-test-degerlendirme-dizini>" `
  --data "<resmi-manifest-ve-gt-dizini>" --export "<dondurulmus-full-export>" `
  --official-hash "<resmi-manifest-sha256>"
```

## Ölçüm ve yorumlama

- Eğitim grafikleri Colab CSV değerlerini yumuşatmadan gösterir. CSV'deki en
  yüksek validation mAP50-95 epoch'u ve checkpoint metadata'sındaki
  `best_validation_epoch` ayrı tutulur. İkinci değer bilinmiyorsa `null` kalır.
- Confidence grafikleri yalnız validation adaylarını karşılaştırır. İşaretli
  aday kayıtlı karardır. Özgün eğitim PR eğrisi eğitim klasöründeki
  `BoxPR_curve.png` dosyasıdır. Test klasöründe eğitim ve aday grafikleri üretilmez.
- Ortak sınıftan bağımsız sonuçlar kayıtlı çalışma eşiğini kullanır.
  Her iki IoU kuralında da özet, görüntü ve gerçek sınıfa göre recall satırları
  ortak evaluator ile tekrar hesaplanıp arşivle karşılaştırılır.
  Hata analizi yalnız IoU ≥ 0,50 kullanır. IoU > 0,33 ek değerlendirmedir.
- `class_errors.csv` satırları gerçek sınıfa göre gruplanır. `class_mismatch`
  konumu eşleşen TP'lerin alt kümesidir. `fp_by_predicted_class` eşleşmemiş
  tahminleri tahmin edilen sınıfa göre sayar. `recall` sınıf etiketini dikkate
  almayan tespit recall değeridir.
- Yerel sınıflı AP ve P/R ölçümleri ayrı tablolardadır. P/R çalışma noktası
  `pr_confidence` alanından gelir. Karışıklık matrisinin kendi confidence ve
  IoU ayarları grafikte gösterilir. Satırlar tahmin, sütunlar gerçek sınıftır.
  Sütun toplamı sıfırsa yüzdeler sıfır gösterilir.
- Alan piksel kare olarak `(x2-x1)*(y2-y1)` ile bulunur. Validation GT alanlarının
  doğrusal enterpolasyonla hesaplanan 33. ve 67. yüzdelikleri üst sınırları
  dahil küçük ve orta grupları belirler. Kalan kutular büyük gruptadır.
  Eşit alanlar ayrılmaz. Boş grupta recall tanımsızdır. Test için aynı arşivdeki
  validation GT sınırları kullanılır. Gruplar betimseldir.

## Çıktılar

`<output>/<split>/<experiment_id>/` doğrulama ve üretim tamamlanınca yayımlanır.
Var olan dizinin üzerine yazılmaz.

- `figures/` bağımsız 300 DPI PNG ve SVG grafiklerini içerir.
- `examples/` üç panelli karşılaştırmaları ve odak kutularının yakın planlarını içerir.
  Numaralar aynı eşleşmeyi izler. Kesik çizgi ana görünümde eşleşmeyen kutuyu gösterir.
- `tables/` eğitim, epoch, aday, ortak ve sınıflı sonuçlar ile matris, sınıf,
  boyut, kutu olayları ve örnek indeksini içerir. `events.csv` kutu indeksleri
  sıfırdan başlar. Görsel numaralar birden başlayan eşleşme sırasıdır.
- `run_meta.json` kaynak kimliklerini, SHA256 değerlerini, alan sınırlarını ve
  grafik kaynaklarını saklar. `output_manifest.json` üretilen diğer dosyaların
  SHA256 değerlerini listeler.

Örnek seçiminde önce kullanılmamış görüntüler, sonra az kutulu görüntüler ve
kimliğin alfabetik sırası tercih edilir. Küçük kusurlarda mümkünse kaçırma,
sınıf karışıklığı ve doğru eşleşme birlikte örneklenir. Başarılı örneklerde
bütün kutular doğru eşleşir. Örnekler hata sıklığı tahmini için kullanılmaz.
Görseller ve tekil kayıtlar yerelde tutulur. Yalnız küçük toplu sayısal
özetler paylaşım için ayrılır.
