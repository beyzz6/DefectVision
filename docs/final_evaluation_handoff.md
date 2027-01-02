# Nihai değerlendirme teslim ve kapanış listesi

18 Aralık 2026. Işıl kişisel PRD 01 §3.D / §5.1. Bu liste yeni bir protokol
oluşturmaz; mevcut evaluator ve ortak kararların teslim kapılarını toplar.

## Sabit girişler

Tam 1.500-ID manifest SHA256:
`594eacf92f2c60a4aedfbba9342122ee6dc0bf09b13870b94e7623cf46f6b0f0`.
Tam GT SHA256:
`79efe83a6259b7108a3830121f8ca2b5ad0b83ec4cbfd75a4cda4401577a65b9`.
Test kapsamı 500 ID / 3.140 GT kutusu. Eğitim/validation tesliminin 1.000-ID
hash'leri bunlarla aynı değildir; manifest yeniden kaydedilmez.

Klasik dosyalar Beyza tarafından PR #22 ile donduruldu:

| Config | SHA256 |
| --- | --- |
| K1 | `f2a4bbb5e393131004313a661532c678e442227d94e76dc86a854569d72b2617` |
| K2 | `92726206b5855b026153e872bbd055be5b8f95a90705d4ab53877fd6c479e1db` |
| K3-Closing | `c3fa24473d4664172a20239ec8f624e14c08df92af718f98c20898aee1003e8e` |

Ortak threshold=15, min_area=10; en iyi klasik aday K3-Closing. Nihai temiz
testte K1/K2/K3 sonuçları ve YOLO alınır. YOLO confidence=0,50; Nisanur'un
bildirdiği eğitilmiş model SHA256'sı
`7ebc5ac651821f48301a53a67fee6da1a65c49f11738dd593dd43fef8955242a`.
Bu model kimliği validation metadata'sından gelir; teslim edilen gerçek
ağırlık ayrıca hash'lenmelidir. Ön eğitim ağırlığı modelin yerine kullanılamaz.
YOLO'nun nihai yöntem config'i ve dondurma kaydı kendi sahibinden alınır.

## Beyza ve Nisanur'dan temiz test teslimi

Her koşu için özgün `predictions.jsonl`, `errors.jsonl`, `run_meta.json`,
kullanılmış yöntem config'i ve SHA256 kayıtları gerekir. YOLO için gerçek
model ağırlığına erişim ve hash/dondurma kaydı gerekir. Tahmin dosyaları
düzenlenmez; gelen arşivin SHA256'sı ve iç dosya hash'leri kaydedilir.

Kabul sırasında:

1. Resmî test manifestinden tam 500 ID türetilir; her ID tam bir kez bulunur.
   Eksik, fazla, yinelenen, mock veya farklı bölüm kaydı kabul edilmez.
2. Manifest/GT, batch metadata ve config/model kilitleri karşılaştırılır.
   `complete`, `n_errors`, yöntem, koşul, kod sürümü ve ölçüm kapsamı denetlenir.
3. Boyutlar, kutular, sınıflar ve süreler ortak sözleşmeye göre doğrulanır.
   Başarılı boş tahmin geçerlidir; hata başarılı boş tahmine çevrilmez.
4. Yeni ve benzersiz evaluator experiment ID'siyle mevcut evaluator çağrılır.
   Eski sonuçların üzerine yazılmaz. Başarısız örnek varsa koşu `incomplete`
   olarak kalır; 500 örneklik eksiksiz sonuç diye sunulmaz.
5. Her iki eşikte `TP+FP=n_pred`, `TP+FN=n_gt` ve per-image toplamları;
   GT sınıfı recall toplamları; kapsam/ID eşitliği kontrol edilir.
6. Beyza ile en fazla FP/FN üreten test örnekleri incelenir. Bulgu raporlanır;
   test sonucuyla yöntem/config/etiket değiştirip aynı testi seçime açma yoktur.

Evaluator deney config'i, adaptörün yöntem config'inden ayrıdır. Zorunlu
alanlar: `experiment_id`, `method`, `condition`, `split="test"`,
`prediction_kind`, `is_mock=false`, tamsayı `seed`;
gerçek testte `manifest_sha256`, `method_config_sha256`, YOLO için ayrıca
`model_sha256`. GT hash'i bağımsız teslim kontrolünde doğrulanır ve evaluator
`run_meta.json` çıktısına kaydedilir. `method` ve `condition` tahminlerdeki
değerlerle birebir eşleşir; K3-Closing açıklamasını tahmin yöntemi K3 yerine
yazmak gibi bir yeniden adlandırma yapılmaz.

Mevcut çağrı (yollar yerel özgün teslimlere uyarlanır):

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate --manifest artifacts/data/manifest.csv --ground-truth artifacts/data/ground_truth.jsonl --predictions artifacts/incoming/run/predictions.jsonl --prediction-errors artifacts/incoming/run/errors.jsonl --config artifacts/incoming/evaluation_config.json --method-config artifacts/incoming/run/config.json --output-root artifacts/evaluation/final-test-v1
```

YOLO çağrısına `--model models/best.pt` eklenir. Komut çıkarım yapmaz;
dosyalar gelmeden çalıştırılıp nihai sonuç üretilemez. Validation için yazılmış
`run_batch` teslim kapısı test akışı olarak kullanılmaz; yukarıdaki mevcut
test kilitleri korunur. Ayrıntılar `docs/evaluation_setup.md`.

## Dayanıklılık deviri — Elif ana sahip

Doğrulanan pakette aynı 50 resmî test ID'si; `clean_subset`, `shift3`,
`brightness80`; koşul başına 300 GT; ROI `[8,8,632,632]` vardır. Koşul
manifesti, GT ve `condition.json` hash'leri
`reports/results/data_evaluation/robustness_inputs_2026-12-18.json` içindedir.
Nihai test ana manifestiyle ID üyeliği ayrıca korunur.

Beyza seçilen K3-Closing ile, Nisanur seçilen YOLO ile tam görüntü tahminlerini
teslim eder. Elif kendi koşucusunda ROI kırpması ve ortak evaluator çağrısını
yapar. Işıl üç koşulda aynı 50-ID kapsamını, dönüştürülmüş GT'yi,
hash/config/model kilitlerini ve sayım tutarlılığını denetler. Kaynak annotation
dosyası yerine koşulun `ground_truth.jsonl` dosyası kullanılır. ROI işlemi
Işıl tarafından ikinci kez uygulanmaz.

Elif'in yeni POSIX arşivi doğrulandı; SHA256
`f069686c6fce3f2cd2c57dc43509cd635084d36b8b1598ece73ab4436881ba07`.
259 içerik dosyası öncekiyle aynıdır; tam kaynak/piksel/GT denetimi geçti,
paketleme uyarısı kapandı. Eski inceleme raporları tarihsel kayıt olarak
korunur. İki yöntemin üçer tahmin koşusu artık kabul edildi; ayrıntılar
`reports/results/data_evaluation/robustness_delivery_check_2026-12-18.json`.
Elif'in ROI sonrası evaluator sonuçları da alındı ve bağımsız doğrulandı.
Kaynak/kırpılmış tahmin ilişkisi ve altı koşunun summary/per-image/per-class
sonuçları eşleşti. Güncel kanıt:
`reports/results/data_evaluation/robustness_result_check_2026-12-18.json`.

## Ortak CPU ölçümleri

Beyza'nın i5-12500H / 16 GB cihazında CPU, 1 thread, batch=1, 5 warm-up,
3 tekrar. Okuma/model yükleme hariç; ön işleme, çıkarım, son işleme dahil.
30-ID dosyası ve sırası iki yöntemde aynı olmalı. SHA256:
`14c11e2888e5b8c434c0b715c2dee3bb08ed73f5026a405d6a6d31341b356ef1`.

İstenen kanıtlar: örnek/tekrar düzeyinde süre kayıtları, warm-up ayrımı,
CPU/RAM/OS/Python ve paket sürümleri, thread/batch ayarları, config/model/kod
hash'leri ve timing scope. 30 ID × 3 = 90 ölçüm/yöntem kapsamı ve sonlu,
negatif olmayan süreler doğrulanır; ortalama/medyan yeniden hesaplanır.
Ham kayıt olmadan yalnız toplam hız iddiası bağımsız doğrulanmış sayılmaz.
GPU eğitim süresi ve batch detect süreleri bu tabloya konmaz.

## Işıl'ın bağımsız kapanışı ve geriye kalanlar

Kaynak/veri/etiket denetimi, grup ayrımı, görsel karar kaydı, YOLO export,
ortak evaluator, sentetik sınır testleri, iki tarafın validation kontrolleri,
test verisi/hash/ID teslimi, dayanıklılık girdi kontrolü, raporun veri ve yöntem
bölümü ve tekrar çalıştırma açıklamaları hazırdır.

Klasik temiz testin üç koşusu ve klasik CPU'nun 270 ham kaydı artık doğrulandı;
sonuçlar `reports/results/data_evaluation/isil_report.md` içine işlendi.
Klasik hata inceleme ID'leri, seçili bağımsız inceleme ve Beyza'nın AI destekli
son iki TP/bir FP/bir FN yorumu kaydedildi. Ortak hata analizi kapandı.
Işıl'ın kişisel PRD'sinde ana veri/sonuç bağımlılığı kalmadı. YOLO test/model kontrolü,
dayanıklılık sonuç doğrulaması ve YOLO CPU ile ortak hız karşılaştırması
tamamlandı. Bu liste proje bitti anlamına
gelmez. Native Windows tam-suite cevabı ek takip olarak durur. CPU OS sürümü
YOLO metadata'sında geldi ve kaydedildi. Elif'in ZIP paketleme uyarısı yeni POSIX teslimiyle kapandı;
Nisanur'un gerçek model baytlarının SHA256'sı da doğrulandı.

Ortak CPU karşılaştırması `reports/results/data_evaluation/cpu_comparison_2026-12-18.*`
altındadır. YOLO'nun 90 ham çağrısı ve klasik yöntemlerin 270 çağrısı
aynı 30-ID sırası/protokol üzerinden doğrulandı. Son ortak yorumun kapanışı
`reports/results/data_evaluation/final_joint_error_analysis_2026-12-18.*`
altındadır. Kesin nedensellik veya yeni bağımsız uzman onayı iddiası yoktur;
config/GT/test sonuçları aynı kaldı.

## Gelen klasik temiz testi tekrar değerlendirme

`src.evaluation.classical_test_evaluation` yalnız bu üç koşuluk teslim biçimini kabul
eder. Bütün koşuların 500-ID ön kontrolü geçmeden hiçbirini skorlamaz;
kaynak dosyaları korur, yeni çıktı dizini ister. `--freeze-record` Beyza'nın
dondurma JSON'u, `--detector-file` batch commit'indeki detector dosyasının
salt okunur kopyasıdır. Detector kodu çalıştırılmaz; Git blob hash'i doğrulanır.
İlk kabulde `--prediction-code-sha` commit'inin Git ağacındaki detector blob'u
ayrıca dondurma kaydıyla eşleştirildi; metadata tek başına çalışma kanıtı sayılmaz.

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.classical_test_evaluation --archive artifacts/incoming/beyza_classical_clean_test_3runs_v1.zip --archive-sha256 fd76510de7c9d1b19f42f197ad05bf4b0b226a8b7820c2ce002d3b2a84213e0d --manifest artifacts/data/manifest.csv --manifest-sha256 594eacf92f2c60a4aedfbba9342122ee6dc0bf09b13870b94e7623cf46f6b0f0 --ground-truth artifacts/data/ground_truth.jsonl --ground-truth-sha256 79efe83a6259b7108a3830121f8ca2b5ad0b83ec4cbfd75a4cda4401577a65b9 --freeze-record reports/results/classic/config_freeze.json --detector-file src/classical/detector.py --prediction-code-sha a2bd96f56172e688a3b960b657224c5d6ef12cc9 --output-root artifacts/evaluation/classical-clean-test-replay-v1
```

Detector mevcut dalda farklıysa hash kontrolü reddeder; kayıtlı batch
commit'inin dosyası kullanılmalıdır. `report.json`, altı summary satırını,
payload hash'lerini ve ana eşikte yöntem başına en yüksek beş FP/FN ID'sini
içerir. Eşit sayımlarda sample_id sırası kullanılır. Bu ID listesi ortak
görsel yorumun tamamlandığı anlamına gelmez; testten yeni yöntem seçilmez.
