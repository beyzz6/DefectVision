# Donmuş test verisi ve ortak CPU ID teslimi

18 Aralık 2026. Işıl'ın kişisel PRD §3.B–D teslimidir. Veri/etiket dönüşümü,
hash/ID doğrulaması ve ortak evaluator bu kapsamdadır. Algoritma, eğitim,
adaptör, arayüz ve dayanıklılık koşucuları sahiplerinde kalır.

## Tam veri sürümü korunuyor

Sabit DeepPCB commit'i `08e98c4db5922613fb97176eb3d6497d48260cb1` arşivi
yeniden edinildi; SHA256 eski kaynak kaydıyla birebir eşleşti:
`e2380725de34ad8e897a51d83a6ced863c95f1c0d2ed25ac9e810903840c9cd4`.
1.500 kaynak çift ve etiketler arşivle karşılaştırıldı; makine denetimi hatasız.

Daha önce onaylanan 800 train/200 val atamaları ve GT kayıtları aynen korundu;
resmî 500 test kaydı özgün sırayla eklendi. Oluşan tam manifest ve GT, önceki
donmuş sürümün kayıtlı hash'lerini birebir verdi. Yeni split veya etiket yok.

| Kayıt | SHA256 |
| --- | --- |
| Tam manifest, 1.500 ID | `594eacf92f2c60a4aedfbba9342122ee6dc0bf09b13870b94e7623cf46f6b0f0` |
| Tam ground truth | `79efe83a6259b7108a3830121f8ca2b5ad0b83ec4cbfd75a4cda4401577a65b9` |
| Önceki 1.000-ID manifest | `0a8a79621c4dbf230ea5bde29a07348bc679bb3c9df5a014a7cf2de8137c8e80` |
| Önceki train/val GT | `df7ba5e7cd8f44fcd19bbfe65733def061f5759ecdfe3680c20f9e21447129fe` |

Önceki ortak pilot görsel denetiminin kabulü ve üç kenar-farkı bulgusunun
kapanış kararı korundu (`docs/integration_handoff.md` ve kabul edilmiş export
kaydı). Yeni insan görsel onayı uydurulmadı; metadata bunun önceki kabulün
korunması olduğunu açıkça belirtir. Tam sürüm hash'leri değişmeden
`dataset=full`, `status=frozen` export mevcut Işıl dönüştürücüsüyle üretildi.

## Paketler

- `DefectVision_YOLO_full_frozen.zip`: data.yaml, 800/200/500 image-label,
  id_map, export_audit, tam manifest/GT, classes, dataset_meta, kaynak/audit
  kayıtları ve 30 ID. Nisanur'un mevcut dataset doğrulayıcısı `full` paketi,
  tam split sayılarını ve sıfır hatayı kabul etti. Testte 3.140 GT kutusu var.
- `DefectVision_frozen_metadata.zip`: aynı tam manifest/GT, classes,
  dataset_meta, kaynak/audit/kapanış kayıtları ve benchmark ID'leri; görüntü yok.
  Beyza ham PCBData kökünü kullanabilir; Elif/Nisanur test ID üyeliğini bu
  ana manifest ve hash üzerinden denetleyebilir.
- `DefectVision_Classical_validation_check.zip`: K2/K3 özetleri, per-image,
  GT sınıfına göre recall ve devir raporu. Kaynak tahminler yeniden yazılmadı.

Paket byte sayıları/hash'leri `reports/results/data_evaluation/test_delivery_2026-12-18.json`
dosyasındadır. ZIP'i çıkarıp içindeki `data.yaml` dosyasının bulunduğu dizini
YOLO data-root olarak kullanın. Önceki train/val dosyalarıyla tam sürüm
metadata hash'lerini karıştırmayın.

## 30 ortak benchmark ID'si

Dosya `reports/results/data_evaluation/benchmark_test_ids.txt`:
UTF-8, BOM yok, başlık yok, LF ile her satırda bir sample_id. Yalnız resmî
500 test ID'si sıralandı; `random.Random(42).sample(pool, 30)` çağrısının
sırası donduruldu. Seçimde GT, görüntü, tahmin veya başarı sonucu kullanılmadı.
İki adaptör aynı dosyayı aynı sırayla kullanmalıdır. Liste SHA256:

`14c11e2888e5b8c434c0b715c2dee3bb08ed73f5026a405d6a6d31341b356ef1`

```powershell
.\.venv\Scripts\python.exe -m src.data.benchmark_ids --manifest artifacts/data/manifest.csv --manifest-sha256 594eacf92f2c60a4aedfbba9342122ee6dc0bf09b13870b94e7623cf46f6b0f0 --output artifacts/data/benchmark_test_ids.txt
```

Araç 500 test ID'sini, kaynak hash'ini ve yeni çıktı dosyalarını zorunlu kılar;
GT/görüntü okumaz. `.sha256` ve `.json` yan dosyaları seçim kaydını içerir.
Test hazırlığı, test üzerinden parametre seçmek değildir. Beyza son klasik
yöntem/config kaydını onaylayıp dondurur; Nisanur model/confidence kilidini
korur. Bu teslim test çıkarımı veya test başarısı ölçümü yapmadı.

Ortak CPU: Beyza'nın i5-12500H / 16 GB cihazı; CPU, 1 thread, batch=1,
5 warm-up ve 3 tekrar. Okuma/model yükleme hariç, ön işleme/çıkarım/son işleme
dahil. Benchmark ve test koşularını Beyza/Nisanur kendi adaptörleriyle çalıştırır.

## Klasik üç takip adayını tekrar değerlendirme

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.classical_followup --archive artifacts/classic/incoming/beyza_K2_K3_validation_3runs_v1.zip --manifest artifacts/data/yolo_train_val/manifest.csv --ground-truth artifacts/data/yolo_train_val/ground_truth.jsonl --k1-decision reports/results/data_evaluation/k1_validation_2026-12-17.json --output-root artifacts/evaluation/classical-followup-v1
```

Bu komutta eski 1.000-ID validation teslimi kullanılır; üç kaynak koşunun
manifest hash'i o sürüme aittir. Araç K1 parametre kilidini, üç varyantın
yalnız izin verilen Gauss/morfoloji farklarını ve ortak val kapsamını doğrular.
K3'te kesin F1/recall/FP ve tam eşitlikte Opening kuralını uygular. Son yöntem
dondurmasını Beyza'ya bırakır; hiçbir `configs/classic*` dosyasını değiştirmez.

## Doğrulanmış Drive teslim bağlantıları

- [DefectVision_YOLO_full_frozen.zip](https://drive.google.com/file/d/1b-VjXmWkDSt7CwXz2KX-rJTx_MT610F5/view?usp=drivesdk)
- [DefectVision_frozen_metadata.zip](https://drive.google.com/file/d/1Wp_aKCCYSpg9QRub4lqiFCEcmE26-s0F/view?usp=drivesdk)
- [DefectVision_Classical_validation_check.zip](https://drive.google.com/file/d/1PD5PJeHzyoZRzdA8D7Vv3AMB9-CiAnMM/view?usp=drivesdk)
- [benchmark_test_ids.txt](https://drive.google.com/file/d/1jF5qAEyZ7yQ494pb5KeniF4mqZDCJAFP/view?usp=drivesdk)

Drive dosya boyutları ve MD5 değerleri yükleme sonrası kaynak dosyalarla eşleştirildi.
