# Güncel bağımlılık ve dayanıklılık girdi kontrolü — 18 Aralık 2026

Işıl kişisel PRD §3.D / §5.1 kapsamındaki salt okuma doğrulamasıdır.
Elif'in kaynak paketi ve hiçbir adaptör değiştirilmedi; çıkarım/puanlama yapılmadı.

## Dayanıklılık paketi

Kaynak: `DefectVision_robustness_test_2c9c2feb.zip`, Drive dosya ID
`1PwVvry0AtRuNkCp4_Ll0L7e1XfoUV3WF`. SHA256:
`c3854d7f841bec7011f8bec5adc7eabb76df1b5f9650e345d1391594e7306cc1`.

Tam donmuş manifest/GT SHA256'ları önceki veri teslimiyle aynı:
`594eacf92f2c60a4aedfbba9342122ee6dc0bf09b13870b94e7623cf46f6b0f0` /
`79efe83a6259b7108a3830121f8ca2b5ad0b83ec4cbfd75a4cda4401577a65b9`.
Kaynak arşiv `e2380725de34ad8e897a51d83a6ced863c95f1c0d2ed25ac9e810903840c9cd4`
ile sabitlendi. Resmî 500 test ID'sinden 462'si özgün ve +3 kaymış GT'nin
[8,8,632,632] ROI'sine tamamen sığması koşuluyla uygun; 38'i dışarıda.
Seed 42 ile 50 seçim ve sonrasında sample_id sıralaması yeniden üretildi.

- Üç koşulda aynı 50 resmî test ID'si var; train/val sızıntısı yok.
- clean_subset / shift3 / brightness80 başına 50 görüntü ve 300 GT kutusu.
- 150 dönüştürülmüş görüntü, bağımsız piksel hesabıyla birebir eşleşti.
- shift3 GT'si x/y için +3; diğer koşullarda GT ve sınıflar aynı.
- Referans ve kaynak anotasyon baytları sabit arşivle eşleşti.
- Manifest yolları ortak paket köküne göre göreli POSIX; dosyalar pakette var.
- Kaynak anotasyonlar özgün kalır; değerlendirme koşulun ground_truth.jsonl
  dosyasını kullanmalı. ROI kırpmasını Elif'in koşucusu uygulayacak.

Veri kontrolü geçti. **Paketleme uyarısı:** 271 ZIP üye adı `\` içeriyor.
Python/Linux `ZipFile.extract` ile denendiğinde `clean_subset/manifest.csv`
dizini oluşmuyor; ters eğik çizgili tek dosya adı oluşuyor. Okuma kontrolünde
üye adları yalnız bellekte eşlendi; kaynak ZIP yeniden paketlenmedi ve SHA'sı
korundu. Elif, taşınabilir ZIP için üye adlarını `/` ile üretmeli. İç manifest,
GT ve görüntü baytlarının değiştirilmesi gerekmiyor. Windows kullanımıyla
POSIX arşiv taşınabilirliği ayrı durumlardır; veri sonucu bu uyarıyla kaydedildi.

Bu 150 görüntü, aynı 50 örneğin eşleştirilmiş üç koşuludur; bağımsız 150
orijinal test örneği olarak sayılmaz. Geometrik seçimin sınır kusurlarına
sonuçları genellemeyi sınırladığı raporda korunmalıdır. Benchmark 30-ID listesi
bu dayanıklılık 50-ID listesiyle karıştırılmamalıdır.

## Beyza'nın config dondurması

`feature/classical-final-config`, commit
`8c0f54dfdadeac08cc746fc5d715343b17f7a4b7` üzerinde `frozen_before_test` kaydı
var. Üç config'in SHA256'sı önceki validation dosyalarıyla ve TP/FP/FN
sayaçlarıyla eşleşti. Seçilen K3-Closing/default config SHA256:
`c3fa24473d4664172a20239ec8f624e14c08df92af718f98c20898aee1003e8e`.
Detector blob kaydı da kaynak dalıyla eşleşti. Dondurma kaydı kontrol anında
henüz develop'a birleşmemişti. Ayrıntı classical_freeze_check JSON'undadır.

Bizim değerlendirme okuyucusu, varsa configs/classical/K1.json dosyasını
K1 referansı olarak tercih eder; yoksa eski configs/classic.json yolunu kullanır.
Böylece kök config K3 olduğunda K1 tekrar değerlendirmesi etkilenmez.
Beyza'nın config dosyalarına müdahale edilmedi.

## Şu an beklenenler

Kontrol anında PR #20 açık. Full YOLO paketi, tam metadata ve 30 benchmark ID
Drive'a teslim edilmiş durumda. İncelenen klasik/YOLO/dayanıklılık tahmin
klasörlerinde yeni gerçek test veya dayanıklılık tahmin paketleri bulunmadı.
Beyza/Nisanur'un resmî test ve üç koşulluk tahmin JSONL'leri ile ortak CPU
ölçüm kayıtları bekleniyor. Onların adaptörleri/deneyleri Işıl adına çalıştırılmadı.
