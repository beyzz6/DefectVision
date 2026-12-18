# DefectVision — taşınabilir sunum paneli kurulumu

PR #33'ten önceki `configure_ui.py` / eski arayüz ZIP'i yalnız `real`
profilini yazmış olabilir. Yeni panel altı ayrı gerçek profil kullanır.
Eski panel kaynaklarını yeniden kurmayın; güncel Git kodunu kullanın.

## Girdiler

Daha önce çıkardığınız teslimleri silmeyin. Kurucu `data/` ve
`artifacts/` içindeki dosyaları ve eski profil yollarını önce denetler.
Gerekirse daha önce indirdiğiniz özgün ZIP'leri tek klasörde toplayın.
Aşağıdaki arşivler yeni deney gerektirmez:

| Girdi | Kaynak |
|---|---|
| Sabit DeepPCB ham görüntüler (PCBData) | [Sabit kaynak commit arşivi](https://github.com/tangsanli5201/DeepPCB/archive/08e98c4db5922613fb97176eb3d6497d48260cb1.zip) veya mevcut doğrulanmış yerel kaynak |
| Tam manifest + GT | [DefectVision_frozen_metadata.zip](https://drive.google.com/file/d/1Wp_aKCCYSpg9QRub4lqiFCEcmE26-s0F/view) |
| Temiz K1/K2/K3 | Beyza'nın `beyza_classical_clean_test_3runs_v1.zip` teslimi |
| Temiz YOLO | Nisanur'un `yolo11n_test_001.zip` teslimi |
| Temiz K3 ara aşamaları ve SVG hata kanıtları | [beyza_classical_final_stages_v2.zip](https://drive.google.com/file/d/1-1dp8qPIl6p78LyUoJjTo4KnO--SH0h4/view) |
| Üç dayanıklılık koşulunun görüntü/manifest/GT paketi | [DefectVision_robustness_test_2c9c2feb_posix.zip](https://drive.google.com/file/d/1TQAx2i1GIrSqxNKDDXyAH-mLBDLfVnH2/view) |
| ROI sonrası altı tahmin, özgün birleşik metadata | [DefectVision_robustness_results_v1.zip](https://drive.google.com/file/d/1IGqmIOWX8D_UE_g9ummiOp8c_UdaksiU/view) |
| Dayanıklılık K3 ara aşamaları | [beyza_classical_robustness_3runs_v1.zip](https://drive.google.com/file/d/1sm6IEnWetgXznL-N7xJS46n7j-bSbtpP/view) |

GitHub'a büyük dosyaları veya kişisel ayar dosyasını eklemeyin. Model ağırlığı,
ham YOLO dayanıklılık tahminleri veya yeni CPU ölçümü bu salt okunur paneli
açmak için gerekli değildir. Donmuş metadata arşivinin yerine doğrulanmış
tam YOLO veri paketinden gelen aynı manifest ve GT de kullanılabilir.

## Windows (PowerShell)

Proje kökünde, Streamlit'i durdurduktan sonra:

```powershell
python -m pip install -r requirements/ui.txt
python -m app.configure_ui --archives "$env:USERPROFILE\Downloads" --verify-images
python -m unittest discover -s tests/app -q
python -m streamlit run app/main.py
```

ZIP'ler Downloads içinde değilse `--archives "D:\Teslimler"` gibi gerçek
klasörü verin. Birden fazla arşiv klasörü için seçeneği tekrarlayabilirsiniz.
Daha önce farklı bir dizine çıkardıysanız
`--search-root "D:\CikarilmisTeslimler"` ekleyin. Önce yalnız kontrol yapmak
için `--check-only` ekleyebilirsiniz. ZIP dizini verilmezse sadece çıkarılmış
dosyaları kontrol eder.

Kurucu, eksik olduğunda yalnız kabul edilmiş SHA256 değerleriyle eşleşen
ZIP'leri `artifacts/ui_delivery/` içinde yeni alt dizinlere açar. Var olan
dosyaları üzerine yazmaz; tekrarlanan kurulumda mevcut dizinleri kullanır.
Bozuk veya yarım açılmış bir dizin varsa kurucu onu onarmaz: o dizini elle
başka konuma taşıyın ve özgün ZIP ile tekrar deneyin.

Dosya bulmak için tahminlerin yöntem adlarını ve kesin SHA256 değerlerini
kullanır. Tam manifest/GT, üç klasik temiz tahmin, temiz YOLO, üç koşulun
manifestleri/GT'leri, altı ROI tahmini, birleşik metadata/summary ve dayanıklılık
stage PNG hash'leri bağımsız kayıtlarla kontrol edilir. Aynı 50 resmî ID,
500 temiz test ID'si ve GT toplamları denetlenir. Görüntü ve stage dosya
yollarının varlığı kontrol edilir. `--verify-images` ile tüm benzersiz test,
referans ve stage rasterları gerçek UI okuyucusuyla açılıp boyut/kanal/tip
kontrol edilir; dört SVG ayrıştırılır ve her profil için örnek GT/tahmin
kutu çizimleri denenir. Önceden çıkarılmış ham görüntüler için piksel
düzeyinde yeniden denetim yapılmaz. Temiz stage arşivi için Elif'in
teslim sırasında kaydettiği ZIP SHA256 kullanılır; önceden çıkarılmış temiz
stage dosyalarında kapsam ve dört SVG'nin varlığı kontrol edilir.

Bütün profiller doğrulanmadan ayarlar yazılmaz. Başarılı olduğunda
`LOCALAPPDATA/DefectVision/ui_settings.json` yedeklenir; eski `real` ve
`mock` değerleri korunur, altı yeni gerçek profil güncellenir.
Proje içindeki yollar göreli kaydedilir. Dışarıdaki açıkça verilen dosya
yolları o bilgisayara özgü kalır. Başka bilgisayarda kurucuyu tekrar çalıştırın.

Beklenen kontrol çıktısı:
- clean K1/K2/K3: her yöntem 500/500/500, GT 3140
- clean_subset/shift3/brightness80: her koşul 50/50/50, GT 300
- K3 için kayıtlı aşamalar: üç örnek ve 15 aşama; temiz testte dört SVG kanıtı
- `--verify-images`: GORSEL DOGRULAMA (benzersiz raster, dört SVG, örnek kutu çizimleri) OK
- 6 GERCEK UI PROFILI KURULDU
- TUM GERCEK UI GIRDILERI DOGRULANDI.

Eksik/dogrulanamayan bir dosya bildirilirse belirtilen özgün teslimi indirin.
Başka bir dosya adı vererek, MOCK kayıtla veya başka yöntem tahminiyle
eksikliği kapatmayın. Gerçek verileri, model ve metrikleri değiştirmeyin.

## Sentetik geliştirme modu

Her yeni arayüz oturumu gerçek sonuçlarla açılır. Eski MOCK seçimi
Geliştirici modu altında isteğe bağlıdır. Sentetik teslim yolları bağlı
değilse açıklama gösterilir; gerçek sonuçlar MOCK yerine kullanılmaz.
