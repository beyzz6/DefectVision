# DefectVision — Kişisel PRD 02 | Beyza Ayan
**Rol:** Klasik görüntü işleme ve kontrollü bileşen deneyleri | **Dal:** `feature/02-classical-vision` | **Aktif efor:** 12–15 saat

`00_Ortak_PRD.md` v1.2 §3–7 tek sözleşmedir. Akademik rapor değil, ekip içi plan. Kod ve rapor ekip tarafından yazılır; öğretim üyesi kuralları önceliklidir.

## 1. Amaç ve sınır
Sağlam referans ve incelenen PCB görüntüsünden kusur bölgelerini, eğitim gerektirmeyen ve CPU'da çalışan bir yöntemle bulmak. Klasik algoritma, parametre seçimi, kutu çıkarımı, ara görüntü ve hata analizi Beyza'ya ait. Klasik yöntem altı türü tahmin etmek zorunda değildir. YOLO eğitimi, etiket export'u, ortak evaluator yeniden yazımı ve arayüz geliştirme kapsam dışı. Repo koordinasyonu teknik görevden ayrı, kısa bir sorumluluktur.

## 2. Dosya sahipliği ve çıktı
| Dosya | Girdi | Çıktı |
|---|---|---|
| `src/classical/detector.py` | uint8 referans ve incelenen görüntü, config | boxes, stages (ortak §5) |
| `src/classical/run.py` | manifest, config, data root | K1/K2/K3 JSONL, errors.jsonl |
| `configs/classic.json` | val deneyleri | sabit parametreler + hash |
| `tests/classical/` | sentetik çiftler, geçersiz girişler | test kanıtı |
| `artifacts/classic/` | gerçek val/test | tahmin, örnek ara görseller, parametre kaydı, CPU süre |
| `reports/results/classic/` | izinli sayısal çıktılar | küçük özet, yöntem/deney kanıtı |

## 3. Sıralı teknik işler
**A. Başlangıç (2–3 saat).** Aynı boyutta iki görüntüyü oku, gri seviyeyi doğrula, mutlak fark oluştur, sabit eşik ve bağlı bileşen analiziyle kutu çıkar. K1 bu temel yöntemin adı. Aynı görüntüde sıfır tahmin, kontrollü çizgi kopukluğunda pozitif bölgede kutu beklenir. Her kutuyu §3 xyxy sisteminde döndür, sınıf/score null. Minimum alan/threshold ayarı başlangıçta küçük örnekle test edilir. Fark alma işlemi negatif değerlerde uint8 taşmasına uğramamalı. Boyut/eksik dosya hatası açık olmalı. İlk gün gerçek data gelmezse sentetik çizgi örneği ile çalışır.

**B. K2 ve K3 (3–4 saat).** Tek `detect` fonksiyonunda config ile seçilen varyantlar: K2 = K1 + her iki girdiye fark öncesi aynı 3×3 Gauss (morfoloji kapalı); K3 = K1 + eşik sonrası seçilen 3×3 açma veya kapama (Gauss kapalı). Aynı eşik, minimum alan, padding ve kutu çıkarıcıyı üç varyantta koru; ortak değerleri val'de seç, yalnız ilgili bileşen ayarını val'de dene. Başlangıç eşik adayları 15/30/60, alan 2/5/10 px; küçük kusurları silme riskini incele. K1–K2 ve K1–K3 karşılaştırmaları birer bileşeni değiştirir. Üç ayrı detector ve ek Otsu deneyi yok. Ara aşamaları §5 formatında kaydet. İyileşme garanti edilmez.

**C. Val ve dondurma (2–3 saat).** Işıl manifest/GT ve ortak evaluator çıktısını sağlar. K1–K3 adayları aynı val ID'lerinde test edilir. Ana seçim F1@0.50; eşitlikte recall sonra daha basit config. Klasik üç yöntem de nihai testte raporlanır, en iyi klasik aday sadece val'den belirlenir. Testte eşik, padding, alan, Gauss/morfoloji değiştirilmez. Config'de kullanılan varyant, threshold, kernel, alan, padding, grayscale, ROI (temiz test için yok) kaydı ve commit hash'i bulunur.

**D. Gerçek test ve hata analizi (3–4 saat).** Dondurulmuş üç yöntemi 500 resmî test ID'sinde koş; eksik kayıt hata, boş kutu başarı değil. §5 JSONL her örnek için. Klasik süre ölçümünü §7 kapsamında aynı yerel cihazda Elif ile koordine et; model/IO hariç. En az iki başarılı ve bir yanlış alarm/kaçırma örneğini gerçek veriden seç; mümkünse küçük kusur kaybı veya hizalama hatası göster. Testte sonuçlar düşükse değiştirme, tartış. Elif'in geçerli ROI maskesi desteği için config'de opsiyonel ROI'yi uygula (ROI dışı fark/morfoloji maskesi sıfır); ROI yoksa klasik temiz test değişmez.

## 4. Kabul ve testler
- Aynı çift → fark sıfır; pozitif kusur yok (seçilen eşik uygunsa). Çizgi kopukluğu → konuma yakın pozitif kutu. Fazladan çizgi de yakalanabilir.
- Gri/BGR eşdeğer girişte renk dönüşümünün doğru çalışması; farklı boyut ve bozuk dosyada anlaşılır hata.
- Kutu x1<x2, y1<y2, sınırlar içinde; OpenCV xywh dönüşümü doğru; score ve class null. Boş sonuç [] olarak serialize edilir.
- Tek akışta K2 yalnız Gauss, K3 yalnız morfoloji değiştirir; ortak parametreler sabit. Aynı config/girdi aynı tahmin; işlem sırasının kaydı; K1/K2/K3 ara aşamalarının adları ortak sözleşmeyle uyumlu.
- ROI dışına sahte fark taşmaz, ROI yokken temiz davranış korunur.
- Val seçim ve test sonuçları ayrı; gerçek sonuçlar mock'tan ayrı; performans iddiası yalnız gerçek evaluator çıktısından.

## 5. Bağımlılıklar ve teslim
İlk gün Işıl'ı beklemeden sentetik görüntülerle başla. Işıl'dan manifest + GT + evaluator beklenir; yoksa sadece kendi detector smoke testine devam. Nisanur'un modelini beklemez. Elif'e üç config, örnek JSONL ve kaydedilmiş ara aşamalar 14 Aralık'ta; test JSONL ve süre kaydı 15 Aralık'ta. Elif'in dönüşmüş manifesti geldiğinde kendi batch adaptörünle seçilmiş klasik varyantı koşup dayanıklılık JSONL ve hata kaydını teslim et. UI detector import etmez. Kendi adaptöründeki hatayı kendin düzelt, ortak schema değişecekse önce PRD PR'ı. Repo koordinasyonu: private repo, develop PR hedefi, her kişiye dal; başkasının commit'ini kendi adına yapma. Git'e veri ve büyük ağırlık koyma.

## 5.1 Işıl ile ortak teknik çalışma
Ortak PRD §9.1 geçerlidir. İlk gün Işıl'ın 12 geliştirme çiftini görsel olarak ikinci kez kontrol et: referans/test uyumu, GT kutusunun kusur üzerindeki yeri, gri seviye ve fark görüntüsündeki belirgin sorunlar. `artifacts/classic/pilot_review.csv` ve `pilot_predictions.jsonl` dosyalarını teslim et. Ham etiketi veya ayrımı kendin değiştirme; şüpheli kayıtları Işıl'a bildir. Işıl veriyi doğrularken sentetik örnekle K1/K2/K3 geliştirmeye devam et. 14 Aralık'ta her aday için aynı val ID'leri üzerinde JSONL üret; Işıl'ın summary/per-image/per-class recall çıktıları ile birlikte yanlış ve kaçırılmış kusurları incele. Parametre kararını sen ver, Işıl hesaplamayı kontrol eder. Test öncesi config'i dondur. 15–16 Aralık'ta Işıl'ın nihai hata ID'lerini kendi ara görüntülerinle eşleştirerek `reports/results/classic/error_review.csv` oluştur; test sonucuna göre yeniden ayar yapma. Görsel denetim ve hata analizi zaten mevcut görevin parçasıdır; ek uygulama geliştirmesi değildir. Nisanur'un YOLO eğitimi bu aşamalara bağlı değildir.

## 6. Günlük plan ve rapor katkısı
| Gün | Çıktı |
|---|---|
| 13 Aralık | sentetik + Işıl ile 12 çift pilot denetimi, K1 ve ilk K2/K3, ara görüntüler |
| 14 Aralık | Işıl ile val bileşen karşılaştırması, parametre sabitleme, adapter teslimi |
| 15 Aralık | K1/K2/K3 gerçek temiz test, CPU süre, evaluator girdi dosyaları |
| 16 Aralık | Işıl ile hata örnekleri, klasik grafik/tablolar, dayanıklılık tahminleri, kendi rapor ve sunum açıklaması |

Risk: önceden binarize veri Gauss/morfoloji yararını azaltabilir; sonuç olumsuzsa da akademik bulgu. Bileşenler GT'den küçük/çok sayıda çıkabilir; val'de sınır kutusu politikasını test et, testte değiştirme. Otomatik hizalama kapsam dışı; zaman azsa ek padding denemesi kısaltılır, üç ana yöntem ve gerçek test korunur. Sunum katkısı: klasik akış, formül ve ara adımlar, parametre gerekçesi, val/test ayrımı, gerçek karşılaştırma/hata örnekleri. Kendi kodunu ve deneylerini ekipçe yazılan rapora aktar.
