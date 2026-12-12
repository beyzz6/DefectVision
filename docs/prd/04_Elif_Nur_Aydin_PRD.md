# DefectVision — Kişisel PRD 04 | Elif Nur Aydın
**Rol:** Dayanıklılık deneyi, kayıtlı tahmin değerlendirmesi ve görsel demo | **Dal:** `feature/04-robustness-ui` | **Aktif efor:** 12–15 saat

`00_Ortak_PRD.md` v1.2 §3–5, §7–9 tek sözleşmedir. Akademik teslim metni değildir. Kendi kodu/deneyini geliştirir; ekip kendi raporunu yazar.

## 1. Amaç ve kapsam
Girdi farklılıklarının etkisini kontrollü deneyle ölçmek ve sonuçları basit görsel uygulamada göstermek. Teknik katkı sadece arayüz değil: geometrik dönüşüm, kutu güncelleme, ROI politikası, karşılaştırma deneylerinin tekrarlanabilir koşul tanımı ve sonuç analizi. Eğitim, klasik detector'ın içi ve ortak evaluator algoritması başka üyelere aittir. Arayüz eğitim/evaluation hesaplarını tekrar yazmaz.

## 2. Dosya sahipliği
| Dosya | Girdi | Çıktı |
|---|---|---|
| `src/robustness/transforms.py` | uint8 image, GT boxes, condition | transformed image, transformed GT, ROI, meta |
| `src/robustness/run.py` | manifest, dönüşmüş GT, kayıtlı prediction JSONL, ortak evaluator | dönüşmüş manifest/girdiler, condition.json, summary |
| `configs/robustness.json` | §8 protokolü | sabit dx/dy/factor, seed, sample limit, ROI |
| `app/main.py` | manifest, tahminler/summary, örnek ara görüntüler | basit Streamlit demo |
| `requirements/ui.txt`, `tests/robustness/`, `tests/app/` | ilgili bağımlılıklar ve sentetik fixtures | smoke test / doğrulama |
| `artifacts/robustness/`, `reports/results/robustness/` | gerçek koşu | F1 farkı, koşul özetleri, karşılaştırma grafikleri |

## 3. Teknik görevler ve kabul
**A. Bağımsız geometri ve mock (3–4 saat).** §8 protokolü: 640×640 görüntülerde test görüntüsü +3 px x/y kaydırılır; referans sabit. Aynı dx/dy GT kutularına eklenir. Parlaklık80: uint8 test piksellerini 0.8 çarp ve yuvarla/kırp, GT değişmez. ROI `[8,8,632,632]` tüm koşullarda aynı; bütün GT kutuları hem orijinal hem kaymış durumda ROI içinde değilse o ID dayanıklılık alt kümesinden çıkarılır (ana test değil). Pred kutularını ROI'ye kırp ve sıfır alanlıları at; klasik fark/morfoloji maskesi Beyza'nın ROI desteğiyle dış alanı sıfırlar. Temiz alt kümede de aynı politika. Dönüşüm kaydında parent ID, dx/dy, faktor, ROI, eligible/excluded ID'ler. Seed 42 ile en fazla 50 uygun örnek; seçim tahmin sonucuna göre yapılmaz. Sentetik resim/GT ile bağımsız test: `[100,100,120,120]` → `[103,103,123,123]`; 200 parlaklık → 160; sınır kutusu örnekleri reddedilir. Model beklenmez.

**B. Kayıtlı tahminlerle deney (3–4 saat).** §5'teki `artifacts/robustness/<condition>/` dönüşmüş görüntü/GT manifestlerini, condition.json ve ROI politikasını Beyza/Nisanur'a teslim et. Her yöntem sahibi kendi dondurulmuş batch adaptörünü çalıştırıp clean_subset/shift3/brightness80 JSONL ve hata kaydı üretir; sen model/detector import etmezsin. Işıl'ın ortak evaluator'ını çevrimdışı çağırarak bu dosyaları ölç; metric kodunu yeniden yazma. Aynı uygun ID'lerde yalnız val'de seçilmiş en iyi klasik varyant ve YOLO yeterli. Model gecikirse mock dosyalarla zinciri dene; gerçek sonuç gibi gösterme. Temiz test karşılaştırmasını kayıtlı sonuçlardan oku. CPU benchmark için §7 koşullarını koordine et; her adaptör sahibi kendi koşusunu üretir. Testten parametre seçme.

**C. Minimal Streamlit (2–3 saat).** İlk gün mock ile çalışabilir arayüz: örnek seçimi (manifest), sağlam+test görüntüsü, iki yöntem kutularının yan yana görünümü, GT isteğe bağlı, klasik ara adım ekranı, YOLO sınıf+score ve kayıtlı metrikler. Kayıtlı tahmin yoksa “sonuç üretilmedi”; model yoksa “YOLO ağırlığı mevcut değil”, klasik taraf çalışır. Mock modunda görünür MOCK etiketi; gerçek sonuç ekranında mock yok. Görüntü açılırken GT ve prediction kutuları orijinal 640 uzayında çizilip görüntüyle birlikte ölçeklenir. Görsel demo veri seti örnekleriyle sınırlı; kamera/upload API, hesap, dağıtım yok. Canlı inference kapsam dışı; demo yalnız kayıtlı manifest/GT/tahmin JSONL, summary CSV, run_meta JSON ve stage_index.csv üzerinden çalışır; model, klasik detector veya evaluator import etmez. GPU/Ultralytics gerektirmez. Ara görüntüler Beyza'nın örnek çıktısından okunur; eksik stage açıklanır.

**D. Grafik ve bilimsel yorum (2–3 saat).** Işıl summary, Beyza klasik ve Nisanur YOLO sonuçları hazır olunca tek karşılaştırma tablosu, F1 ve CPU süre grafiği, dayanıklılık koşullarına göre F1 değişimi, bir doğru/yanlış veya kaçırılmış örnek. Grafikler gerçek kayıtlı CSV'den, sayılar elle uydurulmaz. Klasik ve YOLO girdi farklılığı; ön binarizasyon ve yapay bozulmaların gerçek fabrika koşulu olmadığı; seçilen alt kümenin sınır kusurlarına genellenemediği açık. Klasik ve YOLO'ya özel diğer grafikler ilgili üyelere aittir.

## 4. Doğrulamalar
- Kayma görüntü ve kutuyu aynı yönde taşır; GT parlaklıkta değişmez. ROI iç/dış sınır ve kırpılmış prediction davranışı doğru.
- Aynı koşul+seed aynı örnekleri seçer; test ID'lerini yeni train örneği olarak kullanmaz; varyantları bağımsız veri saymaz.
- İki yöntem aynı değiştirilmiş test görüntüsünü alır; klasik referans sabit; clean subset/shift/brightness aynı ID'ler. GT yalnız geometri ve evaluation için.
- Mock prediction dosyası → çevrimdışı ortak evaluator → kayıtlı summary → UI ilk gün çalışır. Mock sonuçlar gerçek sekmede görünmez. Eksik model, boş tahmin ve kayıp dosya arayüzü çökertmez.
- Kutu çizimlerinin konumu, etiket adları, score ve tablo değerleri kayıtla aynı; gerçek sonuç yoksa boş gösterim. Arayüz metriği yeniden hesaplamaz. Model ve detector modülleri bulunmadan yalnız UI bağımlılıkları ve örnek dosyalarla açılır.

## 5. Bağımlılık ve teslim
İlk gün Işıl'ın fixture'ı gelmese de elle tanımlı bbox/sentetik görüntü ile dönüşüm ve mock UI'ya başla. Işıl'dan evaluator + manifest/GT; Beyza/Nisanur'dan kayıtlı temiz ve bozulmuş prediction JSONL, süre/metadata, Beyza'dan kaydedilmiş ara aşamalar beklenir. Sen dönüşmüş manifest ve ROI'yi bu iki üyeye verirsin; her biri kendi çıkarımını çevrimdışı yapar. UI gerçek model veya kod beklemez; mock kayıtlarla çalışır. 14 Aralık dönüşüm config/ROI ve UI örneği, 15–16 Aralık dönüşmüş manifest ve kayıtlı tahmin değerlendirmesi. Her üye kendi adaptöründen sorumludur. Işıl–Beyza pilot/parametre seçimini bekleme.

## 6. Gün bazında plan
| Gün | Çıktı |
|---|---|
| 13 Aralık | sentetik dönüşüm/ROI testleri, mock UI ve dosya tabanlı değerlendirme |
| 14 Aralık | gerçek val fixture entegrasyonu, kayıtlı sonuç okuma, config sabitleme |
| 15 Aralık | temiz test karşılaştırması ve aynı cihaz süre koşulları, eligible alt küme |
| 16 Aralık | iki bozulma deneyinin gerçek sonuçları, minimal demo, grafik ve kendi rapor bölümü |

Risk: model gecikmesi → UI ve dönüşüm bağımsız, klasik robustness yapılabilir; YOLO eksik açıkça belirtilir. Süre kısıtında 20 ID, yalnız shift3/brightness80; öncelik temiz test, sonra dayanıklılık. İleri UI ve ek dönüşümler çıkarılır; canlı tahmin zaten kapsam dışıdır. Rapor/sunum katkısı: deney protokolü, kayma/ROI ve kutu güncelleme, kontrollü parlaklık, iki sistemin karşılaştırması, demo ve gerçek hata örnekleri. Kendi yöntem ve sonuçlarını ekip raporuna aktar, tüm raporu tek başına üstlenme.
