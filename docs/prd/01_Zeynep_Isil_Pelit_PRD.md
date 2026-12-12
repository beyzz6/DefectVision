# DefectVision — Kişisel PRD 01 | Zeynep Işıl Pelit
**Rol:** Veri sözleşmesi ve ortak nicel değerlendirme | **Dal:** `feature/01-data-evaluation` | **Aktif efor:** 12–15 saat (dört gün)

Bu belge `00_Ortak_PRD.md` v1.2'a bağlıdır. Özellikle §2–5 ve §7'deki veri/koordinat/çıktı sözleşmeleri tek doğruluk kaynağıdır. Akademik teslim metni değildir. Ekip, öğretim üyesi kuralları doğrultusunda kendi uygulamasını ve raporunu hazırlar.

## 1. Amaç ve sınırlar
DeepPCB'nin doğru ve tekrarlanabilir kullanılmasını sağlamak; iki yöntemin aynı gerçek etiketlere göre karşılaştırılacağı sınıftan bağımsız değerlendiriciyi üretmek. Hem veri mühendisliği hem algoritmik kutu eşleştirme ve doğrulama sorumluluğu var. YOLO eğitimi, model ağırlığı export'u, klasik algoritma ve arayüz sahipliği yok. Başkalarının adaptörlerini tek başına düzeltme görevi yok.

## 2. Sahip olunan modüller ve teslimler
| Modül/dosya | Girdi | Çıktı |
|---|---|---|
| `src/data/audit.py` | orijinal PCBData, resmî listeler | `artifacts/data/audit.json`, `audit_summary.csv` |
| `src/data/prepare.py` | doğrulanmış örnekler, `configs/data.json` | manifest.csv, ground_truth.jsonl, classes.json, dataset_meta.json |
| `src/data/export_yolo.py` | temiz manifest/GT/classes | küçük ve tam YOLO paketi, data.yaml, id_map.csv, export_audit.json |
| `src/evaluation/matching.py` | GT ve tahmin kutuları | deterministik bire bir eşleşmeler, TP/FP/FN, IoU |
| `src/evaluation/evaluate.py` | manifest, GT, tahmin, config | §5 summary.csv, per_image.csv, per_class_recall.csv, run_meta.json |
| `fixtures/mock/` | ekipçe üretilen sentetik örnek | küçük manifest, görüntü, GT, tahmin (mock) |
| `tests/data/`, `tests/evaluation/`, `requirements/core.txt` | kendi modülleri | doğrulama testleri, ortam kaydı |

## 3. İş sırası ve kabul kriterleri
**A. Kaynağı sabitle (ilk gün, 2–3 saat).** Resmî repo verisini edin; kaynak commit SHA, kaynak URL, indirme tarihi ve arşiv hash'i kaydet. Repo kodunu kopyalama. Trainval/test satır sayısını 1000/500 doğrula; gerçek dosya adı `_temp.jpg`, `_test.jpg`, label `.txt` şeklinde çözülsün. Birinci listedeki ilk yol gerçek JPG adı olmayabilir; §2'deki somut örneği kullan. Her üç dosyanın okunabilirliğini ve 640×640 boyutunu doğrula. Etiketlerin boşluk ayrımlı olduğu örneği gördüğümüz için virgül varsayma. Beş tamsayı, sınıf 1–6, sınır ve pozitif alan kontrolü. Çıktı hem toplamları hem hatalı ID'leri içersin; hiçbir hatayı sessiz geçme.

**B. Ayrım, GT ve YOLO export (ilk gün/ikinci gün, 4–5 saat).** Resmî testi aynen koru; trainval içinde mümkünse grup bütünlüğüyle ~80/20 ayrım yap. Klasör grubu fiziksel kart ID'si değildir; train/test grup örtüşmesi kaynakta var, sayısını ve listesini yaz. ID, dosya/görüntü hash çakışmalarını denetle; birebir test kopyası eğitimden çıkarılır ve kayda geçer. Her bölümün altı sınıf dağılımı, küçük/büyük kutu özeti; 12 görsel GT kontrolü. Ortak koordinat ve sınıf ID'leri §3'teki gibi; uç sınır dahil belirsizliğini ilk gün incele, değişirse sözleşme PR'ı. Manifest ve GT hash'ini dondur. YOLO dönüşümünün tek sahibi Işıl'dır: §3 ve §5 ile normalize xywh, ID 0–5, eşleşen image/label stem, boş GT için boş label, data.yaml ve id_map.csv üret. Round-trip ≤0,01 px, görsel kontrol ve bölüm sayıları audit'e girer. İlk yarım günde geliştirme örneklerinden küçük pilot paket, 14 Aralık başında tam paket. Tam test paketi eğitim seçimine verilmez. Pilot smoke ağırlığı ana eğitimde kullanılmaz. Kriter: bütün geçerli ID'ler tek kez, tüm dosya yolları çözülür, tüm GT kutuları geçerli; resmi testte kalan/eksik sayı açık.

**C. Ortak ölçütler (paralel başlayabilir, 3–4 saat).** §7'deki aynı IoU/greedy kuralını iki yöntem için uygula. Sınıf etiketi ortak testte eşleşme şartı değildir. TP/FP/FN ve mikro P/R/F1, matched IoU ve süre özetlerini hesapla. Alt sınıflara göre yakalanma oranını gerçek etiket üzerinden ver. Boş tahmin geçerli, eksik kayıt hata; mock ve real karıştırılamaz. Çıktılar aynı schema_version ve run_meta ile kaydedilir; asla sessiz NaN/başarı yüzdesi doldurma. Kriter: sentetik örneklerde beklenen sonuçla tam eşleşme, aynı girdide aynı çıktı, hiçbir kutu iki kez eşleşmez.

**D. Nihai değerlendirme ve kontrol (2–3 saat).** Beyza/Nisanur'un kendi ürettiği val/test JSONL'lerini doğrula; val seçiminden sonra dondurulan cfg ve hash'i kontrol et. Elif dayanıklılık için aynı evaluator'ı çevrimdışı çağırır; UI yalnız dosyaları okur. Özet ve per-image sonuçların toplam tutarlılığını kontrol et. Test sonucundan parametre ayarlama yok. Gerçek sayılar ve hatalar kayıtlı; sonuçlar ortak incelemeye hazır.

## 4. Bağımsız ilk iş ve kritik testler
İlk saat gerçek veri yoksa `fixtures/mock` içindeki elle tanımlı 1 GT ile başla. §9: GT `[100,100,120,120]`, 3 tahmin (aynı, yinelenen, uzak) → TP1 FP2 FN0, F1=0.5. Boş tahmin → FN1; hiç GT + bir tahmin → FP1; eksik satır → hata; kutu tam eşleşme IoU=1, kesişmeyen=0, eşik sınırı testi (≥0.50, >0.33). Aynı tahmin iki GT'yi saymasın; aynı GT'ye iki tahmin sayılmasın. Sıfır alan/geçersiz sınıf reddedilsin. Birkaç fixture ID'de path resolution ve koordinat sınırını doğrula. YOLO export için örnek round-trip, yanlış sınıf ve sınır kontrolü, benzersiz stem ve bölüm sayısı testi. Gerçek dosya üzerinde görsel GT kontrolü ve hash audit; veri erişimi gelmeden gerçek sayıları yazma.

## 5. Bağımlılık ve devir
| Kime | Ne | Ne zaman |
|---|---|---|
| Tüm ekip | ortak mock örneği + schema | 13 Aralık ilk yarı |
| Beyza | 12 çiftlik pilot manifest/GT, sonra sabit val manifest/GT ve aday bazlı evaluator çıktıları | 13–14 Aralık |
| Nisanur | küçük YOLO paketi; ardından tam paket, data.yaml, id_map ve audit | 13 Aralık ilk yarı; 14 Aralık başı |
| Elif | evaluator, fixture summary + gerçek val GT | 14 Aralık |
| Ekip | audit, test summary ve per-class recall | 15–16 Aralık |

İlk saat başka üyeyi beklemez; pilot tesliminden sonra Beyza ile çapraz denetim başlar. Tahminler gecikirse evaluator mock ile doğrulanır, gerçek test tamamlanmış sayılmaz. Veri arşivi/GT Git'e yüklenmez; araştırma kaynağından alınır, sözleşme ve izinli küçük sayısal sonuçlar paylaşılır. Nisanur paket kabul kontrolü/CPU adaptor testini, Beyza kendi detector testini, Elif kendi dönüşüm testini yapar.

## 5.1 Beyza ile ortak teknik çalışma
Ortak PRD §9.1'deki dört devir kapısı uygulanır. İlk gün 12 geliştirme çiftinin pilotunu `artifacts/data/pilot_manifest.csv` ve `pilot_gt.jsonl` olarak ver. Beyza `artifacts/classic/pilot_review.csv` ile çift/GT görsel kontrolünü, fark görüntüsü sorunlarını bildirir; kaynakla doğrula ve denetim raporuna kaydet. Ham veriyi yalnız sen yönetirsin; Beyza GT veya split değiştirmez. 14 Aralık'ta Beyza'nın aday val tahminlerinden ortak evaluator ile aday başına summary/per-image/per-class recall üret; birlikte küçük kusur, yanlış alarm ve kutu örtüşmesi örneklerini kontrol edin. Beyza parametreyi seçip dondurur, sen ölçüm doğruluğunu denetlersin. 15–16 Aralık'ta dondurulmuş test çıktılarını birlikte hata analizi için incele; testten parametre seçme. İkinci göz denetimi önceki 12 görsel kontrolün, ortak analiz mevcut değerlendirme görevinin parçası; saat bütçesi büyütülmez. Nisanur'a küçük ve tam YOLO paketini klasik val seçimini bekletmeden teslim et. Elif'e evaluator sözleşmesi ve mock özetini erken ver.

## 6. Takvim, risk ve rapor katkısı
| Gün | İş / kabul kapısı |
|---|---|
| 13 Aralık | kaynak denetimi + 12 çiftlik pilot ve küçük YOLO paketi, Beyza ile görsel kontrol; fixture ve ilk eşleştirme; geçersiz dosyalar listesi |
| 14 Aralık | manifest/GT ve group split dondurma, tam YOLO export, evaluator val smoke ve Beyza ile aday sonuçları |
| 15 Aralık | gerçek temiz test JSONL ve summary kontrolü; hata sayıları |
| 16 Aralık | Beyza ile klasik hata kontrolü, hata/dağılım tablosu, tekrar üretilebilirlik notu ve kendi rapor bölümü |

Risk: veri indirilemezse ekip ortak erişim sağlar; kaynak sürümünü değiştirme. Grup bazlı val imkânsızsa §3 fallback'i gerekçelendir. En önemli çıktı veri ve ölçüm doğruluğu; ek görseller ertelenebilir. Rapor/sunum katkısı: DeepPCB kaynak ve kısıtları, grup örtüşmesi, class/coordinate, veri ayrımı, IoU ve ölçütler, gerçek denetim tablosu ve tekrar çalıştırma adımları. Kendi kodu/PR'ı, hata örnekleri ve kaynaklarıyla katkısını gösterir.
