# DefectVision — Ortak PRD

**Sürüm:** 1.2 (ekip incelemesine açık)  
**Tarih:** 13 Aralık 2026 | **Geliştirme:** 13–16 Aralık | **Tampon:** 17 Aralık | **Teslim:** 18 Aralık  
**Ders:** BLM4142 Görüntü İşleme  
**Ekip:** Zeynep Işıl Pelit, Beyza Ayan, Nisanur Gören, Elif Nur Aydın

v1.2 değişiklikleri: YOLO veri dönüşümü Işıl'a devredildi; UI yalnız kayıtlı sonuçları okur; K1–K3 tek akışta bağımsız bileşen varyantlarıdır. Diğer kapsam ve dört günlük süre korunur.

Bu belge bir iç geliştirme planıdır; akademik rapor veya tamamlanmış deney sonucu değildir. Öğretim üyesinin özgün çalışma ve dış yardım kuralları önceliklidir. Ekip planı kendi değerlendirmesinden geçirir; kodu ve akademik raporu kendisi yazar. Hazır kütüphane ve genel ön eğitim ağırlıkları için öğretim üyesinden teyit alınır. Olumlu teyit olmadan YOLO kapsamı kesinleşmiş kabul edilmez.

## 1. Amaç ve kapsam

Çıplak baskılı devre kartındaki görünür bakır yol/yüzey kusurlarının referanslı klasik görüntü işleme ve tek görüntüden çalışan YOLO11n ile tespitini karşılaştırmak. Ana araştırma sorusu: İki sistem, aynı etiketli test örneklerinde sınıftan bağımsız kusur konumu başarısı ve CPU işlem süresi bakımından nasıl farklılaşır? İkinci soru: Kontrollü küçük kayma ve parlaklık değişikliği bu başarıyı nasıl etkiler?

- **Zorunlu:** DeepPCB denetimi, dondurulmuş veri ayrımı; K1/K2/K3 klasik deneyleri; izin ve GPU erişimi sağlanırsa ekibin kendi YOLO11n transfer eğitimi; ortak kutu değerlendirmesi; altı sınıflı YOLO metrikleri; sınırlı dayanıklılık deneyi; basit görsel demo; gerçek sonuçların ekipçe raporlanması.
- **Girdi farkı:** Klasik yöntem sağlam referans + incelenen görüntüyü, YOLO yalnız incelenen görüntüyü kullanır. Bu, eşit bilgiye sahip iki model değil, aynı görevde farklı bilgi gereksinimleri olan iki sistem karşılaştırmasıdır.
- **Kapsam dışı:** elektriksel doğrulama, lehim/komponent analizi, sağlam kart sınıflandırma iddiası, piksel maskesi başarısı, yeni YOLO mimarisi, başka model denemeleri, hazır PCB ağırlığı, otomatik hizalama (opsiyonel), API sunucusu, veritabanı, kullanıcı hesabı, canlı kamera, dağıtım ve üretim hattı entegrasyonu.
- Düşük başarı da geçerli deney sonucudur; minimum başarı eşiği uydurulmaz. Yeni bilimsel algoritma iddiası yoktur.

## 2. Veri kaynağı incelemesi ve kabul kapısı

**Birincil kaynak:** https://github.com/tangsanli5201/DeepPCB ; Tang, He, Huang, Yang, *Online PCB Defect Detector On A New PCB Defect Dataset*, 2019, arXiv:1902.06197, https://arxiv.org/abs/1902.06197 (Shanghai Jiao Tong University; ön baskı). **Bağımsız akademik destek:** Scientific Data 2024, https://www.nature.com/articles/s41597-024-03656-8 ; Sensors 2023, https://pmc.ncbi.nlm.nih.gov/articles/PMC10538067/ .

Kaynakların doğruladığı: 1.500 çift (3.000 görüntü), 640×640, çizgisel CCD ile elde edilmiş büyük görüntülerden kırpılan ve şablon eşleştirmeyle hizalanan alt görüntüler, eşikleme ile ön işleme, altı kutu etiketi, kısmen yapay eklenen kusurlar. Orijinal README yaklaşık 3–12 kusur/örnek bildirir. Makale Şekil 2'de bildirilen etiket adetleri:

| Sınıf | Geliştirme | Test |
|---|---:|---:|
| open | 1149 | 553 |
| short | 924 | 393 |
| mousebite | 1258 | 490 |
| spur | 1047 | 398 |
| copper | 927 | 394 |
| pin-hole | 927 | 393 |
| Toplam | 6232 | 2621 |

Bu sayılar makaleye aittir; indirilen sürümde tekrar sayılıp farklılık varsa belgelenir. Arşiv bu plan hazırlanırken ağ engeli nedeniyle yerelde indirilemedi, dolayısıyla bütün dosyalar/hash'ler henüz kontrol edilmedi. Dosya denetimi Işıl'ın ilk gün kabul kapısıdır. Kaynak repo MIT olarak işaretli olsa da veri için yalnız araştırma kullanımı notu var: görüntü ve etiket arşivi GitHub'a tekrar yüklenmez, veri kaynağından alınır. Model ağırlığı lisansı da ayrıca kontrol edilir.

**Doğrulanan gerçek dosya sözleşmesi:** Resmî `PCBData/trainval.txt` 1000 satır, `PCBData/test.txt` 500 satır. İlk listedeki örnek iki boşluk ayrımlı yol içerir: `group20085/20085/20085000.jpg group20085/20085_not/20085000.txt`. İlk yol bir örnek kökü işaret eder; mevcut görüntüler `group20085/20085/20085000_temp.jpg` ve `.../20085000_test.jpg`. Etiket dosyasında örnek satır `409 394 435 422 3`. README biçimi virgülle gösterse de gerçek örnek boşlukla ayrılmıştır. Okuyucu boşluk (ve belgelenmişse virgül) kabul eder, tam beş alan ve tamsayı bekler. `group20085` ve `group13000` hem geliştirme hem test listesinde görülmüştür. Grup klasörü doğrulanmıştır, fiziksel kart kimliği olduğu doğrulanmamıştır. Kaynak: https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master/PCBData/trainval.txt ; https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master/PCBData/test.txt ; https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master/PCBData/group20085/20085_not/20085000.txt .

**Denetim kapısı:** kaynak commit SHA + çekme tarihi ve arşiv hash'i; iki listenin satır ve benzersiz ID sayıları; her üç dosyanın varlığı/okunabilirliği/çözünürlüğü; sınıf 1–6; kutuların pozitif alanı ve sınırı; eksik/boş etiketler; dosya ve görüntü içeriği hash'leriyle yinelenen görüntüler; gruplar ve bölümler arası çakışmalar; sınıf dağılımı, kutu boyutları ve en az 12 örneğin görsel etiket kontrolü (her sınıftan en az iki kutu). Çıktı `artifacts/data/audit.json` ve `audit_summary.csv`. Beklenmeyen bozuk kayıtlar sessizce atılmaz; IDs ve gerekçe raporlanır. Resmî testten kayıt çıkması zorunluysa sonuçta hem beklenen hem kullanılan sayı belirtilir. Aynı test görüntüsü eğitimde birebir varsa eğitimden çıkarılır, test sabit kalır; aynı grup olması tek başına aynı görüntü demek değildir.

## 3. Veri bölümleri ve sınıf/koordinat sözleşmesi (v1)

- Test listesi aynen korunur. `trainval` içinde hedef yaklaşık %80 train/%20 val; klasör gruplarını mümkün olduğunca bütün tut, her altı sınıfın iki bölümde de bulunduğunu kontrol et. Sayı grup nedeniyle değişebilir. Uygun grup ayrımı mümkün değilse gerekçeli deterministik örnek ayrımı (seed 42) + açık sızıntı uyarısı. Seçim yalnız geliştirme etiketlerine göre. Resmî trainval/test grup örtüşmesi ortadan kalkmış gibi yazılmaz; görülmemiş tasarım genellemesi iddia edilmez. Bölümler arası aynı ID/aynı içerik yasak. Augmentasyon yalnız train. Testte parametre seçimi yok. Manifest hash'i değişirse deney sürümü değişir.
- Ortak kimlik `group20085/20085000` gibi grup+stem; tüm dosya yolları `PCBData` köküne göre göreli POSIX yol. Mutlak kişisel dizin Git'e girmez. CSV başlıkları: `sample_id,group_id,reference_path,test_path,annotation_path,split,width,height`. Örnek: `group20085/20085000,group20085,group20085/20085/20085000_temp.jpg,group20085/20085/20085000_test.jpg,group20085/20085_not/20085000.txt,train,640,640` (train burada **temsili**; ayrım denetimle kesinleşir).

| DeepPCB ID | İç/YOLO ID | Ad |
|---:|---:|---|
| 1 | 0 | open |
| 2 | 1 | short |
| 3 | 2 | mousebite |
| 4 | 3 | spur |
| 5 | 4 | copper |
| 6 | 5 | pin-hole |

ID 0 DeepPCB arka planıdır, kusur değildir. Ortak kutu `xyxy` piksel, orijin sol üst, x sağa/y aşağı, yarı açık sürekli aralık; `0 ≤ x1 < x2 ≤ W`, `0 ≤ y1 < y2 ≤ H`. Kaynak köşelerinin son piksel dahil olup olmadığı README'de açık değil. Başlangıç kararı köşeleri geometrik sınır olarak kullanmak, +1 eklememek. Işıl ilk gün görüntü üstünde ve kaynak açıklamasıyla kontrol eder, aksi kanıt varsa sözleşme v1.3 ve dönüşüm tüm modüllerde birlikte güncellenir. Kutu kırpma sessiz yapılmaz; ham etiket sorunu denetimde kaydedilir. OpenCV bileşen `(x,y,w,h)` → `(x,y,x+w,y+h)`. YOLO `class_id cx cy w h`, normalize: cx=(x1+x2)/(2W), cy=(y1+y2)/(2H), w=(x2−x1)/W, h=(y2−y1)/H. Örnek `409 394 435 422 3` → sınıf 2, merkez (422,408), genişlik 26, yükseklik 28; normalize `(0.659375,0.6375,0.040625,0.04375)`; round-trip en fazla 0,01 px fark. Belge: https://docs.ultralytics.com/datasets/detect/ .

## 4. Mimari, ortam ve sahiplik

Tek Python repo. Yerelde CPU. Python 3.11 önerilen; Colab'ın gerçek Python, torch, CUDA sürümleri kaydedilir, zorla CUDA kurulmaz. Kütüphaneler: temel NumPy ve OpenCV (`opencv-python`, tek OpenCV paketi); değerlendirme için Python standart kütüphanesi; YOLO için Ultralytics 8.3.202 (önerilen başlangıç pini, PyPI'de yayımlanmış), COCO başlangıcı `yolo11n.pt` release v8.3.0; Streamlit yalnız demo için. Matplotlib yalnız grafik gerekiyorsa. `torch` yalnız YOLO ortamında. Yerel başlangıç pinleri NumPy 1.26.4, OpenCV 4.10.0.84, Streamlit 1.41.1; birlikte kurulum henüz denenmedi, ilk gün smoke test sonrası gerçek uyumlu sürümler `requirements/*.txt` içinde dondurulur; Colab ile yerel Python/torch ayrı lock kayıtları tutulur. Model ağırlığının resmi URL'si ve SHA256'sı kaydedilir (https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt). Ultralytics AGPL-3.0 koşulları ve veri kullanım notu kontrol edilir. Model kaynakları: https://docs.ultralytics.com/models/yolo11/ ; https://pypi.org/project/ultralytics/8.3.202/ .

```
DefectVision/
  README.md, .gitignore             # repo sahibi / ekip incelemesi
  docs/prd/                         # beş PRD, sözleşme v1
  requirements/{core,yolo,ui}.txt   # ilgili sahipler (core Işıl, yolo Nisanur, ui Elif)
  configs/{data,classic,yolo,robustness}.json
  src/data/                         # Işıl (audit, prepare, export_yolo)
  src/evaluation/                   # Işıl
  src/classical/                    # Beyza
  src/yolo/                         # Nisanur
  notebooks/yolo_train.ipynb         # Nisanur
  src/robustness/                    # Elif
  app/                              # Elif
  tests/{data,evaluation,classical,yolo,robustness,app}/
  fixtures/mock/                    # Işıl: sentetik sözleşme örneği
  data/raw/PCBData/                 # Git dışı, resmi kaynak
  data/processed/yolo/              # Git dışı
  artifacts/{data,classic,yolo,evaluation,robustness}/
  models/                           # Git dışı, erişim/checksum kaydı
```

Git'e PRD, ekip kodları, yapılandırmalar, sentetik testler, izinli küçük sayısal özetler girer. Veri/etiket arşivi, ağırlık, checkpoint, büyük sonuçlar, `.env`, `.venv`, kişisel dosyalar ve Colab çıktılarının büyük kopyaları girmez. `artifacts/` altındaki paylaşılması gereken gerçek sonuçları küçük CSV/JSON olarak ayrı `reports/results/` dizinine kopyalayın; veri kopyalamayın. Drive'da erişimi sınırlandırılmış ortak klasör, her çıktı için SHA256 ve sürüm. Her üye yalnız kendi modülünden sorumlu, ortak dosyada değişiklik PR ile.

## 5. Ortak modül ve çıktı sözleşmeleri (v1)

Aşağıdaki örnekler veri biçimi belirtir, çalışır uygulama kodu değildir. Dosya sahibi şemaya uyumu test eder; ortak değerlendirici tekrar implement edilmez.

- `artifacts/data/manifest.csv`: §3; `artifacts/data/ground_truth.jsonl`: her satır tek örnek, tüm GT kutuları, boş liste geçerli. `artifacts/data/classes.json`: §3; `dataset_meta.json`: kaynak SHA, manifest SHA256, seed, gerçek split sayıları, grup örtüşmesi, denetim durumu, sözleşme sürümü.
- Gerçek etiket örneği: `{"schema_version":"1.0","sample_id":"mock/001","split":"val","width":640,"height":640,"boxes":[{"bbox":[100,100,120,120],"class_id":0}],"is_mock":true}`.
- Tahmin JSONL: başarıyla işlenen her örnek için bir satır yazılır. Kutu bulunamazsa geçerli boş tahmin `boxes: []` olarak kaydedilir. `{"schema_version":"1.0","sample_id":"mock/001","split":"val","method":"K1","condition":"clean","width":640,"height":640,"boxes":[{"bbox":[100,100,120,120],"class_id":null,"confidence":null}],"elapsed_ms":null,"is_mock":true}`. YOLO için class_id 0–5 ve confidence 0–1; klasik için null, uydurma skor yok. Aynı deneyde ID benzersiz; tüm tahminler aynı görüntü uzayında. Gerçek çalışmada is_mock=false ve ölçülen elapsed_ms ≥0; mock süre null. Tahmin satırında `status` zorunlu değildir. Alan yoksa `ok` kabul edilir. Alan verilirse `ok` veya `error` olmalıdır. Batch hataları ayrı `errors.jsonl` dosyasında `sample_id` ve `error` ile bildirilir. Batch `run_meta.json`, koşunun tamamlanıp tamamlanmadığını `complete` ve hata sayısını `n_errors` ile belirtir. Tahmin, GT ve sonuç dosyaları mock/real ayrı klasörde tutulur; değerlendirici karışık kaynakları reddeder.
- Klasik adaptör: `src/classical/detector.py`, `detect(reference, inspected, config) -> boxes, stages`; girdiler aynı boyutlu uint8 2D gri veya OpenCV BGR; renk dönüşümü açık; stages yalnız bellek içinde/örnek kayıtları olarak `reference_gray,test_gray,difference,binary,cleaned` anahtarları. Kullanılmayan stage null. Batch sarmalayıcı manifest ve cfg okuyarak K1/K2/K3 JSONL üretir.
- YOLO adaptör: `src/yolo/inference.py`, `detect(inspected, model, config) -> boxes`; aynı uint8 görüntü, model bir kez yüklenir, BGR/RGB sözleşmesi kendi testinde doğrulanır, çıktı orijinal koordinata dönüştürülür. Eksik ağırlık açık `model_unavailable`; klasik çalışmaya devam eder. Notebook yalnız eğitim; test adaptörü CPU çalışabilir. Batch sarmalayıcı aynı JSONL.
- Dosya arayüzü ana entegrasyon yöntemidir. UI yalnız manifest, GT/tahmin JSONL, summary CSV, run_meta JSON ve kaydedilmiş ara görüntüleri okur; model, detector veya evaluator modülü import etmez ve canlı çıkarım yapmaz. Her yöntem sahibi kendi batch adaptöründen ve kayıtlı çıktılarından sorumludur. Dayanıklılıkta Elif `artifacts/robustness/<condition>/manifest.csv`, `ground_truth.jsonl`, `condition.json` ve dönüştürülmüş görüntüleri erişimi kısıtlı ortak klasörde verir; manifestte test_path bu koşulun görüntüsüne, reference_path değişmemiş referansa çözülür. Her koşulun veri kökü run_meta içinde belirtilir; sample_id korunur; Beyza ve Nisanur kendi adaptörlerini çevrimdışı çalıştırıp ortak tahmin dosyalarını döndürür. Elif ortak evaluator ile bunları ölçer; UI bu aşamadan da bağımsızdır. İlk gün sentetik fixture; ikinci gün gerçek val çıktıları; üçüncü gün dondurulmuş test. Mock gerçek sonuçlara girmez.
- Değerlendirme girdileri: GT JSONL, prediction JSONL, manifest, deney config ve varsa batch hata dosyası. Değerlendirici `errors.jsonl` içinde `error` alanının yanı sıra uyumluluk için `reason` alanını da kabul eder. Eksik veya başarısız örnekler ölçülen kapsama alınmaz. Başarılı boş tahmin, geçerli `boxes: []` satırıyla belirlenir. Çıktı `artifacts/evaluation/<experiment_id>/summary.csv` sütunları `method,condition,split,iou_threshold,n_images,n_gt,n_pred,tp,fp,fn,precision,recall,f1,mean_matched_iou,mean_ms,median_ms,is_mock,status`; `per_image.csv`: sample_id, tp, fp, fn, matched_ious, elapsed_ms; `per_class_recall.csv` gerçek sınıfa göre sınıftan bağımsız yakalanma oranı; `run_meta.json` deney ID, manifest/config/model hash, donanım, sürüm, kod SHA, seed, zaman, eşleştirme kuralı, ölçülen kapsam, n_errors. Değerlendirici `summary.csv` ve kendi `run_meta.json` dosyasında `status` değerini, istenen örneklerin tamamı ölçüldüyse `complete`, eksik veya başarısız örnek varsa `incomplete` olarak yazar. Kayıtlı dosya yoksa UI “sonuç üretilmedi” yazar.
- YOLO dışa aktarım sözleşmesi: `src/data/export_yolo.py` sahibi Işıl; `data/processed/yolo/{images,labels}/{train,val,test}`, `data.yaml`, `export_audit.json` ve `id_map.csv` (sample_id,stem,split). Her ID için benzersiz ters eşlenebilir stem (örn. `group20085__20085000`), yalnız test_path görüntüsü, boş GT için boş etiket, normalize xywh ve altı sınıf. §3 round-trip ≤0,01 px ve görsel kontrol zorunlu. Küçük paket ayrı `data/processed/yolo_pilot/` dizininde, test dışı; tam test export eğitim/val seçimine kapalı. Nisanur eğitimden önce sayı, YAML ve label okunabilirliği kontrolü yapar; dönüşüm hatalarını Işıl düzeltir.
- Ara görüntüler: yöntem sahibi seçili ID için `artifacts/classic/<experiment_id>/stages/` altında PNG ve `stage_index.csv` (sample_id,stage,path) kaydeder. UI eksik dosyada açıklama gösterir.
- Deney ID örn. `clean-test-K1-v1` veya `shift3-test-Y11n-v1`; yeniden koşuda run ID benzersiz, önceki sonuç üzerine yazılmaz. `condition.json`: condition, parent_sample_id, dx, dy, brightness_factor, ROI, eligible_ids, excluded_ids, input policy. Model metadata: başlangıç/son ağırlık yolu ve hash, package/torch/CUDA/Python, seed, train/val manifest hash, epoch/batch/imgsz, GPU adı, eğitim süresi, en iyi doğrulama epoch/metric, train commit, kaynak URL.

## 6. Klasik deneyler ve YOLO

K1/K2/K3 tek `detect` akışının config ile seçilen üç sürümüdür; üç ayrı detector yazılmaz. K1: gri seviye → mutlak fark → sabit eşik → bağlı bileşen ve minimum alan filtresi → kutu. K2: K1 + her iki görüntüye fark öncesi aynı Gauss filtresi (3×3 başlangıç); morfoloji kapalı. K3: K1 + eşik sonrası seçilen açma veya kapama (3×3 başlangıç); Gauss kapalı. K1–K2 ve K1–K3 kontrollü karşılaştırmaları için ortak eşik, minimum alan, padding ve kutu çıkarıcı sabit tutulur; bunlar doğrulamada seçilip dondurulur. Yalnız ilgili bileşen ayarı val'de seçilir. Küçük kusurların silinmesi ve kutu örtüşmesi gerçek sonuçlarla tartışılır. Testte GT çıkarım girdisi değildir. Otsu ek deneyi bu dört günlük ana kapsamda yoktur.

YOLO: tek Nano nesne tespit modeli; 640 çözünürlük küçük kusurlar için korunur. Başlangıç COCO ağırlığı (PCB eğitimi yok). Önce 8–16 train ve birkaç val örneğiyle 1–2 epoch uçtan uca smoke; sonra tam train/val ile 3 epoch ölçüm, zaman bütçesine göre toplam 30 epoch hedefi (örn. 10–50 arası gerçek ölçüme bağlı), batch 8 başlangıç, OOM ise 4; seed 42, augmentasyonlar kaydedilir ve gerçek dışı ağır dönüşümlerden kaçınılır. Teste bakmadan val mAP50-95 ile best seçimi; val ortak F1 için confidence adayları 0.15/0.25/0.35/0.5, NMS IoU sabit 0.5 başlangıç ve max_det 300; kesin değerler val'de dondurulur. Ultralytics sınıflı mAP hesabı için düşük skor eşiğiyle standart validator ayarları ayrıca kaydedilir; ortak F1 confidence ile aynı olmak zorunda değil. Checkpoint her epoch veya en az düzenli ara kayıt, `best.pt`, `last.pt`, eğitim ayarları ve CSV Drive'a aktarılır. Colab kesilirse aynı çalışma checkpoint'inden resume; bitmiş kısa koşunun best'i ile yeni uzun koşu başlatmak ayrı run olarak kaydedilir (resume gibi gösterilmez). GPU yoksa ücretsiz erişim garanti değildir (https://research.google.com/colaboratory/faq.html); ilk gün sorun bildirilir, izinli başka GPU seçeneği öğretim üyesiyle görüşülür, yoksa yalnız klasik gerçek sonuçlar ve YOLO'nun tamamlanamadığı dürüstçe raporlanır. Doküman: https://docs.ultralytics.com/modes/train .

## 7. Ortak başarı testi ve ölçüm

1. Val üzerinde her yöntemin ayarlarını seç, config hash ile kilitle. Teste ilk erişimden önce model best ve eşikler sabit. Resmî testte her yöntem için aynı 500 ID, aynı GT, sınıf yok sayılarak değerlendirme. Eksik/bozuk örnekler şeffafça raporlanır; eşit karşılaştırma için ortak geçerli ID kümesi kullanılır.
2. IoU = kesişim/birleşim, yarı açık xyxy. Her görüntüde tüm eşik üstü aday çiftlerini IoU azalan, eşitlikte GT/pred sıra indeksi artan şekilde sırala; ikisi de kullanılmamışsa eşleştir. Bu deterministik greedy yöntem iki tarafı en fazla bir kez eşler; global optimal eşleştirme olmayabilir, tüm yöntemlerde aynıdır. Ana eşik ≥0.50; ek duyarlılık >0.33. Orijinal DeepPCB >0.33 VE sınıf eşleşmesi ister; sınıftan bağımsız ek sonuçları literatür skoru ile eşdeğer gösterme. TP=eşleşme, FP=eşleşmeyen tahmin (tekrar kutu dahil), FN=eşleşmeyen GT. Mikro P=TP/(TP+FP), R=TP/(TP+FN), F1=2TP/(2TP+FP+FN); sıfır payda 0 ve gerekçesi yazılır. Ortalama IoU sadece TP'lerde, TP=0 ise null. Her koşul için n_gt/n_pred ve hata sayıları. Sınıf bazlı recall gerçek GT sınıfı üzerinden, klasik tür tahmin ediyor iddiası yok.
3. YOLO özel: standart Ultralytics val/test çıktılarıyla 6 sınıf için mAP50, mAP50-95, sınıf metrikleri, confusion matrix ve eğitim/val kaybı; test sonunda bir kez. Test confidence ayarı mAP ile karıştırılmaz. Klasik yönteme altı sınıflı mAP veya pixel IoU/accuracy uygulanmaz.
4. Hız: aynı yerel CPU, aynı örnekler, batch=1, aynı sabit thread ayarı mümkünse, 5 warm-up ve en az 3 tekrar (ör. 30 sabit test ID; süre kıtlığında 1 tekrar + açıklama). Görüntü okuma ve model yükleme hariç, gerekli ön işleme + inference + postprocess dahil. Klasikte referans hazır bellekte, YOLO'da ağırlık bir kere yüklenir. Median ve mean ms/örnek; CPU modeli, RAM, thread, örnek sayısı, sürüm kaydı; ayrı GPU zamanı varsa ayrı tablo. Tam test batch süreleri farklı kapsam ise ayrı etiket.
5. Hata örnekleri: yanlış alarm, kaçırma, yetersiz kutu örtüşmesi; küçük kusur boyutuna göre performans opsiyonel. Sağlam test kartı oranı/specificity veya gerçek fabrika performansı iddiası yok; veri ön işlenmiş, yapay kusurlar mevcut.

## 8. Dayanıklılık protokolü (önceden belirlenmiş sınırlı ek deney)

Ana temiz test bittikten sonra. Seed 42 ile geometri açısından uygun test ID'lerinden en fazla 50 örnek sabitlenir; sonuçlara bakarak seçim yapılmaz. `clean_subset`, `shift3` (+3 px x, +3 px y), `brightness80` (test görüntüsü piksel değerini 0.8 ile çarp, uint8'e yuvarla/kırp); zaman kalırsa shift1 ve brightness120. Referans hiç değiştirilmez; iki yöntem de aynı değişmiş incelenen görüntüyü alır. Sağlam referansla kayma bir uyumsuzluk testidir. Kaymada GT kutularına aynı dx/dy eklenir. Tüm koşullar için ortak ROI `[8,8,632,632]` (640 görüntüde). Orijinal ve kaydırılmış bütün GT kutuları tam ROI içinde olan örnekler seçilir; kesilen/taşan kutusu olan örnekler bu alt deneyden tamamen çıkarılır, sayısı yazılır; ana 500 testi etkilenmez. Bu geometrik seçim sonuçları sınır kusurlarına genellememeyi gerektirir. Görüntü dışı alan sabit padding; klasik fark maskesinde ROI dışını sıfırla, morfoloji sonrasında da aynı maske; YOLO tam görüntü tahmini yapar, her iki yöntemin kutuları ROI'ye kırpılır, sıfır alanlıları atılır. Kırpılan tahmin sayıları kaydedilir. Temiz subset de aynı ROI politikasını kullanır. Yapay parlaklık değişimi gerçek ışık fiziği değil, binarize görüntü bozulması. Sonuçlar eşleşmiş aynı ID'lerin koşullar arası F1 düşüşü ve hata örnekleri; varyantlar yeni bağımsız örnek olarak toplama eklenmez. Süre kısıtında 20 uygun ID ve yalnız shift3/brightness80, mümkün değilse açıkça ertelenmiş deney. GT yalnız deney seçimi/geometri ve değerlendirme için, çıkarım girdisi değildir.

## 9. Dört kişilik görevler, bağımlılıklar ve dosya sahipliği

| Üye | Sahiplik | Aktif saat (tahmin) | Teknik zorluk | Belirsizlik | Entegrasyon | GPU |
|---|---|---:|---|---|---|---|
| Zeynep Işıl Pelit | veri denetimi/manifest + YOLO export + ortak evaluator | 12–15 | yüksek | orta | orta-yüksek | yok |
| Beyza Ayan | klasik algoritmalar, bileşen/parametre deneyleri, klasik süre | 12–15 | yüksek | yüksek | orta-yüksek | yok |
| Nisanur Gören | YOLO eğitim/çıkarım, sınıflı metrikler ve sınıf bazlı hata analizi | 12–15 | yüksek | yüksek | orta | yalnız eğitim |
| Elif Nur Aydın | dayanıklılık/ROI, karşılaştırma koşucusu, görsel demo | 12–15 | yüksek | orta | orta | yok |

Işıl GT/manifest ve tek YOLO export'unu üretir (`src/data/export_yolo.py`); Nisanur yalnız bu paketi kullanır, dönüşümü tekrar yazmaz. Işıl'ın ek dönüşüm yükünü sınırlamak için tek parser, tek dönüşüm ve ortak görsel denetim kullanılır; Nisanur eğitim kabul kontrolü ve sınıf bazlı hata analizini üstlenir. Beyza klasik hata analizi/grafikleri, Nisanur YOLO grafikleri, Elif yalnız karşılaştırma/robustness grafikleri ve kayıtlı sonuç UI. Her üye kendi adaptöründen ve hatalarından sorumlu. Saatler eğitim beklemesi hariç tahmini aktif efordur; kişisel iş paketlerine ek olarak her üyenin kendi deney notları, PR incelemesi ve ortak rapor/sunuma 1–2 saatlik katılımı dahildir. Gerçek denge ilk gün yeniden kontrol edilir.

| Alan | Ana sahip | Teslim ettiği sözleşmeli çıktı |
|---|---|---|
| `src/data`, `src/evaluation`, `configs/data`, `fixtures/mock`, core requirements | Işıl | manifest, GT, audit, YOLO küçük/tam paket, evaluator, summary schema |
| `src/classical`, `configs/classic`, `tests/classical` | Beyza | K1/K2/K3, JSONL, ara görüntüler, val seçimi |
| `src/yolo`, `notebooks`, `configs/yolo`, yolo requirements | Nisanur | checkpoint meta, CPU adapter, altı sınıflı sonuç |
| `src/robustness`, `app`, `configs/robustness`, ui requirements | Elif | dönüşüm, ROI/deney metadata, kayıtlı tahmin değerlendirmesi, UI |
| `docs/prd`, README, .gitignore, `reports/results` | Beyza repo koordinasyonu, herkes kendi çıktı dosyası | PR ile değişiklik; her üye kendi rapor kısmı |

| Kim | Kimden bekliyor | Gerçek çıktı | Beklemeden yapılacak iş |
|---|---|---|---|
| Işıl | Beyza (denetim ikinci geçişi) | geliştirme örneklerinin görsel kontrolü ve hata teşhisi | sentetik kutu örnekleriyle evaluator, kaynak kontrolü |
| Beyza | Işıl | pilot manifest/GT, doğrulanmış val manifest/GT, evaluator ve per-image hata çıktısı | 1–3 örnek/sentetik çiftle K1–K3 ve kutu adaptörü |
| Nisanur | Işıl | küçük doğrulanmış YOLO paketi, ardından tam train/val/test export + metadata | Colab ortamı, elle hazırlanmış sentetik YOLO örneği ile smoke |
| Elif | Işıl | evaluator + GT | sentetik dönüşüm ve ROI testleri, UI mock |
| Elif | Beyza/Nisanur | temiz ve bozulmuş örnekler için standart tahmin JSONL, ara görüntü/metadata | kayıtlı örneklerle UI; mock değerlendirme ve dönüşüm |
| Beyza/Nisanur | Elif | dayanıklılık alt kümesi, dönüşmüş girdiler ve ROI | temiz test adaptörünü bağımsız çalıştırma |
| Işıl | Beyza | K1 pilot/val tahminleri, ortak görsel denetim ve hata teşhisi | evaluator'ın doğru/boş/duplicate testleri |
| Işıl | Nisanur | val/test tahminleri | evaluator ve klasik yöntem doğrulaması |

İlk yarım gün: sınıf/koordinat, sample_id ve manifest, tahmin şeması, split politikası ve sonuç biçimi sabitlenir; gerçek split denetim sonrası kilitlenir.

Mock fixture: 640×640 yapay çizgi görüntüsü ve kopukluk (ekip kendi üretir), GT `[100,100,120,120]`, TP aynı kutu, ikinci aynı kutu FP, uzak kutu FP; 1 GT + 3 pred → TP1 FP2 FN0 P1/3 R1 F1=0.5. Boş tahmin → FN1; ayrı kaymış kutu kontrolü. Model mock class=0 confidence=0.8, açık `is_mock=true`. Gerçek veri gelmeden dört rol de ilk gün çalışır. Fixture test sonuçları rapora gerçek sonuç diye girmez.

### 9.1 Işıl–Beyza ortak çalışma hattı (v1.2)

İki rol bilinçli olarak daha sık birlikte çalışır; ancak karşılıklı blokaj oluşturulmaz. Işıl ham veriyi ve gerçek kutuları yönetir, Beyza algoritmayı geliştirir. Nisanur (YOLO) ve Elif (dayanıklılık/UI) bu ortak klasik deney hattına bağımlı değildir; Nisanur Işıl'ın YOLO paketini, Elif ortak veri/sözleşme ve kayıtlı tahminleri tüketir. Model eğitimi klasik parametrelerin seçilmesini beklemez. Işıl küçük paketi ilk yarım günde, tam paketi veri denetiminden sonra paylaşır. Küçük gerçek pilot geliştirme kümesinden alınır; final split'te val/test olan pilot görüntüden öğrenen smoke ağırlığı ana eğitimde kullanılmaz; ana eğitim genel COCO ağırlığından yeniden başlar. Ortak evaluator'a ihtiyaç duyan son değerlendirmeler doğal entegrasyon bağımlılığıdır.

| Kapı | Işıl'ın teslimi | Beyza'nın teslimi | Tamamlanma koşulu |
|---|---|---|---|
| 13 Aralık, ilk yarı | Geliştirme verisinden 12 doğrulanmış pilot çiftin `artifacts/data/pilot_manifest.csv` ve `pilot_gt.jsonl` dosyaları; sınıf ve koordinat politikası | `artifacts/classic/pilot_review.csv`: çift uyumu, GT kutusu, gri seviye ve fark görüntüsü gözlemleri, şüpheli ID ve gerekçe | Pilot, yalnız train/val adaylarından seçilir. Işıl kaynakla doğrular; Beyza ikinci göz olarak görsel denetler. Gerçek veri gecikirse sentetik örnekle geçici çalışma yapılır. |
| 13–14 Aralık | Pilot denetimi sonrası `manifest.csv`, `ground_truth.jsonl`, `dataset_meta.json` ve evaluator sözleşmesi; SHA/hash | `artifacts/classic/pilot_predictions.jsonl` ve örnek ara aşamalar; olası eşleştirme/etiket sorunları | Aynı ID ve koordinatlar doğrulanır; Beyza bulguları iletir, veri değişikliğinin tek sahibi Işıl'dır. Nihai val ayrımı bu kapıda sabitlenir. |
| 14 Aralık | Aynı val ID'leri için `per_image.csv`, `summary.csv`, `per_class_recall.csv` (aday başına) | K1/K2/K3 adaylarının JSONL çıktıları; val F1'e dayalı `configs/classic.json` | Birlikte TP/FP/FN ve küçük kusur örnekleri incelenir. Işıl ölçümü, Beyza parametre seçimini sahiplenir. Test açılmadan tüm seçimler dondurulur. |
| 15–16 Aralık | Nihai test değerlendirmesi, yanlış/kaçırılmış ID listesi | Dondurulmuş klasik tahminler, ara aşama görselleri ve `reports/results/classic/error_review.csv` | Test yalnız analiz için kullanılır; yeni parametre seçimi yapılmaz. İki üye bulguları çapraz kontrol eder, kendi rapor bölümünü yazar. |

Pilot inceleme yeni bir veri temizleme kuralı veya testten öğrenme aracı değildir. `pilot_review.csv` alanları: `sample_id,pair_ok,gt_overlay_ok,observation,needs_review`; hata inceleme CSV alanları: `sample_id,method,error_type,observation`. Bu ek işler mevcut 12 görsel denetim ve klasik hata analizi içinde paylaştırılır; yeni bir iş paketi değildir. Işıl kodu/GT'yi, Beyza kendi config ve detector dosyasını değiştirir; karşılıklı PR incelemesi yapılır. Pilotun gecikmesi, Nisanur'un sentetik YOLO smoke veya Elif'in mock geliştirmesini durdurmaz. Tam veri denetimi bitmeden gerçek YOLO eğitimi başlatılmaz.

## 10. Dört günlük takvim ve entegrasyon kapıları

| Gün | Işıl | Beyza | Nisanur | Elif | Ortak kapı |
|---|---|---|---|---|---|
| 13 Aralık | kaynak/manifest/audit, 12 çift pilot ve küçük YOLO paketi, evaluator başlangıcı | K1 + sentetik K2/K3, pilot çapraz denetimi | Colab GPU/ortam, küçük paket smoke | ROI+mock UI/dosya değerlendirmesi | küçük veri → tahmin → evaluator → gösterim, mock açık |
| 14 Aralık | gerçek split/GT ve tam YOLO paketi, klasik val ölçümleri | val K1–K3 ve Işıl ile parametre/hata analizi | Işıl'ın train/val paketini doğrulama, kısa eğitim ve ana bütçe | dönüşümler, arayüz/fixture | gerçek val sonuçları, şema kilidi |
| 15 Aralık | ortak test değerlendirme | dondurulmuş K1–K3 test, süre | best checkpoint, CPU test, sınıflı sonuç | kayıtlı temiz test, ortak hız/karşılaştırma ve dönüşmüş manifest | temel sonuç tablosu ve hatalar |
| 16 Aralık | denetim ve Beyza ile hata özeti kontrolü | klasik hata görselleri/rapor | model meta/grafikler/rapor | kayıtlı dayanıklılık tahminleri, minimal demo | gerçek sonuç/rapor/sunum taslağı |
| 17 Aralık | birlikte kontrol | birlikte kontrol | birlikte kontrol | birlikte kontrol | tampon, PDF/PPTX/ZIP ve baskı kontrolü |
| 18 Aralık | tek ekip üyesi Classroom yükler | | | | basılı ve dijital aynı |

İlk gün sonu küçük akışın gerçek YOLO olmadan mock ile çalışması kabul; ikinci gün gerçek data gate ve izin/GPU durumu; üçüncü gün temel test; dördüncü gün ek deney. Gecikme sırası: gelişmiş UI/rapor otomasyonu yok; dayanıklılık 20 ID'ye iner; otomatik hizalama yok. Korunacak: veri denetimi, ayrım, gerçek klasik deney, mümkünse gerçek transfer eğitimi, tarafsız test, dürüst rapor. GPU yok/öğretim üyesi izin vermezse kapsam yeniden onaylanır; gizli hazır ağırlık veya uydurma metrik yok.

## 11. GitHub iş akışı

Önerilen repo: `beyzz6/DefectVision`, **Private**, default `main`, entegrasyon `develop` (mevcut ekip projelerindeki akışa benzer). Repo henüz oluşturulmuş kabul edilmez; GitHub'da oluşturulduktan sonra üyeler doğru hesap adlarıyla davet edilir. `main` yalnız doğrulanmış teslim sürümü. `develop` ilk PRD ve skeleton, herkes buradan feature dalı açar:

- `feature/01-data-evaluation` (Işıl)
- `feature/02-classical-vision` (Beyza)
- `feature/03-yolo-detection` (Nisanur)
- `feature/04-robustness-ui` (Elif)

Her üye gerçek işini küçük commit'ler halinde push eder; PR hedefi `develop`; en az bir başka üye sözleşme/sonuç kontrolü yapar. Kırık durumlar draft PR olarak kalır. Gün sonunda develop güncellenir; doğrudan main push yapılmaz. Son gün `develop → main` PR, teslim etiketi `v1.0-submission` ve kaynak ZIP. Sözleşme değişimi önce ortak PRD v1.x PR ile; eski çıktıların sürümü korunur. Gerçek contributor kendi hesabıyla commit eder. GitHub katkı grafiği default branch ve private contribution ayarlarına bağlıdır.

## 12. Kabul ve akademik teslim

| Rubrik | Üretilecek kanıt |
|---|---|
| Sunum kalite/profesyonellik 20 | tutarlı slaytlar, sade demo, süre kontrolü, 2–3 gerçek görsel |
| Teknik içerik 20 | K1–K3, YOLO transfer, girdi farkı, parametre gerekçesi, işlem akışı |
| Sonuç/analiz 15 | aynı testte TP/FP/FN, P/R/F1/IoU, hız, YOLO sınıf metrikleri, hata ve kısıt |
| Soru–cevap 5 | her üye kendi deneyini ve ortak metrikleri açıklayabilir |
| Akademik yazım 15 | ekipçe özgün başlık, özet, giriş, yöntem, deneyler, sonuç, referanslar |
| Teknik derinlik 25 | denetim logu, sürüm/seed/config, tekrar çalıştırma talimatı, gerçek sınırlamalar |

PDF rapor + PDF/PPTX sunum + kaynak ZIP (notlandırma dışı ama zorunlu), rapor basılı/dijital birebir. Bir kişi Classroom yükler; her üyenin teknik katkısı ve commit/PR kanıtı ayrı belirtilir. Her üye kendi yöntemi, ayarları, en az bir başarısız örnek ve sınırlama, gerçek çıktı yollarını hazırlar. Ekip akademik raporu kendisi yazar. PDF kuralları: proje ekip 2–4, dört kişide bireysel katkı, rapor ve uygulama, özgünlük, dış yardım ve AI denetimi. Açık minimum performans oranı yok.

**Ortak tamamlanma:** tüm geçerli örnekler sayılmış; sözleşme doğrulamaları geçilmiş; bağımsız test config/hash dondurulmuş; iki sistemin gerçek sonuçları veya açık kapsam sapması; tüm hesaplar yeniden üretilebilir; mock ayrılmış; en az bir doğru, yanlış, kaçırılan kusur örneği veya yoksa gerçek gerekçe; arayüz ağırlıksız ve model/evaluator import etmeden kayıtlı çıktılarla çalışır; lisans/atıflar; teslim paketleri ve bireysel katkılar doğrulanmış. Başarı oranı ve süre henüz ölçülmemiştir.
