# Ortak veri ve entegrasyon teslimi

**18 Aralık güncel durum:** Tam test verisi/metadata ve 30 CPU ID'si teslim
edildi; PR #20, #22 ve #23 develop'a birleşti. Aşağıdaki eski bulgular ilk
devirdeki anlık durumdur. Elif göreli yollar ve arayüz filtresini kendi
tarafında düzeltti; pytest ad çakışması için Beyza'nın düzeltmesi koordine
edildi. Son sayısal durum ve açık bağımlılıklar
`reports/results/data_evaluation/work_status_2026-12-18.json` ve
`docs/final_evaluation_handoff.md` dosyalarındadır. Klasik üç temiz test ve
CPU ham kayıt kontrolleri tamamlandı. YOLO 500-ID test ve Elif'in dayanıklılık
sonuçları da bağımsız doğrulandı. YOLO ortak CPU ölçümleri geldi; 90 ham çağrı
ve ortak hız tablosu doğrulandı. Ortak son AI destekli hata yorumu da geldi;
üç IoU ve eşleştirme kararları kayıtlarla eşleşti, kişisel PRD kapıları kapandı.
Güncel özet `final_evaluation_check_2026-12-18.md`
dosyasında, `reports/results/data_evaluation` altındadır.

## Validation verisi

Beyza ham `PCBData` kaynağını doğruladı; görüntü ZIP'ini tekrar iletmek gerekmiyor.
Onaylı `manifest.csv`, `ground_truth.jsonl`, `dataset_meta.json`, `classes.json`
ve ilgili `frozen_release.json`/denetim kayıtları birlikte paylaşılmalıdır.
Manifest ve GT yeniden kaydedilmemeli; hash alınırken teslim edilen dosyaların
gerçek baytları kullanılmalıdır. `source_*` hash'leri ana 1.500 örneklik sürümü,
teslim hash'leri ise gönderilen alt kümeyi gösterebilir; birbirinin yerine geçmez.

17 Aralık'ta Drive `01_Data/metadata` içindeki teslim bağımsız olarak doğrulandı:

| Dosya | SHA256 |
| --- | --- |
| manifest.csv | `0a8a79621c4dbf230ea5bde29a07348bc679bb3c9df5a014a7cf2de8137c8e80` |
| ground_truth.jsonl | `df7ba5e7cd8f44fcd19bbfe65733def061f5759ecdfe3680c20f9e21447129fe` |

Bu teslim **800 train / 200 val, 6.873 kutu** içerir; test içermez.
200 val örneğinde 1.185 kutu vardır. Bu iki dosya Nisanur'a kabul edilen
train/val tesliminin hash'leriyle eşleşir. Diğer onay kayıtları bu klasörde
görülmedi; asıl donmuş sürüm kayıtları ayrıca teslim edilmelidir.
Bu doğrulama ham görüntü denetimini yeniden çalıştırma anlamına gelmez.

## Görsel inceleme kararı

`group00041/00041172`, `group13000/13000046` ve `group20085/20085197`
için ortak kapanış kararı: iletken kenarlarındaki farklar veri sınırlılığı olarak
kaydedilir, kaynak görüntüler ve GT değiştirilmez. Kaynak inceleme CSV'si
saklanır; kapanmış kopyada bu üç satırın `needs_review=false` olması ve
gözlem/karar kaydına bağlantı bulunması gerekir. Eski CSV'deki `true` değerleri
tek başına nihai kararın yeniden açıldığı anlamına gelmez. Kapanışın teslimi,
özgün notları veya AI destekli ön inceleme niteliğini değiştirmemelidir.

## Diğer sahiplerden beklenen düzeltmeler

Bu not, kişisel PRD 01 §1 ve ortak PRD'deki sahiplik tablosunu izler.
Işıl `src/data`, `src/evaluation` ve bunların doğrulamasını sahiplenir.
Başkalarının adaptörleri, arayüzü ve deney koşucuları bu değişiklik kapsamında
onlar adına düzeltilmez. Aşağıdaki bulgular sahiplerine iletilmelidir:

- **Elif — dayanıklılık manifesti:** `src/robustness/run.py`, `reference_path`,
  `test_path`, `annotation_path` alanlarını mutlak yollarla yazıyor. Ortak
  sözleşmede yollar tek bir data-root'a göre göreli POSIX olmalı. Elif taşınabilir
  paket düzenini belirleyip kendi koşucusunu günceller; Işıl teslim edilen manifest,
  GT ve hash tutarlılığını evaluator tarafında denetler. Aynı manifest baytları
  çıkarım ve değerlendirmede korunmalı; kaynak veri ve GT değiştirilmemeli.
- **Elif — arayüz:** `app/main.py` içindeki `method="classical"` filtresi,
  gerçek yöntem adları K1/K2/K3 olan kayıtları dışlıyor. Yüklerken gerçek yöntem
  adı, çizerken classical kategorisi kullanılmalı. Tahmin sözleşmesi değiştirilmez.
- **Repo koordinasyonu/Beyza, Elif ve Nisanur — pytest:**
  `tests/classical/test_run.py` ve `tests/robustness/test_run.py` varsayılan
  import modunda çakışıyor. Geçici komut `python -m pytest -q
  --import-mode=importlib`; kalıcı ortak yapılandırma veya dosya adı değişikliği
  ilgili sahiplerce yapılmalı. Bu PR ortak pytest yapılandırmasını değiştirmez.

Bu çalışma veri teslimi, mevcut onay kararı, bağımlılık kaydı ve Işıl'ın ortak
değerlendiricisindeki YOLO validation teslim desteğini kapsar. `app`,
`src/robustness`, `src/yolo`, diğer kişilerin testleri ve kök pytest ayarlarına
uygulama değişikliği içermez.

## Bekleyen ortak CPU ölçümü kararı

Beyza'nın i5-12500H/16 GB cihazı ortak CPU için adaydır. Beyza ve Nisanur
aynı cihazda çalışabildiklerini doğrulayıp cihaz/thread ayarını ortak karara
bağlamalıdır. Işıl ortak veri/ID ve sonuç kayıtlarının tutarlılığını denetler.
PRD: aynı sabit 30 test ID'si, batch=1, 5 warm-up, en az 3 tekrar; okuma ve
model yükleme hariç ön işleme + çıkarım + son işleme dahil. Pilot batch süreleri
bu ölçümün yerine kullanılmaz. Nihai config/model beklenmektedir.
