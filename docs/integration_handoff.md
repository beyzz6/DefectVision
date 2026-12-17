# Ortak veri ve entegrasyon teslimi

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

## Dayanıklılık paketinin veri kökü

Her koşul dizini bağımsız ve taşınabilir bir veri köküdür:
`--data-root <run>/<condition>`. Manifestin üç dosya alanı da bu kökten
göreli POSIX yollarıdır. Referans görüntüleri baytları değiştirilmeden kopyalanır;
incelenen görüntüye koşul uygulanır. Koşul anotasyonları, o koşulun GT kutularıyla
aynı koordinatlarda, kaynak DeepPCB sınıf numaralarıyla (1–6) yazılır.
JSONL GT ve tahminlerde sınıflar 0–5 olarak kalır. Ana veri seti değiştirilmez.
`condition.json` kökü `.` olarak kaydeder. Paket taşınırken dizinin tamamı
taşınmalı; çıkarım ve evaluator aynı koşul manifestinin baytlarını kullanmalıdır.
Klasik adaptör GT/anotasyonları çıkarım girdisi olarak kullanmaz.

## Arayüz ve testler

Klasik kayıt yükleyicisi K1/K2/K3 adlarını korur; `classical` yalnız çizim
kategorisidir. Eski MOCK kayıtlarındaki `classical` kabul edilir. Aynı dosyada
birden fazla klasik yöntem varsa sessizce birleştirmek yerine hata verilir;
her yöntem için ayrı koşunun tahmin dosyası seçilmelidir.

Kök `pytest.ini`, `--import-mode=importlib` seçeneğini kalıcı uygular.
Standart komut: `python -m pytest -q`. YOLO testleri için ilgili ek
bağımlılıklar da kurulu olmalıdır.

## Bekleyen ortak CPU ölçümü kararı

Beyza'nın i5-12500H/16 GB cihazı ortak CPU için adaydır. İki tarafın da aynı
cihazda çalışabildiği ekipçe doğrulandıktan sonra cihaz ve thread ayarı kayda
geçirilir. PRD: aynı sabit 30 test ID'si, batch=1, 5 warm-up, en az 3 tekrar;
okuma ve model yükleme hariç ön işleme + çıkarım + son işleme dahil. Pilot batch
süreleri bu ölçümün yerine kullanılmaz. Nihai config/model beklenmektedir.
