# Veri yönetimi ve ortak başarı değerlendirmesi

Zeynep Işıl Pelit · 18 Aralık 2026 · Kişisel PRD 01 §3 ve §6.
Bu bölüm doğrulanmış veri, validation, iki yöntemin temiz test ve dayanıklılık
sonuçlarını içerir. İki yöntemin ortak cihazdaki CPU kayıtları ve hız
karşılaştırması da doğrulandı. Beyza'nın AI destekli son görsel yorumu
sayısal kayıtlarla eşleştirildi; kişisel PRD kapsamındaki rapor tamamlandı.

## Veri kaynağı ve ayrım

DeepPCB kaynağı `08e98c4db5922613fb97176eb3d6497d48260cb1` commit'ine
sabitlendi. Kaynak arşiv SHA256'sı
`e2380725de34ad8e897a51d83a6ced863c95f1c0d2ed25ac9e810903840c9cd4`.
1.500 referans–kusurlu görüntü çifti ve etiket dosyaları kaynak arşivle
eşleştirildi. Görüntüler 640×640; sınıf, kutu sınırı, pozitif alan,
okunabilirlik ve benzersiz ID denetimleri geçti.

Resmî 500 test kaydı özgün sırada korundu. Geliştirme kümesi klasör grupları
train/val arasında ayrılarak 800/200 bölündü; iki bölümün grup ortaklığı yok.

| Bölüm | Görüntü çifti | GT kutusu |
| --- | ---: | ---: |
| Train | 800 | 5688 |
| Validation | 200 | 1185 |
| Test | 500 | 3140 |
| Toplam | 1500 | 10013 |

| Sınıf ID / adı | Train | Val | Test |
| --- | ---: | ---: | ---: |
| 0 / open | 1059 | 224 | 659 |
| 1 / short | 852 | 176 | 478 |
| 2 / mousebite | 1157 | 222 | 586 |
| 3 / spur | 963 | 179 | 483 |
| 4 / copper | 841 | 169 | 464 |
| 5 / pin-hole | 816 | 215 | 470 |

Kaynak sınıfları 1–6'dan ortak sözleşmedeki 0–5'e eşlendi. Kutular piksel
kenarı tabanlı yarı açık `[x1,y1,x2,y2]` olarak ele alındı; alan hesabına +1
eklenmedi. YOLO export normalize merkez/eni/boyu kullanır. Piksele geri
dönüş hatası ≤0,01 px koşulunu sağladı. Tam export'ta 1.500 görüntü–etiket
eşleşmesi doğrulandı; Nisanur'un paket kabul denetimi hata bildirmedi.

12 geliştirme çiftindeki ortak görsel inceleme tamamlandı. İşaretlenen
`00041172`, `13000046`, `20085197` örnekleri kaynak görüntü ve GT
değiştirilmeden, iletken kenarı farklılıkları veri sınırlılığı olarak kaydedilerek
kapatıldı. Bu karar bütün etiketlerin hatasız olduğunu kanıtlamaz.

## Ölçüm yöntemi

Ortak karşılaştırma sınıftan bağımsız kutu tespitini ölçer. IoU, iki kutunun
kesişim alanının birleşim alanına oranıdır. Eşiği geçen aday çiftler azalan
IoU, sonra GT indeksi, sonra tahmin indeksiyle sıralanır. Greedy eşleştirme
bir GT'yi ve bir tahmini en fazla bir kez kullanır. Eşleşen çift TP,
eşleşmeyen tahmin FP, eşleşmeyen GT FN sayılır.

Ana eşik **IoU ≥0,50**, ek eşik **IoU >0,33**. Mikro ölçütler önce bütün
görüntülerin sayaçları toplanarak hesaplanır:

- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = 2TP / (2TP + FP + FN).
- Sınıf bazlı recall, eşleşen GT'nin sınıfına göre hesaplanır.

Sıfır paydada oran 0; eşleşme yoksa ortalama eşleşmiş IoU boş kaydedilir.
Başarılı `boxes: []` geçerlidir. Eksik/başarısız kayıt ölçüm dışında kalır ve
koşu `incomplete` olur; tam sonuç gibi karşılaştırılmaz. Sınıflı mAP ayrı
YOLO ölçütüdür; bu evaluator'ın F1 değeriyle aynı ölçüt değildir.

## Bağımsız doğrulanmış validation sonuçları

Aşağıdaki bütün koşular aynı 200 val örneği ve 1.185 GT kutusundadır.
Tablo ana IoU ≥0,50 eşiğinde sınıftan bağımsız mikro sonuçları gösterir.
Yüzdeler yalnız gösterimde yuvarlandı; seçimde kesin TP/FP/FN oranları kullanıldı.

| Yöntem / ayar | TP | FP | FN | Precision % | Recall % | F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K1, threshold 15 / min_area 10 | 33 | 12378 | 1152 | 0,2659 | 2,7848 | 0,4854 |
| K2, aynı ortak ayarlar | 63 | 26931 | 1122 | 0,2334 | 5,3165 | 0,4471 |
| K3-Opening, aynı ortak ayarlar | 9 | 3357 | 1176 | 0,2674 | 0,7595 | 0,3955 |
| K3-Closing, aynı ortak ayarlar | 81 | 20010 | 1104 | 0,4032 | 6,8354 | 0,7614 |
| YOLO11n, confidence 0,50 | 1073 | 92 | 112 | 92,1030 | 90,5485 | 91,3191 |

K1'in dokuz adayı önceden belirlenmiş threshold 15/30/60 ve minimum alan
2/5/10 ızgarasında karşılaştırıldı. Seçim sırası kesin F1, recall, düşük FP,
sabit aday sırasıdır. K2 ve K3 ortak ayarlar korunarak değerlendirildi;
Closing en yüksek klasik F1'i verdi ve Beyza tarafından donduruldu.
YOLO'nun 0,15/0,25/0,35/0,50 adayları bağımsız değerlendirildi; Nisanur'un
0,50 seçimi doğrulandı. Bunlar validation sonuçlarıdır; test başarısı değildir.

Klasik skorun düşüklüğü sayaç/hash/ID tutarsızlığıyla açıklanmadı. Pilot
incelemede fark maskelerinin iletken kenarlarına tepki verdiği, bazı
tahminlerin GT'ye temas etse de gerekli IoU'yu sağlamadığı görüldü.
K2 daha fazla TP ile birlikte daha fazla FP, Opening daha az tahmin ile
daha fazla FN üretti. Bu gözlemler hataların tüm fiziksel nedenlerini kanıtlamaz.
Parametreler test sonucuna göre değiştirilmeyecektir.

## Dondurulmuş yöntemlerin resmî test sonuçları

Beyza'nın üç koşuluk test ZIP'i SHA256
`fd76510de7c9d1b19f42f197ad05bf4b0b226a8b7820c2ce002d3b2a84213e0d`
ile doğrulandı. Her yöntem aynı 500 resmî test ID'si ve 3.140 GT kutusunda
ölçüldü. Toplam 1.500 tahmin satırı tam; hata yok. Üç config'in baytları
validation'da dondurulan hash'lerle aynı. Metadata'daki temiz çalışma commit'i
`a2bd96f` ve bu commit'in detector blob'u dondurma kaydıyla eşleşiyor.
Çıkarım tekrar çalıştırılmadı; bağımsız kontrol kayıtlı tahminler üzerindedir.

| Yöntem | TP | FP | FN | Precision % | Recall % | F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K1 | 89 | 55215 | 3051 | 0,1609 | 2,8344 | 0,3046 |
| K2 | 129 | 103371 | 3011 | 0,1246 | 4,1083 | 0,2419 |
| K3-Closing | 182 | 77247 | 2958 | 0,2351 | 5,7962 | 0,4518 |
| YOLO11n, confidence 0,50 | 2953 | 199 | 187 | 93,6865 | 94,0446 | 93,8652 |

Tablo IoU ≥0,50 içindir. Ek IoU >0,33 F1 sonuçları sırasıyla %1,7384,
%1,2978, %2,2490 ve YOLO için %94,3102'dir. İki eşikte per-image ve GT sınıfı toplamları summary
ile doğrulandı. Testten yeni seçim yapılmadı; K3-Closing kilidi korunuyor.

YOLO'nun 500-ID teslimi ayrıca bağımsız ön kontrol ve ortak evaluator ile
doğrulandı. Özgün iki summary satırı yeniden üretildi; model baytları ve
validation'da onaylanan config hash'i aynı. Kaynak batch metadata'sında
adaptör commit'i verilmemiştir; mevcut kontrol tahmin/model kimliği ve
sayısal sonucun doğrulamasıdır, çıkarım tekrar edilmedi. Nisanur'un sınıflı
mAP50=%96,2015 / mAP50-95=%75,3795 sonucu ayrı validator raporudur;
burada yeniden hesaplanmadı ve ortak F1 ile karıştırılmadı.

Bağımsız seçili hata incelemesinde K3'ün `group90100/90100059` örneğindeki
602 FP'nin 583'ü hiçbir GT kutusuyla pozitif alanlı kesişmiyor. Aynı örneğin
fark görüntüsü iletken kenarlarını izliyor. `group90100/90100009` örneğinde
TP=1, FP=218, FN=12; GT'ye temas eden bazı kutular gerekli IoU'yu sağlamıyor.
Bu iki örneğin genel görünümü incelendi, sayısal tanılar ve görseller teslim
paketine eklendi. Tüm FP'lerin etiketsiz gerçek kusur olduğu veya tüm hataların
tek bir nedenden kaynaklandığı iddia edilmez. Beyza'nın AI destekli iki TP,
bir FP ve bir FN yorumu alındı; üç IoU, eşleştirme kararları ve sayım örüntüsü
doğrulandı. Ortak son yorum kapatıldı; kaynak GT ve yöntem ayarları değişmedi.

## Ortak CPU ölçüm kayıtlarının kontrolü

Ham ZIP SHA256:
`031791aba5fd1096990cae35f7a7f717189eefc619a4ebac9136d2977b09b872`.
Ortak 30 ID'nin sırası ve SHA256'sı; üç tekrar; yöntem başına 90,
toplam 270 sonlu ve negatif olmayan ölçüm; config/manifest/kod kilitleri;
metadata ortalama ve medyanları ham CSV'den yeniden doğrulandı.

| Yöntem | Ölçüm sayısı | Ortalama ms | Medyan ms |
| --- | ---: | ---: | ---: |
| K1 | 90 | 5,260318 | 5,167900 |
| K2 | 90 | 6,030631 | 5,992700 |
| K3-Closing | 90 | 6,109630 | 5,700800 |
| YOLO11n | 90 | 104,456909 | 103,432950 |

Bildirilen ortam i5-12500H, 16 GB RAM, ASUS Recommended güç profili,
Python 3.12.16, OpenCV 4.10.0, NumPy 1.26.4; 1 thread, batch=1,
5 warm-up ve 3 tekrardır. Sabit commit'teki benchmark kodu görüntüleri ölçümden
önce yükleyip warm-up sonrası bütün detect çağrısını zamanlıyor; aynı detector
ön işleme ve son işlemleri içerir. Ölçüm Işıl'ın cihazında tekrar edilmedi.
YOLO'nun 90 ham ölçümü de alındı; ortalama, medyan, min/max, standart sapma,
p95 ve 1000/ortalama-ms değerleri yeniden hesaplanıp metadata ile eşleştirildi.
Aynı ID sırası, 30 görüntü hash'i, model/config kimliği ve önce/ısınma sonrası/
son thread değerleri doğrulandı. Kaynak/paketleme kodu değiştirilmedi.
Görüntü okuma ve model yükleme ölçüm dışında; ön işleme/detect/son işleme dahil.

YOLO için türetilmiş hız 9,5733 FPS. K3-Closing bu cihaz/protokolde ortalama
çağrı süresi bakımından yaklaşık 17,0971 kat daha hızlıdır. Bu fark tespit
başarısıyla birlikte okunmalıdır: test F1'i K3 için %0,4518, YOLO için
%93,8652'dir. FPS gecikmeden türetilir, uçtan uca video akış hızı değildir.
Yeni yöntem/parametre seçilmedi.

YOLO kaydı OS sürümünü `Windows-11-10.0.26300-SP0` olarak sağladı; klasik
kayıtta OS ayrıca yoktur. ASUS Recommended klasik ortam kaydından gelir,
YOLO metadata'sında ayrı güç profili alanı yoktur. Aynı cihaz beyanı ve
CPU/RAM/Python/NumPy/OpenCV/thread uyumu kontrol edildi; ölçüm fiziksel
olarak yeniden tekrarlanmadı. Paket index hash'i metadata'da var, paket kodu
bu iki dosya içinde teslim edilmedi. Ayrıntı `cpu_comparison_2026-12-18.md`
ve `yolo_cpu_check_2026-12-18.json` dosyalarındadır.

## Sınırlılıklar ve tekrar üretilebilirlik

- Resmî trainval/test listelerinde yedi klasör grubu ortaktır. Klasör adı
  fiziksel kart kimliği olarak doğrulanmadığından kart düzeyinde bağımsızlık
  iddiası kurulmaz. Bölümler arası aynı ID veya birebir görüntü kopyası
  saptanmadı. Geliştirme içinde üç örneğin aynı referansı paylaşması denetimde kayıtlıdır.
- Sabit arşivde trainval kutu sayısı makale karşılaştırmasından 641, test
  kutu sayısı 519 fazladır. Kaynak etiketler değiştirilmedi; karşılaştırma
  kaydı veri audit'inde korunmuştur.
- Görsel inceleme 12 geliştirme çiftine dayanır; test başarısı çıkarımı değildir.
- YOLO validation paketinin ilk kontrolünde model kimliği yalnız metadata
  üzerinden doğrulandı. 18 Aralık'ta teslim edilen gerçek `best.pt` dosyasının
  bayt SHA256'sı da dondurulmuş kimlikle eşleştirildi:
  `7ebc5ac651821f48301a53a67fee6da1a65c49f11738dd593dd43fef8955242a`.
  Model yüklenmedi veya yeniden eğitilmedi; sınıflı mAP yeniden hesaplanmadı.
- Dayanıklılık girdileri doğrulandı: aynı 50 resmî test örneğinde üç koşul,
  koşul başına 300 GT. ROI uygunluğu nedeniyle 500 adayın 462'si seçilebilir,
  38'i dışarıdadır. Bu seçim sınır kusurlarına genellemeyi sınırlar. 150 koşul
  görüntüsü bağımsız 150 örnek değildir. Altı yöntem/koşulun ROI sonrası
  sonuçları bağımsız doğrulandı; bu seçim sınırlılığı devam eder.
- Pilot/validation detect süreleri ortak CPU benchmark yerine kullanılamaz.
  İki yöntem aynı cihaz ve 30 test ID'sinde ayrıca ölçülecektir.

Kod: `src/data`, `src/evaluation`; kritik doğrulamalar: `tests/data`,
`tests/evaluation`. Güncel develop'un kökten kontrolünde Linux'ta
**723 test ve 116 alt test** geçti. Buna Windows ZIP ad normalleştirme
simülasyonu ve üretim CLI'sinin test keşfine girmeme kontrolü dahildir; native Windows
tam-suite sonucu ayrıca ekip tarafından doğrulanacaktır.

Kanıtlar: bu dizindeki `test_delivery_2026-12-18.json`,
`k1_validation_2026-12-17.*`, `classical_followup_2026-12-18.*`,
`yolo_validation_2026-12-17.*`, `robustness_inputs_2026-12-18.json`,
`classical_clean_test_2026-12-18.*`, `classical_cpu_check_2026-12-18.*`.
Güncel dayanıklılık kabulü: `robustness_delivery_check_2026-12-18.*` ve
`robustness_posix_inputs_2026-12-18.json`.
Komutlar ve paket bağlantıları: `docs/evaluation_setup.md`,
`docs/test_data_delivery.md`. Nihai teslim kabulü:
`docs/final_evaluation_handoff.md`.

## Ortak hata analizi kapanışı

Beyza'nın iki TP, bir FP ve bir FN örneğine ilişkin AI destekli son test
yorumları kaydedildi. TP IoU'ları 0,5249487355 ve 0,5609284333; seçilen FN
IoU'su 0,3989218329. Son çift ana eşikte eşleşmiyor, ek >0,33 eşiğinde
eşleşiyor; GT alanı 1.855 px², tahmin alanı 740 px². FP sahibinin seçtiği
gözlem olarak korunur; görüntüde 602 FP'nin 583'ünün GT ile kesişmediği
bağımsız doğrulandı. Seçilmiş FP'nin koordinatı mesajda verilmediğinden
tek dikdörtgenin kimliği ayrıca doğrulanmış sayılmaz.

Kontur farkları, olası hizalama hassasiyeti, morfolojik birleşme ve yetersiz
kutu örtüşmesi sınırlılık olarak kaydedildi; kesin fiziksel neden veya
yeni, AI'dan bağımsız uzman görsel onayı iddia edilmez.
Kapanış kanıtı `final_joint_error_analysis_2026-12-18.*` dosyalarındadır.
Temiz test, dayanıklılık, ortak CPU ve kişisel rapor bölümleri tamamlandı.
Ham kayıtların doğrulandığı CPU tablosuna pilot/test detect süreleri veya
mock sonuçlar aktarılmadı.

## Dayanıklılık tesliminin güncel kabulü

Nisanur ve Beyza'nın üçer koşusu, toplam 300 tahmin satırı, bağımsız ön
kontrolden geçti. Her koşul aynı 50 resmî test ID'si ve 300 GT kutusuna sahip;
eksik/hatalı kayıt yok. Config/manifest/GT/model kilitleri uyumlu. Klasik
config clean frozen config'ten yalnız önceden kararlaştırılan ROI ile ayrılır.
Elif ROI sonrası sonuçları teslim etti. Işıl kaynak tahmin–kırpılmış kayıt
ilişkisini, ROI sayaçlarını ve altı koşunun iki eşikte summary/per-image/
per-class çıktılarını ortak evaluator ile bağımsız doğruladı. Elif'in koşucusu
değiştirilmedi ve yeniden çalıştırılmadı; kaydedilmiş ROI çıktıları denetlendi.

| Yöntem | Clean F1 % | Shift3 F1 % | Brightness80 F1 % |
| --- | ---: | ---: | ---: |
| K3-Closing | 0,4780 | 0,4894 | 0,0000 |
| YOLO11n | 95,8264 | 95,1424 | 95,6667 |

Tablo IoU ≥0,50 içindir. YOLO'da clean'e göre değişim yaklaşık -0,6840 ve
-0,1597 yüzde puandır. K3'te shift sonrası F1'in küçük artışı TP'nin 18'den
6'ya ve recall'ın %6'dan %2'ye düşmesiyle birlikte okunmalıdır; azalan FP,
kaçırmaların artmasını örter. İstatistiksel anlamlılık iddiası kurulmadı.
Tam kanıt ve sınırlar `final_evaluation_check_2026-12-18.md` dosyasındadır.

Yeni POSIX arşivdeki 259 içerik dosyası önceki paketle aynıdır; tam
kaynak/piksel/GT denetimi `passed` verdi. Eski ZIP'in paketleme uyarısı
kapanmıştır. Ana manifest ve GT hash'leri değişmedi.
