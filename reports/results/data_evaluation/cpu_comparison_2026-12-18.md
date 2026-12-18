# Ortak cihaz CPU ölçüm kontrolü — 18 Aralık 2026

Işıl kişisel PRD §3.D / ortak CPU protokolü kapsamında salt okunur kontroldür.
Yeni çıkarım veya benchmark çalıştırılmadı; Beyza'nın paylaştığı 90 ham YOLO
ölçümü ve metadata, daha önce doğrulanan 270 klasik ölçümle karşılaştırıldı.

Aynı sabit 30 resmî test ID'si, aynı sırada 3 tekrar: yöntem başına 90 çağrı.
CPU, 1 thread, batch=1, 5 warm-up; warm-up ve başarısız çağrılar ölçümde yok.
Önce/ısınma sonrası/son thread kayıtları 1; eksik, yinelenen veya başarısız
çağrı yok. Sonlu pozitif sürelerden ortalama, medyan, min/max, popülasyon
standart sapması, doğrusal p95 ve 1000/ortalama-ms yeniden hesaplanıp eşleştirildi.
Manifest, 30-ID dosyası, id_map, 30 görüntünün bayt hash'i, model dosyasının
bayt hash'i ve onaylı yöntem config'i doğrulandı. Config/parametre değişmedi.

| Yöntem | Ölçüm | Ortalama ms | Medyan ms | 1000 / ortalama ms |
| --- | ---: | ---: | ---: | ---: |
| K1 | 90 | 5.2603 | 5.1679 | 190.1026 |
| K2 | 90 | 6.0306 | 5.9927 | 165.8201 |
| K3-Closing | 90 | 6.1096 | 5.7008 | 163.6760 |
| YOLO11n | 90 | 104.4569 | 103.4330 | 9.5733 |

Bu cihaz/protokolde K3-Closing'in ortalama çağrı süresi YOLO'nunkinin yaklaşık
1/17.0971'idir. Klasik yöntemler referans–test çiftini, YOLO test görüntüsünü
kullanır; her çağrı bir test örneğini işler. Son sütun gecikmeden türetilir;
görüntü okuma/model yükleme dahil uçtan uca video FPS'i değildir. İki adaptörün
detect çağrısı ön işleme ve son işlemleri kapsar; repository kaynakları incelendi.
Test/değiştirilmiş koşullardaki detect-only süreleri bu tabloya karıştırılmadı.

Ortak bildirilen cihaz i5-12500H, 16 GB RAM, 16 mantıksal CPU. Python 3.12.16,
NumPy 1.26.4, OpenCV 4.10.0 iki teslimde aynı. YOLO metadata'sında
`Windows-11-10.0.26300-SP0`, CPU PyTorch `2.15.0+cpu`, torchvision `0.29.2+cpu`
ve Ultralytics `8.3.202` bildirilmiş. OS bilgisi böylece geldi;
klasik kayıtta ayrıca OS sürümü yok. ASUS Recommended güç profili klasik
ortam dosyasından gelir; YOLO metadata'sında ayrı bir güç profili alanı yok.
Aynı cihaz/protokol beyanı sahibi Beyza'ya aittir; fiziksel ölçüm bağımsız
tekrarlanmadı. Teslimin package_index hash'i kaydedildi, taşınabilir paket
kodunun baytları bu iki dosyayla yeniden doğrulanmadı. Sayısal sonuç ve
hash/ID/ayar tutarlılığı bu sınırlarla kabul edildi.

YOLO ölçüm CSV SHA256:
`72278a97ff846547e83219634c10efe2a6c43ff2b019158e9c4eb76a6333e625`.
Metadata SHA256:
`986f8a9869d48b80592498aecec226e09efa746750b1f807d430fa881b137bad`.
Tam sayılar ve kaynak bağlantıları eşlik eden JSON'dadır.

Testte YOLO F1=%93,8652, K3-Closing F1=%0,4518 idi. Ölçülen daha düşük klasik
gecikme tespit başarısıyla birlikte sunulmalıdır; hız sonucu yeni yöntem seçimi
veya parametre ayarı yapmak için kullanılmadı.

Ortak CPU değerlendirmesi kapandı. Beyza'nın iki TP, bir FP ve bir FN örneğine
ilişkin AI destekli son yorumu da alınıp sayısal kayıtlarla eşleştirildi;
ortak hata incelemesi ve kişisel rapor kapanışı tamamlandı. Kayıt:
`final_joint_error_analysis_2026-12-18.*`.
