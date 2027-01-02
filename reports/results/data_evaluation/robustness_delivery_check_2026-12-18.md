# Dayanıklılık tahmin teslimi — bağımsız kabul

18 Aralık 2026. Işıl kişisel PRD §3.D kapsamındaki veri/sözleşme kontrolüdür.
İki sahibin adaptörü, Elif'in ROI koşucusu ve kaynak dosyalar değiştirilmedi.

Nisanur'un üç YOLO koşusu ve Drive'da bulunan Beyza'nın üç K3-Closing koşusu
ön kontrolden geçti: aynı 50 resmî test ID'si, koşul başına 300 GT, toplam
300 tahmin satırı, eksik/hatalı kayıt yok. Bu, 300 bağımsız test örneği değildir.

| Yöntem | Koşul | Tahmin satırı | Tahmin kutusu | Hata |
| --- | --- | ---: | ---: | ---: |
| yolo | clean_subset | 50 | 299 | 0 |
| yolo | shift3 | 50 | 297 | 0 |
| yolo | brightness80 | 50 | 300 | 0 |
| classical | clean_subset | 50 | 7232 | 0 |
| classical | shift3 | 50 | 2152 | 0 |
| classical | brightness80 | 50 | 367 | 0 |

Başarı metriği hesaplanmadı. ROI kırpması ve ortak evaluator çağrısı Elif'in
sorumluluğundadır. YOLO teslimi tam görüntü koordinatındadır; ROI dışında
kalan kutu sayıları clean/shift/brightness için 2/3/2'dir. Bunlar teslim
hatası sayılmaz; kararlaştırılan ROI işleminin değerlendirmede yapılması gerekir.
Klasik config yalnız önceden belirlenen ROI alanında frozen clean config'ten
ayrılır; threshold, minimum alan ve Closing ayarları aynıdır.

Nisanur'un ikinci bağlantısı eğitilmiş `best.pt` dosyasıdır. 5.471.834 baytın
SHA256'sı `7ebc5ac651821f48301a53a67fee6da1a65c49f11738dd593dd43fef8955242a`.
Dosya indirildi ve bayt hash'i doğrulandı; model yüklenmedi/çıkarım yapılmadı.
Yöntem config SHA256'sı kabul edilmiş validation sürümüyle aynı:
`28750d49eb94d2ebe7be7ce8b27b884f00548b1a80ebf543533f1c668d3d9180`.

Elif'in POSIX paketinin SHA256'sı
`f069686c6fce3f2cd2c57dc43509cd635084d36b8b1598ece73ab4436881ba07`.
259 içerik dosyası önceki paketle byte hash düzeyinde aynıdır. Eski ZIP'in
ters eğik çizgili dizin girişleri karşılaştırmada dosya sayılmadı. Yeni pakette
ters eğik çizgili üye yok; kaynak/piksel/GT denetimi tekrar `passed` verdi.
Önceki paketleme uyarısı kapandı. Tam manifest/GT hash'leri değişmedi.

Hash'ler, ön kontrol sayaçları ve kaynak bağlantıları eşlik eden JSON'dadır.
Elif'ten ROI sonrası summary, per_image, per_class_recall, run_meta ve hata
kayıtları beklenir. Işıl sonuçların kapsam/hash/toplam tutarlılığını denetler.
YOLO 500 temiz test ve ortak CPU karşılaştırması bu teslimin parçası değildir.
