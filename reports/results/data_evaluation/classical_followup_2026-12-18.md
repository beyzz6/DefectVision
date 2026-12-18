# K2/K3 validation değerlendirmesi — 18 Aralık 2026

Işıl PRD §3.D / §5.1 kapsamında, Beyza'nın `beyza_K2_K3_validation_3runs_v1.zip`
teslimi (Drive ID `1QZ2UPTkK5-ZphZTwHhclN1E1frbt5NZP`) ortak evaluator ile
bağımsız değerlendirildi. Arşiv SHA256:
`ac543a31f3c9563f964a4838979476826f4e2ae0f347f239ae5dbaecdeba3be3`.

Üç koşu aynı 200 val ID'si ve 1.185 GT kutusunu içeriyor. Toplam 600 tahmin
kaydı tam; hata yok. 14 payload hash'i ve kaynak teknik CSV sayımları doğrulandı.
Threshold=15, min_area=10 ve ortak diğer ayarlar K1 seçim kaydıyla uyumlu.
Yalnız Gauss veya Opening/Closing farklarına izin verildi. Metaveri/hash/kutu
sınırı doğrulamaları geçti. Her iki IoU eşiğinde per-image ve sınıf toplamları
summary/GT ile eşleşti.

| Yöntem | TP | FP | FN | Precision | Recall | micro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K1 (önceki doğrulama) | 33 | 12378 | 1152 | %0,2659 | %2,7848 | %0,4854 |
| K2 | 63 | 26931 | 1122 | %0.2334 | %5.3165 | %0.4471 |
| K3-Opening | 9 | 3357 | 1176 | %0.2674 | %0.7595 | %0.3955 |
| K3-Closing | 81 | 20010 | 1104 | %0.4032 | %6.8354 | %0.7614 |

Tablo sınıftan bağımsız IoU ≥0.50 içindir. K3 modları için önceden belirlenen
kesin F1/recall/FP ve tam eşitlikte Opening sırası uygulandı; **Closing** önde.
Dört yöntem arasında da en yüksek birincil F1 Closing'de. Beyza nihai klasik
yöntem/config seçimini onaylayıp dondurmalıdır; bu rapor onun dosyalarını
kendiliğinden değiştirmez. Closing aday config SHA256:
`c3fa24473d4664172a20239ec8f624e14c08df92af718f98c20898aee1003e8e`.

Skorlar düşük. K2 K1'e göre daha çok TP ve daha çok FP üretti; Opening daha az
kutu üretirken daha fazla GT kaçırdı. Closing en yüksek recall/F1'i verdi fakat
20.010 FP ve 1.104 FN devam ediyor. Sayılar, fiziksel nedenleri tek başına
belirlemez. En çok yanlış alarm/kaçırma üreten örnekler eşlik eden error_ids
CSV'sinde Beyza ile görsel çapraz incelemeye hazırlanmıştır.

Kaynak manifest/GT ve algoritmalar değişmedi. Test çıkarımı/puanlaması ve CPU
benchmark yapılmadı; süreler özgün batch detect süreleridir. Test paketinin
hazırlanması/veri denetimi, testten model/parametre seçimi anlamına gelmez.
Tekrar çalıştırma `src.evaluation.classical_followup` komutuyla yapılabilir.
