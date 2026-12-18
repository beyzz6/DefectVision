# Ortak klasik hata analizi kapanışı — 18 Aralık 2026

Işıl kişisel PRD §3.D ve §5.1 kapsamındaki son ortak yorum kapısı kapatıldı.
Kaynak: kullanıcı tarafından bu sohbete aktarılan Beyza Ayan'ın AI destekli
inceleme mesajı. Yeni, yapay zekâdan bağımsız insan/uzman incelemesi yapılmış
olduğu iddia edilmez. Önceki geliştirme pilotu onayıyla bu test hata analizi
ayrı kayıtlardır. Bütün indeksler aşağıda sıfır tabanlıdır.

| Örnek | Tür | Sayısal kontrol | Sonuç |
| --- | --- | --- | --- |
| group90100/90100059 | TP / short | GT 1, tahmin 181, IoU 0,5249487354750513 | IoU ≥0,50 eşleşiyor; bağlantı kusuru gözlemiyle uyumlu |
| group90100/90100009 | TP / open | GT 12, tahmin 147, IoU 0,5609284332688588 | IoU ≥0,50 eşleşiyor; kopukluk gözlemiyle uyumlu |
| group90100/90100059 | FP | 602 FP'nin 583'ü hiçbir GT ile pozitif alanlı kesişmiyor | Sahibinin seçtiği kontur FP gözlemi kaydedildi |
| group90100/90100010 | FN / copper | GT 7, tahmin 65, IoU 0,39892183288409705 | Ana eşikte kaçıyor; ek IoU >0,33 eşleştirmesinde yakalanıyor |

Son örnekte GT alanı 1.855 px², tahmin alanı 740 px². Tahmin GT'nin içinde,
ancak alan ve örtüşme ana eşiği karşılamıyor. Kaynak kutu koordinatları Git
dışındaki özgün dosyalarda korunuyor; sayısal raporda indeksler kullanılıyor. Üç IoU sahibinin altı ondalıklı değerleriyle
uyumlu. Seçilmiş FP'nin koordinat/indeksi mesajda verilmediği için bağımsız
kontrol görüntü düzeyindeki dağılımı doğrular; o tek dikdörtgenin kimliği
sahibinin gözlemine dayanır. Kayıt bu sınırı korur.

Beyza'nın görsel notları iletken konturları boyunca yoğun tepkiler ve Closing
sonrasında bazı bölgelerin birleşmesidir. Kontur farklılıkları, olası hizalama
hassasiyeti, morfolojik birleşme ve yetersiz kutu örtüşmesi yöntemin sınırlılıkları
olarak raporlandı. Hizalama/fiziksel neden ayrı bir kontrollü deneyle izole
edilmedi; kesin nedensellik veya kaynak etiketlerin yanlışlığı iddia edilmez.

Özgün 12 teslim dosyasının hash'leri ve tam GT hash'i yeniden eşleşti.
Config, kaynak görüntüler, GT ve resmî test sonuçları değiştirilmedi. Ek IoU
sonucu ana eşik yerine geçirilmedi; test üzerinden parametre seçilmedi.

Kişisel PRD kapsamındaki veri hazırlama, ortak değerlendirme, validation/test,
dayanıklılık, ortak CPU kaydı ve rapor katkısı tamamlandı; ana veri/sonuç
bağımlılığı kalmadı. Bu kayıt tüm projenin teslim/arayüz/sunum onayı değildir.
Native Windows tam-suite cevabı ek platform takibi olarak ayrı tutulur.
