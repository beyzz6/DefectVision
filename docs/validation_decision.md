# Klasik validation karar kaydı

14 Aralık 2026. Validation çıkarımı başlamadan belirlenen protokol. Parametre
seçimi dondurulmuş 200 örneklik `val` bölümünde yapılır. Resmî `test` bölümü
nihai değerlendirmeye ayrılır.

## K1 taraması

Önce K1 için dokuz kombinasyon aşağıdaki sabit sırayla çalıştırılır.
Her aday aynı val ID’leri, aynı GT ve IoU ≥ 0,50 ile değerlendirilir.
Threshold ve minimum bağlı bileşen alanı dışındaki ayarlar sabit tutulur.

1. `threshold=15, min_area=2`
2. `threshold=15, min_area=5`
3. `threshold=15, min_area=10`
4. `threshold=30, min_area=2`
5. `threshold=30, min_area=5`
6. `threshold=30, min_area=10`
7. `threshold=60, min_area=2`
8. `threshold=60, min_area=5`
9. `threshold=60, min_area=10`

Ortak parametreler için önce en yüksek mikro F1@0,50 seçilir. Eşitlikte en
yüksek recall, ardından en düşük FP ve son olarak listedeki ilk aday.
F1 = `2TP/(2TP+FP+FN)` ve recall = `TP/(TP+FN)` oranları doğrudan sayaçlardan
kesin kesirlerle karşılaştırılır (`Fraction` veya tamsayı çapraz çarpım).
Sıfır payda için oran 0 kabul edilir. Yuvarlama yalnızca gösterimde uygulanır.

## Seçimden sonraki üç koşu

Seçilen K1 threshold ve min_area değerleri ile diğer ortak ayarlar sabit
tutulur. Sıra K2, K3-Opening, K3-Closing’dir. K2’de Gauss, K3’te yalnızca ilgili
morfoloji işlemi etkindir. Bu üç koşu aynı val kapsamını kullanır.

## Pilot bulguları

İki örneklik pilot val bölümünde K2, IoU ≥ 0,50’de `TP=0, FP=123, FN=9` ve
IoU > 0,33’te `TP=4, FP=119, FN=5` verdi. K3-Opening her iki eşikte de
`TP=0, FP=10, FN=9` verdi. Bir açma örneğinde GT dışı maske pikselleri azaldı
ancak kutular eşleşme eşiğine ulaşmadı. K3-Closing için gerçek pilot koşusu
yok. Bunlar pilot bulgularıdır. 200 örneklik validation seçimi bu sayılardan
türetilmez.
