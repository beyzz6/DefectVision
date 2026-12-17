# Dokuz K1 validation adayının ortak değerlendirmesi — 17 Aralık 2026

Işıl'ın kişisel PRD §3.D ve §5.1 kapsamındaki değerlendirmedir. Beyza'nın
Drive `02_Classical/predictions` teslimi özgün dosya baytları korunarak alındı.

- Arşiv: `beyza_K1_validation_9runs_v1.zip`
- Drive dosya ID: `1LfJDqvyXx87ztv4cbaCBcMbIgx5kQ6IB`
- Arşiv SHA256: `522de7119ee945b4c610ed4b60cf64e782587b93c971f92b9f0b97a477feff5c`
- Teslim manifest SHA256: `0a8a79621c4dbf230ea5bde29a07348bc679bb3c9df5a014a7cf2de8137c8e80`
- Teslim GT SHA256: `df7ba5e7cd8f44fcd19bbfe65733def061f5759ecdfe3680c20f9e21447129fe`

İki veri hash'i onaylı 800 train + 200 val teslimine aittir; yalnız **200 val**
ID'si skorlandı. Her adayda **1.185 GT kutusu**, 200 başarılı tahmin satırı,
boş errors.jsonl vardır. Toplam 1.800 satır tam ve benzersizdir (aday başına).
38 payload dosyasının SHA256 kaydı eşleşti. Config/manifest metadata'sı,
örnek sayıları ve sabit diğer ayarlar doğrulandı. Kaynak dosyalar değiştirilmedi.

| Threshold | min_area | TP | FP | FN | Precision | Recall | micro F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 2 | 33 | 74745 | 1152 | 0.0441% | 2.7848% | 0.0869% |
| 15 | 5 | 33 | 23804 | 1152 | 0.1384% | 2.7848% | 0.2638% |
| 15 | 10 | 33 | 12378 | 1152 | 0.2659% | 2.7848% | 0.4854% |
| 30 | 2 | 28 | 46399 | 1157 | 0.0603% | 2.3629% | 0.1176% |
| 30 | 5 | 28 | 19971 | 1157 | 0.1400% | 2.3629% | 0.2644% |
| 30 | 10 | 28 | 10996 | 1157 | 0.2540% | 2.3629% | 0.4587% |
| 60 | 2 | 27 | 45957 | 1158 | 0.0587% | 2.2785% | 0.1145% |
| 60 | 5 | 27 | 19857 | 1158 | 0.1358% | 2.2785% | 0.2563% |
| 60 | 10 | 27 | 10935 | 1158 | 0.2463% | 2.2785% | 0.4446% |

Tablo sınıftan bağımsız **IoU ≥0.50** içindir. Sıralama `docs/validation_decision.md`
içindeki önceden belirlenmiş protokole göre, yuvarlanmış oranlar kullanılmadan
kesin kesirlerle yapıldı: mikro F1, recall, düşük FP ve sabit aday sırası.

Protokolün en iyi adayı **threshold=15, min_area=10**: TP=33, FP=12.378,
FN=1.152; precision %0,2659, recall %2,7848, mikro F1 **%0,4854**.
Bu değer 0,0048543689320388345 oranıdır; %48,54 veya %4,85 değildir.
En iyi adayın skoru da düşüktür; yüksek FP ve düşük recall açıkça korunmuştur.
Bu sayısal kontrol yanlış alarmların görsel nedenlerini tek başına belirlemez.

Per-image TP/FP/FN toplamları summary ile, sınıf toplamları GT dağılımıyla,
tahmin sayıları ve süre özetleri Beyza'nın teknik CSV'siyle eşleşti. Ek
**IoU >0.33** sonuçları eşlik eden CSV'dedir; parametre sıralamasında kullanılmadı.

## Devir

Beyza'nın onayıyla aynı threshold=15/min_area=10 ve diğer ortak ayarlar
kullanılarak K2, K3-Opening, K3-Closing validation deneylerine geçilebilir.
Bu değerlendirme Beyza'nın config dosyasını değiştirmez veya onun adına
dondurmaz; sonraki yöntemlerin çıkarımı/parametre yönetimi Beyza'dadır.

Kaynak görüntüler ve GT, klasik algoritma, YOLO, UI ve robustness modülleri
korundu. Test verisi değerlendirilmedi. Süreler batch detect ölçümüdür;
metadata 16 OpenCV thread bildiriyor ve warm-up yok. Bunlar gelecekteki
1-thread, batch=1, 5 warm-up, 3 tekrar ortak CPU benchmark'ının yerine geçmez.

Tekrar çalıştırma: `docs/evaluation_setup.md` içindeki dokuz K1 bölümü.
Kod `src/evaluation/k1_validation.py`; dokuz teslimin tamamı doğrulanmadan
karar üretilmez. Ham veri ve tahmin JSONL'leri Git'e eklenmedi.
