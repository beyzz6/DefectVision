# Nihai ortak değerlendirme kontrolü — 18 Aralık 2026

Işıl kişisel PRD 01 §3.D kapsamındadır. İncelenen develop: `200a1de` (PR #26
dahil). Kaynak veri, GT, dondurulmuş model/config ve sahiplerin modülleri değişmedi.
Yeni çıkarım/eğitim yapılmadı; kayıtlı sonuçlar ortak evaluator ile denetlendi.

## 500 resmî test örneği

Her yöntem aynı 500 ID ve 3.140 GT kutusundadır. Tablo sınıftan bağımsız
IoU ≥0,50 ve mikro oranlardır; seçim için validation'da dondurulan ayarlar korunur.

| Yöntem | TP | FP | FN | Precision % | Recall % | F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K1 | 89 | 55215 | 3051 | 0.1609 | 2.8344 | 0.3046 |
| K2 | 129 | 103371 | 3011 | 0.1246 | 4.1083 | 0.2419 |
| K3-Closing | 182 | 77247 | 2958 | 0.2351 | 5.7962 | 0.4518 |
| yolo | 2953 | 199 | 187 | 93.6865 | 94.0446 | 93.8652 |

YOLO paket SHA256:
`817eb2f030a04dbe3b69e5d8f39ecce3e8c5d6c02a99181b753eef7552c01057`.
Model dosyası baytları, config/manifest/GT kilitleri ve 500 benzersiz test ID'si
kontrol edildi. Nisanur'un teslimindeki iki summary satırı yeniden üretildi;
per-image/per-class toplamları GT ve summary ile eşleşti. Source batch
metadata'sında commit_sha/prediction_code_sha yok; mevcut kayıt, ağırlık ve
çıktı kimliğini doğrular, gerçek çıkarımın tekrar edilmesi değildir.

Nisanur'un sınıflı raporu mAP50=%96,2015 ve mAP50-95=%75,3795 bildiriyor;
bunlar ayrı validator koşusuna aittir, burada bağımsız yeniden hesaplanmadı.
Ortak tabloda bu değerler sınıftan bağımsız F1 yerine kullanılmadı. Yeni test
parametresi seçilmedi. YOLO hata inceleme ID'leri ayrı CSV'de hazırdır.

## Eşleştirilmiş dayanıklılık kontrolü

Aynı 50 resmî test örneği, koşul başına 300 GT. ROI `[8,8,632,632]`.
Elif'in teslim ettiği ROI kayıtları özgün tahminlerle bellekte karşılaştırıldı;
koordinat kesişimi, korunmuş alanlar ve clipped/removed sayıları eşleşti.
Elif'in ROI koşucusu değiştirilmedi/yeniden yürütülmedi; onun kaydettiği ROI
kayıtları ortak evaluator'a verildi. Altı koşunun iki eşikte summary, per-image,
GT sınıfı recall ve combined sonuçları aynı çıktı. Eksik/hatalı örnek yok.

| Yöntem | Clean F1 % | Shift3 F1 % | Brightness80 F1 % |
| --- | ---: | ---: | ---: |
| K3-Closing | 0.4780 | 0.4894 | 0.0000 |
| YOLO11n | 95.8264 | 95.1424 | 95.6667 |

YOLO'da clean'e göre F1 değişimi shift3 için yaklaşık -0,6840, brightness80
 için -0,1597 yüzde puandır. K3 shift3 F1'inde küçük artış olsa da TP 18'den
6'ya, recall %6'dan %2'ye iner; FP azalması tek başına dayanıklılık başarısı
olarak sunulmaz. Brightness80'de K3 ana eşikte TP=0 verir. Örnekler eşleştirilmiş
50 görüntüdür; 300 bağımsız orijinal örnek veya istatistiksel anlamlılık
iddiası yoktur. ROI uygunluğu nedeniyle dışlanan 38 kaynak ID sınırlılığı korunur.

Elif sonuç ZIP SHA256:
`05367c8af215c5ea3adca5d93cfc93955ef3f3c9c3ed68bdf3208682aa58857a`.
YOLO'da 2/3/2 kutu kırpıldı, kutu silinmedi; K3 kutuları zaten ROI içindeydi.
Kaynak tahminler ve GT değişmedi; kaynak-kırpılmış dosya hash zinciri doğrulandı.

## Süre, test ve açık bağımlılıklar

Klasik CPU'nun 270 ve YOLO'nun 90 ham ölçümü doğrulandı. Ortak cihaz,
30 ID ve sıra, 1 thread, batch=1, 5 warm-up, 3 tekrar kayıtları uyumlu.

| Yöntem | Ortalama ms | Medyan ms | 1000 / ortalama ms |
| --- | ---: | ---: | ---: |
| K1 | 5,2603 | 5,1679 | 190,1026 |
| K2 | 6,0306 | 5,9927 | 165,8201 |
| K3-Closing | 6,1096 | 5,7008 | 163,6760 |
| YOLO11n | 104,4569 | 103,4330 | 9,5733 |

Bu cihaz/protokolde K3-Closing yaklaşık 17,0971 kat daha düşük ortalama
gecikme gösterdi; tespit F1 farkıyla birlikte raporlanır. FPS gecikmeden
türetilir, okuma/model yükleme dahil uçtan uca video hızı değildir. Test ve
dayanıklılık detect-only süreleri bu tabloya karıştırılmadı. Son YOLO kaydı
OS sürümünü sağladı. Kaynak doğrulamalar ve ortam/güç profili sınırları
`cpu_comparison_2026-12-18.md` içindedir. Beyza'nın iki TP, bir FP ve bir FN
örneğine ilişkin AI destekli son yorumu da doğrulanıp kaydedildi. Ortak
inceleme kapandı; `final_joint_error_analysis_2026-12-18.*` ayrıntıyı içerir.

Güncel develop'un temiz kopyasında kökten `python -m pytest -q`: Linux/Python
3.12.16 üzerinde 723 test ve 116 alt test geçti. Bu çalışma kod değiştirmedi;
sonuçları ve raporları güncelledi. Native Windows tam koşusu ekip cevabıyla
kapanacaktır. Kalan işler `work_status_2026-12-18.json` dosyasında kayıtlıdır.
