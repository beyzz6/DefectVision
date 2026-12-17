# YOLO validation tesliminin bağımsız kontrolü — 17 Aralık 2026

Işıl'ın kişisel PRD §3.D kapsamındaki kontrolüdür. Nisanur'un gönderdiği
`Nisanur_YOLO_Validation.zip` özgün baytları korunarak içeri alındı; mevcut
ortak evaluator ile dört aday yeniden değerlendirildi. Çıkarım/eğitim yapılmadı.

Her aday aynı 200 val ID'si ve 1.185 GT kutusunu kapsıyor. Hata kayıtları boş;
metadata sayıları, manifest/GT ve dört teslimin config/tahmin/metadata hash'leri
eşleşti. Confidence dışındaki yöntem ayarları aynı; NMS IoU=0.5, max_det=300.
Per-image toplamları summary ile, TP+FN değerleri GT ile, sınıf toplamları
GT sınıf dağılımıyla eşleşiyor. Kaynak manifest ve GT değiştirilmedi.

| Confidence | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.15 | 1129 | 371 | 56 | 75.27% | 95.27% | 84.10% |
| 0.25 | 1115 | 227 | 70 | 83.08% | 94.09% | 88.25% |
| 0.35 | 1102 | 157 | 83 | 87.53% | 93.00% | 90.18% |
| 0.50 | 1073 | 92 | 112 | 92.10% | 90.55% | 91.32% |

Tablo **IoU ≥0.50** içindir. Nisanur'un seçim kaydındaki confidence=0.50,
TP/FP/FN üzerinden kesin F1 oranlarıyla karşılaştırıldığında en yüksek değeri
veriyor. Karar ve CSV'deki dört adayın sayıları/oranları yeniden hesaplamayla
eşleşti. Bu kontrol Nisanur'un seçimini doğrular; model/parametre seçimini
onun adına değiştirmez. Ek **IoU >0.33** sonuçları eşlik eden CSV'dedir.

## Kaynak ve sınırlar

- ZIP SHA256: `aff8db1a0e46aba6dd5b1aa32b9ecbc36eaf76fb87330462707a515aad03e0e3`
- Teslim manifest SHA256: `0a8a79621c4dbf230ea5bde29a07348bc679bb3c9df5a014a7cf2de8137c8e80`
- Teslim GT SHA256: `df7ba5e7cd8f44fcd19bbfe65733def061f5759ecdfe3680c20f9e21447129fe`
- Metadata üzerinde aynı bildirilen model SHA256: `7ebc5ac651821f48301a53a67fee6da1a65c49f11738dd593dd43fef8955242a`

Bu manifest/GT, 800 train + 200 val teslimidir; ana 1.500 örneklik kaynak
manifest/GT hash'leriyle karıştırılmaz. Yalnız 200 val kaydı skorlandı.
ZIP'te model ağırlıkları ve kaynak görüntüler yoktur; bunların baytları
bağımsız doğrulanmadı. Model kimliği batch/karar metadata'sında tutarlıdır
(`model_verification=batch_metadata_only`). Sınıflı mAP bu teslimde yeniden
hesaplanmadı. Zamanlar detect-only olup ortak CPU benchmark sonucu değildir.
Test verisine erişilmedi ve test değerlendirmesi yapılmadı.

Kod: `src/evaluation/run_batch.py`, `src/evaluation/preflight.py`.
Tekrar çalıştırma: `docs/evaluation_setup.md` içindeki YOLO validation bölümü;
aynı özgün girdilerle yeni experiment ID/çıktı dizini kullanılmalı.
