# DeepPCB üzerinde YOLO11n ile kusur tespiti

Nisanur Gören · Teknik sonuç kaydı · Temiz test, ROI dayanıklılığı ve ortak CPU ölçümü

**500 test görüntüsünde 3.140 kusurun 2.953’ü konumsal olarak bulundu.** Bu eşleşmelerin 2.910’unda sınıf da doğruydu. Sabit çalışma noktasında en çok kaçırma short sınıfında, en çok eşleşmeyen tahmin pin-hole sınıfında görüldü. Bu belge ekip raporunda kullanılabilecek ölçümleri, yorum sınırlarını ve kaynakları toplar.

## 1. Amaç ve kapsam

Amaç, incelenen PCB görüntüsünde kusurların yerini ve türünü tahmin etmektir. Ortak değerlendirme kutuların yerini, Ultralytics ise sınıfı da dikkate alan başarıyı ölçer. Tek bir dondurulmuş model için temiz test, eşleştirilmiş ROI deneyi ve ortak cihaz ölçümü ayrı değerlendirilir.

## 2. Model tercihi

YOLO11n tek görüntüden kutu, sınıf ve güven skoru üretebilir. Küçük model seçimi ortak CPU ortamında ölçülebilecek bir aday sunar. Alternatif model boyutları arasında deneysel üstünlük veya hız avantajı iddiası yoktur.

## 3. Transfer öğrenme

Colab oturumunda önceden eğitilmiş `yolo11n.pt` ağırlıklarıyla başlatılan algılayıcı, DeepPCB’nin altı sınıfına ait etiketli görüntülerle 30 epoch eğitildi. Eğitim doğrudan Ultralytics ile yürütüldü ve sonra projeye aktarıldı. Nihai değerlendirme bu koşunun `best.pt` dosyasını kullandı. Başlangıç ağırlığının hash’i Colab beyanıdır, yerel kopyası doğrulanamadı. Geçmiş onay alanı `unconfirmed` olarak korunur.

## 4. Veri

Dondurulmuş DeepPCB dağılımı 800 eğitim, 200 doğrulama ve 500 test görüntüsünden oluşur. Altı sınıf sırasıyla open, short, mousebite, spur, copper ve pin-hole. Doğrulamada 1.185, testte 3.140 gerçek kutu (GT) vardır. Testte tam manifest kullanıldığı için eğitim ve doğrulama tesliminin manifest hash’i farklıdır. [Veri teslimi](../../../docs/test_data_delivery.md)

## 5. Eğitim ortamı ve parametreler

`yolo11n_full_001` koşusu Colab Tesla T4 üzerinde Python 3.13.18, PyTorch 2.14.1+cu130 ve Ultralytics 8.3.202 ile yürütüldü. Girdi 640 × 640, batch 8, seed 42, optimizer auto ve workers 2. Temiz değerlendirmede cihaz CPU, NMS IoU 0,50 ve görüntü başına üst sınır 300 tahmindir. [Yöntem ayarları](../../../configs/yolo.json)

## 6. Eğitim seyri

Eğitim CSV’sinin ilk ve son satırları aşağıdadır. Kayıp sütunlarında sıra kutu, sınıflandırma ve DFL şeklindedir. mAP değerleri ham orandır.

| Epoch | Eğitim kayıpları | Doğrulama kayıpları | mAP50 | mAP50–95 |
|---:|---|---|---:|---:|
| 1 | 2,14112 / 3,78302 / 1,43889 | 1,35652 / 3,32117 / 1,11673 | 0,27998 | 0,17635 |
| 30 | 0,74384 / 0,46284 / 0,89523 | 0,82598 / 0,65127 / 0,97843 | 0,92696 | 0,70803 |

Kayıplar iki uç nokta arasında azaldı. Ara epoch’larda dalgalanma görüldü. CSV’de en yüksek doğrulama mAP50–95 değeri 30. epoch’tadır. Checkpoint’in kesin epoch alanı boş olduğundan bu gözlemle ağırlığa epoch atanmamıştır. Ayrı doğrulama koşusundaki mAP aşağıda ayrıca verilmiştir.

## 7. Doğrulama adayları

Sınıftan bağımsız IoU ≥ 0,50. Oranlar yüzde olarak gösterilmiştir. [Bağımsız ölçümler](../data_evaluation/yolo_validation_2026-12-17.csv)

| Confidence | TP | FP | FN | Kesinlik % | Duyarlılık % | Mikro F1 % |
|---:|---:|---:|---:|---:|---:|---:|
| 0,15 | 1129 | 371 | 56 | 75,27 | 95,27 | 84,10 |
| 0,25 | 1115 | 227 | 70 | 83,08 | 94,09 | 88,25 |
| 0,35 | 1102 | 157 | 83 | 87,53 | 93,00 | 90,18 |
| 0,50 | 1073 | 92 | 112 | 92,10 | 90,55 | 91,32 |

## 8. Dondurulmuş karar

`yolo11n_val_sweep_001` en yüksek mikro F1’i seçer. Eşitlikte daha yüksek duyarlılık, ardından daha az FP tercih edilir. 0,35’ten 0,50’ye geçişte 65 FP azalırken 29 FN eklendi. Seçilen **0,50** doğrulama ve testte aynıdır. Testte eşik aranmadı. NMS eşiği tahminlerin kendi aralarındaki bastırma işlemine aittir.

## 9. Resmî temiz test

**Ortak sınıftan bağımsız protokol.** Bir GT ile bir tahmin konumsal olarak eşleştiğinde sınıfları farklı olsa da TP sayılır. Toplam kutular üzerinden kesinlik TP/(TP+FP), duyarlılık TP/(TP+FN), mikro F1 ise 2TP/(2TP+FP+FN) olarak hesaplanır. Son sütun yalnızca eşleşen kutuların ortalama IoU değeridir.

| Bölüm ve IoU | Tahmin | TP | FP | FN | Kesinlik % | Duyarlılık % | Mikro F1 % | IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Doğrulama ≥ 0,50 | 1165 | 1073 | 92 | 112 | 92,1030 | 90,5485 | 91,3191 | 0,85321 |
| Test ≥ 0,50 | 3152 | 2953 | 199 | 187 | 93,6865 | 94,0446 | 93,8652 | 0,87523 |
| Doğrulama > 0,33 | 1165 | 1079 | 86 | 106 | 92,6180 | 91,0549 | 91,8298 | 0,85093 |
| Test > 0,33 | 3152 | 2967 | 185 | 173 | 94,1307 | 94,4904 | 94,3102 | 0,87311 |

**Ultralytics sınıflı protokol.** AP, güven skorları boyunca kesinlik ve duyarlılık eğrisini özetler. mAP50–95, 0,50 ile 0,95 arasındaki 0,05 adımlı IoU eşiklerini kapsar. Validator başlangıç confidence değeri 0,001’dir. P/R için IoU 0,50’de yumuşatılmış ortalama F1 eğrisinin tepe noktası raporlanır. Bu noktalar çalışma eşiğini değiştirmez.

| Bölüm | mAP50 % | mAP50–95 % | P % | R % | P/R confidence |
|---|---:|---:|---:|---:|---:|
| Doğrulama | 93,0255 | 70,6020 | 92,0894 | 86,7877 | 0,604605 |
| Test | 96,2015 | 75,3795 | 94,1422 | 92,1480 | 0,542543 |

## 10. Doğrulama ve test farkları

Testte ana mikro F1 **2,5461 yüzde puan**, mAP50 **3,1760 puan**, mAP50–95 **4,7775 puan** daha yüksektir. Bölümlerin örnek sayıları ve boyut dağılımları farklıdır. Tek bir ayrımdaki bu fark aşırı öğrenmeyi dışlamaz. [Ham oranlar ve test eksi doğrulama farkları](yolo11n_val_test_comparison.csv)

## 11. Sınıf başarısı

[Test AP ve P/R tablosu](yolo11n_test_per_class.csv) Ultralytics ölçümüdür. P/R confidence 0,542543’tür.

| Sınıf | GT | AP50 % | AP50–95 % | P % | R % |
|---|---:|---:|---:|---:|---:|
| open | 659 | 96,28 | 66,78 | 93,66 | 91,96 |
| short | 478 | 91,14 | 63,39 | 91,78 | 81,77 |
| mousebite | 586 | 96,63 | 72,77 | 96,37 | 93,69 |
| spur | 483 | 96,74 | 73,13 | 97,42 | 90,06 |
| copper | 464 | 98,26 | 90,11 | 96,58 | 97,33 |
| pin-hole | 470 | 98,16 | 86,10 | 89,05 | 98,09 |

AP50–95 en yüksek copper, en düşük short sınıfındadır. open için AP50 ile AP50–95 arasında yaklaşık 29,50 puan bulunur. Daha sıkı konum ölçütlerinde başarı düşmektedir.

## 12. Sınıf karışıklıkları

Ana ortak protokoldeki 2.953 TP’nin 2.910’unda sınıf doğru, 43’ünde farklıdır. En sık yönler open → mousebite (13), mousebite → pin-hole (5) ve spur → short (4). Bu sayılar `tables/events.csv` üzerinden gelir.

Sunumdaki Ultralytics matrisi ise `tables/classified.json` kaydındaki **confidence 0,25 ve IoU 0,45** ile üretilmiştir. Satırlar tahmin, sütunlar GT’dir. Örneğin open → mousebite hücresinde 20 kayıt bulunur. Bu matrisin toplamları ortak protokoldeki 43 uyuşmazlıkla birleştirilemez.

## 13. Yanlış pozitifler ve kaçırmalar

[Hata tablosu](yolo11n_test_error_analysis.csv) ortak IoU ≥ 0,50 ve confidence 0,50 kullanır. TP, FN ve uyuşmazlıklar GT sınıfına göre, FP ise tahmin sınıfına göre gruplanır. Uyuşmazlık TP’nin alt kümesidir.

| Sınıf | TP | FN | Uyuşmazlık | FP |
|---|---:|---:|---:|---:|
| open | 617 | 42 | 17 | 49 |
| short | 408 | 70 | 4 | 25 |
| mousebite | 557 | 29 | 9 | 10 |
| spur | 448 | 35 | 8 | 8 |
| copper | 455 | 9 | 2 | 22 |
| pin-hole | 468 | 2 | 3 | 85 |
| Toplam | 2953 | 187 | 43 | 199 |

187 kaçırmanın 70’i short sınıfındadır. pin-hole için yalnız iki GT kaçırılmış olsa da 199 FP’nin 85’i pin-hole tahminidir. Bu iki hata türü ayrı incelenmelidir. Kayıtlar tek başına hataların fiziksel nedenini açıklamaz.

## 14. Boyut analizi

GT kutu alanının doğrulama kümesindeki doğrusal P33 ve P67 sınırları testte aynen kullanıldı. Ortak IoU ≥ 0,50 ve confidence 0,50 geçerlidir. [Boyut tablosu](yolo11n_test_size_analysis.csv)

| Alan A (px²) | GT | TP | FN | Duyarlılık % |
|---|---:|---:|---:|---:|
| Küçük, A ≤ 1202,88 | 1635 | 1553 | 82 | 94,98 |
| Orta, 1202,88 < A ≤ 1751,40 | 980 | 910 | 70 | 92,86 |
| Büyük, A > 1751,40 | 525 | 490 | 35 | 93,33 |

En fazla kaçırma küçük gruptadır. Bu grup GT’lerin yarısından fazlasını içerir. Oransal olarak en düşük duyarlılık orta gruptadır.

## 15. Sunum örnekleri

Testin `tables/examples_index.csv` kaydından seçilen odak kutuları aşağıdadır. Eşleşmeyen kutuda IoU tanımlanmaz. Sunum paketinde her görselin `_detail.png` yakın planı da vardır.

| sample_id | Olay | GT → tahmin | IoU | Görsel |
|---|---|---|---:|---|
| group92000/92000111 | Doğru | pin-hole → pin-hole | 0,9117 | correct_15.png |
| group20085/20085311 | Kaçırma | short → — | — | fn_06.png |
| group50600/50600055 | FP | — → open | — | fp_07.png |
| group12300/12300243 | Karışıklık | pin-hole → mousebite | 0,9429 | confusion_02.png |
| group20085/20085319 | Küçük, kaçırma | mousebite → — | — | small_10.png |
| group20085/20085320 | Küçük, doğru | pin-hole → pin-hole | 0,9194 | small_12.png |

## 16. ROI dayanıklılığı

Amaç, konum ve parlaklık değiştiğinde aynı kusurların ne ölçüde bulunabildiğini incelemektir. [Protokol](../../../configs/robustness.json) seed 42 ile seçilen **aynı 50 resmî test görüntüsünü** ve koşul başına 300 gerçek kutuyu kullanır. Karşılaştırmanın referansı bu 50 görüntünün dönüşümsüz hâli olan clean_subset’tir. Bölüm 9’daki 500 görüntülük temiz test ayrı bir ölçümdür.

YOLO tam görüntüde confidence 0,50 ile tahmin üretti. Elif, değerlendirmeden önce tahmin kutularını [8, 8, 632, 632] sınırlarına sahip ortak ilgi bölgesine (ROI) göre düzenledi. clean_subset, shift3 ve brightness80 sırasıyla 2, 3 ve 2 kutuda sınır düzeltmesi gerektirdi. Kutu çıkarılmadı. shift3 görüntüyü 3 piksel sağa ve 3 piksel aşağı kaydırır. brightness80 parlaklık değerlerini 0,80 katsayısıyla ölçekler.

### Ana sonuçlar · sınıftan bağımsız IoU ≥ 0,50

| Koşul | Tahmin | TP | FP | FN | Kesinlik % | Duyarlılık % | Mikro F1 % | F1 farkı (yüzde puan) | Ortalama eşleşme IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean_subset | 299 | 287 | 12 | 13 | 95,9866 | 95,6667 | 95,8264 | 0,0000 | 0,87508 |
| shift3 | 297 | 284 | 13 | 16 | 95,6229 | 94,6667 | 95,1424 | −0,6840 | 0,87925 |
| brightness80 | 300 | 287 | 13 | 13 | 95,6667 | 95,6667 | 95,6667 | −0,1597 | 0,87687 |

Kaydırmada temiz alt kümeye göre üç ek kaçırma ve bir ek yanlış pozitif görüldü. Parlaklık azaltıldığında TP ve FN toplamları aynı kaldı, FP bir arttı. Toplamların aynı olması tek tek aynı kutuların eşleştiğini göstermez. Bu gözlemler yalnızca seçilen örnekler ve iki dönüşüm düzeyi için geçerlidir.

Ek **IoU > 0,33** protokolünde mikro F1 sırasıyla %96,1603, %96,1474 ve %96,0000 oldu. Aynı protokolün temiz alt kümesine göre farklar −0,0129 ve −0,1603 yüzde puandır. [CSV](yolo11n_robustness_comparison.csv) oranları 0–1 aralığında, `f1_delta_pp` değerlerini yüzde puan olarak saklar. [JSON](yolo11n_robustness_results_001.json) kaynak hashlerini ve ROI sayaçlarını içerir.

Elif’in `DefectVision_robustness_results_v1.zip` paketinin SHA256 değeri
`05367c8af215c5ea3adca5d93cfc93955ef3f3c9c3ed68bdf3208682aa58857a`.
Yerel tahminler teslim ZIP’iyle ve ROI öncesi hashlerle eşleşti. İşlenmiş tahminlerin hashleri hem ROI istatistikleri hem evaluator kayıtlarıyla tutarlıydı. Ortak evaluator, arşivdeki işlenmiş tahminlerle iki protokolün görüntü, sınıf ve özet tablolarını tekrar doğruladı. Yerel tahmin kaydında `complete=true`, Elif’in değerlendirmesinde `status=complete` bulunur. Her iki aşama gerçek veri kullanır ve hata sayısı sıfırdır. Model kimliği kayıtlar üzerinden denetlendi. Görüntü dönüşümleri ve ROI kırpması yeniden çalıştırılmadı.

### Bağımsız ROI doğrulaması

Işıl’ın [teslim kontrolü](../data_evaluation/robustness_delivery_check_2026-12-18.md) tam görüntü tahminlerini kapsar. Sonraki [ROI denetiminde](../data_evaluation/robustness_result_check_2026-12-18.json) Elif’in arşiv hash’i ve 62 içerik kaydı doğrulandı. YOLO için üç koşuldaki kırpma ve silme sayıları, iki eşikteki altı satırın kutu sayıları, kesinlik, duyarlılık, mikro F1 ve ortalama eşleşme IoU değerleri [bağımsız tabloyla](../data_evaluation/robustness_result_check_2026-12-18.csv) eşleşti. Ek eşikte TP / FP / FN sırasıyla clean_subset için 288 / 11 / 12, shift3 için 287 / 10 / 13 ve brightness80 için 288 / 12 / 12 oldu.

## 17. Bağımsız temiz test doğrulaması

Işıl’ın [ortak evaluator sonuçları](../data_evaluation/yolo_clean_test_check_2026-12-18.csv) bölüm 9’daki iki test satırını doğruladı. Aynı 500 görüntüde 3.140 GT ve 3.152 tahmin üzerinden IoU ≥ 0,50 için 2.953 TP, 199 FP, 187 FN ve 0,938652256834075 mikro F1 elde edildi. IoU > 0,33 için 2.967 TP, 185 FP, 173 FN ve 0,9431023521932613 mikro F1 bulundu. Daha gevşek eşikte 14 ek eşleşme var. Çalışma eşiği sabit kaldı.

[Altı sınıfın](../data_evaluation/yolo_clean_test_per_class_2026-12-18.csv) GT, TP, FN ve duyarlılık değerleri bölüm 13’ün kaynak tablosuyla eşleşti. [Hata inceleme kimlikleri](../data_evaluation/yolo_clean_test_error_ids_2026-12-18.csv) ve [denetim kaydı](../data_evaluation/yolo_clean_test_check_2026-12-18.json) tutarlı. Teslim ZIP’i, dokuz iç dosya, manifest, GT, model, yöntem ayarı ve tahmin SHA256 kayıtları eşleşti. Bu kontrol konumsal ölçümleri kapsar. Sınıflı AP değerleri arşivdeki Ultralytics koşusundan gelir.

## 18. Ortak cihaz CPU benchmark

Beyza aynı Intel Core i5-12500H, 16 GB RAM cihazında 1 iş parçacığı ve batch 1 kullandı. Beş ısınma çağrısından sonra [30 benzersiz test ID’sini](../data_evaluation/benchmark_test_ids.txt) aynı sırada üç kez işledi. Yöntem başına 90 geçerli çağrı var. Ön işleme, tespit ve son işleme süreye dahil. Görüntü okuma, model yükleme ve ısınma hariç.

| Yöntem | Ortalama ms | Medyan ms | 1000 / ortalama ms |
|---|---:|---:|---:|
| K1 | 5,260318 | 5,167900 | 190,1026 |
| K2 | 6,030631 | 5,992700 | 165,8201 |
| K3-Closing | 6,109630 | 5,700800 | 163,6760 |
| YOLO11n | 104,456909 | 103,432950 | 9,5733 |

Işıl ham süreleri ve metadata kayıtlarını [bağımsız denetledi](../data_evaluation/yolo_cpu_check_2026-12-18.json). Yerel ortamda ham `measurements.csv` bulunmadığı için [CPU özeti](yolo11n_cpu_results_001.json) bu denetimden ve [ortak CSV’den](../data_evaluation/cpu_comparison_2026-12-18.csv) aktarıldı. YOLO p95 değeri 117,78211 ms. Son sütun gecikmeden türetilen teorik FPS’yi gösterir. Uçtan uca video hızı ölçülmedi. Temiz testte kaydedilen 47,3903466 ms ortalama çıkarım süresi ve ROI süreleri ayrı koşulara aittir.

## 19. Hesaplama maliyeti ve tespit başarısı

[Ortak CPU ölçümünde](../data_evaluation/cpu_comparison_2026-12-18.md) YOLO11n çağrısı ortalamada K3-Closing süresinin 17,0971 katını aldı. Klasik yöntem referans ve test çiftini, YOLO tek test görüntüsünü işler. [500 görüntülük temiz testte](../data_evaluation/final_clean_test_comparison_2026-12-18.csv) IoU ≥ 0,50 için K3-Closing 182 TP, 77.247 FP ve 2.958 FN ile %0,4518 mikro F1 elde etti. YOLO’nun %93,8652 mikro F1’i bu cihazda daha yüksek çağrı maliyetiyle birlikte değerlendirilmelidir. Süre ve başarı farklı örnek kapsamlarında ölçüldü. Bu karşılaştırmayla yeni parametre seçilmedi.

## 20. Deney sınırlamaları

Görsel örnekler açıklama için seçildi. Hata sıklığını tüm test kayıtları verir. Tek veri ayrımı ve iki dönüşüm düzeyi üretim ortamındaki değişkenliği temsil etmeyebilir. Ortak cihaz bilgisi Beyza’nın beyanına dayanır. İşletim sistemi YOLO kaydından, güç profili klasik yöntem kaydından gelir. Taşınabilir paket indeksinin hash’i beyan edildi, paket kodu bağımsız olarak yeniden doğrulanmadı.

## 21. Teknik teslim durumu

Temiz test, ROI ve CPU deney kayıtları tamamlandı. [Son değerlendirme](../data_evaluation/final_evaluation_check_2026-12-18.md), [ortak klasik hata analizi](../data_evaluation/final_joint_error_analysis_2026-12-18.md), [Işıl’ın raporu](../data_evaluation/isil_report.md) ve [durum kaydı](../data_evaluation/work_status_2026-12-18.json) bu kapsamı belgeler. Temiz test kaydındaki `cpu_benchmark_verified=false` o denetimin kapsamını gösterir. CPU doğrulaması daha sonra ayrı kaydedildi. Geçmiş eğitim metadata’sı korunmuştur.

Ek Windows kontrolünde temiz `origin/develop` (`e83210b`) üzerinde Python 3.12.10 ile 723 test ve 116 alt test geçti. `pip check` bağımlılık sorunu bulmadı. Sunum ek paketi `artifacts/yolo/delivery/yolo11n_presentation_addendum_001.zip` yalnız ROI ve CPU grafiklerini ve açıklamalarını içerir.

## 22. Tekrarlanabilirlik

CPU özetini ekip denetimi ve mevcut temiz test özetiyle yeni dizine aktarmak için aşağıdaki komut kullanılır. Kaynak metin hashleri LF satır sonlarıyla hesaplanır. Windows çalışma kopyasındaki CRLF baytları farklı bir hash verir. Ham ölçüm ve metadata hashleri Işıl’ın kaydından taşınır.

~~~powershell
.\.venv\Scripts\python.exe -m src.yolo.final_results --cpu --output artifacts/yolo/cpu_check_001
~~~

ROI sonuçlarını ve 300 DPI grafiği ayrı, yeni bir hedefte doğrulamak için aşağıdaki komutu kullanın. Teslim grafiği `artifacts/yolo/delivery/yolo11n_robustness_001.png` dosyasındadır.

~~~powershell
.\.venv\Scripts\python.exe -m src.yolo.final_results --roi-archive "$HOME\Documents\DefectVision_robustness_results_v1.zip" --output artifacts/yolo/roi_check_001 --chart artifacts/yolo/roi_check_001/roi.png
~~~

[Doğrulama özeti](yolo11n_val_results_001.json) · [Test özeti ve SHA256 kayıtları](yolo11n_test_results_001.json) · [Deney hazırlığı](../../../docs/yolo/reproducibility.md) · [Ölçüm yöntemi](../../../docs/yolo/results.md) · [Teslim koşulları](../../../docs/final_evaluation_handoff.md)

Depo kökünde arşivler mevcutken aşağıdaki komut [dışa aktarım yardımcısıyla](../../../src/yolo/final_results.py) yeni dizine beş sayısal dosya yazar. Kayıtlı tahminlerle ortak eşleşmeyi tekrarlar, sınıflı metrikleri arşivden okur ve sınıf ortalamalarını denetler. Model çalıştırmaz.

~~~powershell
.\.venv\Scripts\python.exe -m src.yolo.final_results --output artifacts/yolo/final_export_check_001
~~~

Kaynaklar `artifacts/yolo/real/evaluation/` altında `yolo11n_val_eval_001` ve `yolo11n_test_001` koşularıdır. Sonuç dizinleri `artifacts/yolo/results/val/yolo11n_val_results_001/` ve `artifacts/yolo/results/test/yolo11n_test_results_001/` altındadır. Her iki dizinde `output_manifest.json` dosya bütünlüğünü kaydeder. Sunum paketi `artifacts/yolo/delivery/yolo11n_presentation_assets_001.zip` konumundadır.
