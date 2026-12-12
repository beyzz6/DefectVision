# DefectVision — Kişisel PRD 03 | Nisanur Gören
**Rol:** YOLO11n transfer öğrenme, sınıflı değerlendirme ve CPU çıkarım | **Dal:** `feature/03-yolo-detection` | **Aktif efor:** 12–15 saat; GPU bekleme süresi ayrı

`00_Ortak_PRD.md` v1.2 §2–7 tek doğruluk kaynağıdır. Akademik teslim metni değildir. Önceden eğitilmiş ağırlık/kütüphane kullanımının öğretim üyesi tarafından kabulü ilk koşul; hazır PCB projesi veya PCB ağırlığı kopyalanmaz.

## 1. Amaç ve sınır
Tek küçük genel nesne tespit modelini, DeepPCB'nin sadece incelenen görüntülerini kullanarak Colab GPU üzerinde eğit. Altı sınıflı kutu/güven skorlarını ve ortak sınıftan bağımsız değerlendirme çıktısını üret. Yerel CPU çıkarımı mümkün olsun. Işıl ham veriyi doğrular ve tek YOLO export'unu üretir. Nisanur paketi kabul kontrolünden geçirir; etiket dönüştürücü veya ikinci ham parser yazmaz. Ortak evaluator, klasik yöntem ve UI kodu bu role ait değildir.

## 2. Dosya sahipliği
| Modül/dosya | Girdi | Çıktı |
|---|---|---|
| Işıl'ın `data/processed/yolo/` paketi (salt okunur girdi) | data.yaml, images/labels, id_map, audit | eğitim öncesi kabul kontrolü; hata Işıl'a bildirilir |
| `notebooks/yolo_train.ipynb`, `configs/yolo.json` | train/val YOLO export, genel COCO ağırlığı | eğitim, checkpoint, config, logs |
| `src/yolo/inference.py` | model, test image, config | ortak kutu adaptörü |
| `src/yolo/run.py` | manifest, model/config | ortak JSONL, errors, süre |
| `tests/yolo/`, `requirements/yolo.txt` | fixture ve ortam | paket kabul/adapter testleri, pinler |
| `artifacts/yolo/` | eğitim/val/test | model_meta.json, metrics, results.csv, confusion matrix, PR grafikleri |

## 3. Sıralı görevler
**A. Ortam ve bağımsız smoke (2–3 saat).** Colab'da GPU olup olmadığını ve öğretim üyesi onayını kontrol et. Python/torch/CUDA/Ultralytics sürümlerini kaydet; önerilen pin Ultralytics 8.3.202, resmi YOLO11n COCO v8.3.0 ağırlığı. Paket birlikte denenmemiştir; mevcut Colab torch ile uyumluluk smoke testi yap; gerekirse çalışan sürümü ekipçe kaydet, eğitim ve çıkarımda aynı Ultralytics sürümünü kullan. Ağırlık hash'i ve kaynağını kaydet. Tek küçük model, 640, başlangıç batch 8. Işıl'ın gerçek verisi gelmeden elle hazırlanmış küçük YOLO etiketiyle model yükleme ve 8–16 örnekli smoke iş akışını hazırla; dönüştürücü yazma. GPU yoksa CPU'da kısa sentetik export/inference testi (gerçek model başarısı değildir).

**B. Paket kabulü (1–2 saat).** Işıl'ın küçük ve tam YOLO paketlerini kullan. data.yaml altı sınıf sırası, image/label eşleşmesi, split sayıları ve id_map/export_audit kaydını kontrol et; birkaç overlay örneği ve eğitim smoke ile okunabilirliği doğrula. Dönüşüm hatasını Işıl'a bildir, kendin ikinci export yazma. Test klasörü yalnız nihai değerlendirme içindir. Pilot smoke ağırlığını ana eğitime aktarma; ana eğitime genel COCO ağırlığından başla. Kalan süreyi sınıf bazlı hata analizi ve kendi tahmin adaptörünün kontrollerine ayır.

**C. Eğitim (3–4 saat aktif efor; bekleme ayrı).** Genel ön eğitimden 1–2 epoch küçük smoke; tam train/val üzerinde ilk 3 epoch süre ölçümü. Hedef toplam 30 epoch, 10–50 aralığı gerçek sürece ve val başarısına göre; sırf epoch sayısı için tekrar tekrar eğitim yapma. Seed 42, imgsz 640, batch 8 (OOM→4), augmentation ayarları kaydedilir. Aşırı perspective/scale ile küçük kusurları kaybetme. Model ve threshold testten seçilmez; best val mAP50-95 ve val ortak F1 için confidence adayları §6. `last.pt`, `best.pt`, cfg ve results.csv kalıcı Drive klasörüne kopyalanır; kesintide last checkpoint resume, yeni run ayrı kayıt. Model metadata §5, gerçek elapsed, GPU modeli, epoch ve hash. Eğitim bitişi veya yüksek başarı garantisi yok.

**D. Yerel çıkarım ve test (3–4 saat).** Model bir kez yüklenir; CPU tahmininde kutular orijinal koordinata dönüştürülür. Class_id 0–5, score [0,1], doğru renk/shape ve NMS/threshold val'de dondurulmuş. Ağırlık yoksa `model_unavailable`; klasik UI çalışabilir. Nihai temiz testte her resmî ID için JSONL (boş [] geçerli, eksik satır hata), Işıl ortak evaluator ile ölçer. Ultralytics standard validator ile altı sınıf mAP50, mAP50-95, sınıf bazlı P/R ve confusion matrix; düşük conf AP ve seçili operating threshold ayrı kaydedilir. CPU hız ölçümü §7 Elif/Beyza ile aynı cihaz. Eğitim ve doğrulama kayıp grafiği, gerçek başarısız örnekleri kendi rapor kısmına al.

**E. Sınıf bazlı hata analizi (2 saat).** Altı sınıf için kaçırılan ve karışan kusur örneklerini, küçük kutu etkisini, sınıf bazlı metrikleri ve gerçek örnek görsellerini kaydet. Ortak F1 hesaplamasını yeniden yazma. Sınıflı değerlendirme ile ortak sınıftan bağımsız değerlendirmeyi ayır.

## 4. Kabul kriterleri ve testler
- Manifest sayıları ile export sayıları aynı, test ID'leri train/val'de yok; görüntü-label stem eşleşmesi, altı sınıf ve normalize aralık doğru.
- Işıl'ın round-trip ve görsel kontrol kaydı mevcut; paket kabulünde sınıf sırası, sınır ve görüntü/etiket uyumu kontrol edilir. YOLO eğitim smoke log'unda veri/label hatası yok veya açıkça düzeltilmiş.
- Kendi gerçek transfer eğitiminin config/seed/log/checkpoint/sha256 kaydı var; kullanılan final ağırlık kendi run'ından. Başkasının PCB ağırlığı yok.
- Çıkarım CPU'da en az bir gerçek görüntüde; boş tahmin ve eksik ağırlık ayrı ele alınır. Her tahmin şemaya uyar, gerçek dosya mock ile karışmaz.
- Val'de seçilen confidence ve model testte değişmez; test mAP ve ortak F1 ayrı etiketlenir. Çıktılar ve hata kaydı tamamlanmış.

## 5. Bağımlılıklar ve paralel ilerleme
Işıl'dan küçük YOLO paketi (13 Aralık ilk yarı), tam paket ve audit (14 Aralık başı). Gelmeden elle hazırlanmış sentetik YOLO örneği, Colab GPU kontrolü ve model yükleme smoke'u yap. Ekipçe hazırlanan mock örneği gerçek eğitimin yerine geçmez. Beyza'nın yöntemine veya Işıl–Beyza klasik val kararına bağımlı değilsin. Işıl temiz ortak veriyi dondurduğunda eğitime başla; pilot klasik değerlendirme çıktısını bekleme. Elif'e 14 Aralık kayıtlı örnek prediction ve model durum bilgisi, 15 Aralık test JSONL + model meta; Elif dönüşmüş manifesti sağladığında kendi batch adaptörünle dayanıklılık tahminlerini üret; Işıl'a val/test JSONL ve config. Ağırlıklar Drive'dan izinli erişimle aktarılır, hash doğrulanır. Kendi adaptör hatalarını kendin düzelt, kaynak etiket/dönüşüm hatasını Işıl'a bildir; shared evaluator'ı kopyalama.

## 6. Dört gün ve risk
| Gün | Çıktı |
|---|---|
| 13 Aralık | GPU/izin kontrolü, environment/weights pin, küçük paket kabulü, smoke |
| 14 Aralık | tam paket kabulü, ilk kısa/full eğitim ölçümü, ana eğitim/checkpoint |
| 15 Aralık | best seçimi, CPU çıkarım, temiz test ve sınıflı metrik |
| 16 Aralık | eğitim/val grafikleri, sınıf bazlı hata analizi, dayanıklılık tahminleri, model meta ve rapor bölümü |

Colab GPU erişimi garanti değil. Erken kontrol et; GPU yoksa ekip/öğretim üyesiyle izinli alternatif görüş, hiçbir zaman hazır PCB modelini kendi eğitim sonucu gibi gösterme. CPU kısa eğitim yalnız gerçekçi süre varsa ve gerçekten çalıştırılmışsa raporlanabilir. Eğitimi yetiştiremezsen klasik bölüm, veri ve evaluator bağımsız çalışır; YOLO durumunu dürüstçe bildir. Zaman azsa epoch azalt, modeli büyütme, görselleştirmeyi sadeleştir. Rapor katkısı: transfer öğrenme, model gerekçesi, Işıl'ın sağladığı veri paketinin eğitimde kullanımı, config/sürüm/epoch/GPU, gerçek mAP sınıflı çıktılar, başarısız örnek ve kısıtlar. Eğitim süresi ve başarı değerleri ancak ölçüldüğünde yazılır.
