# DeepPCB veri denetimi ve export

Komutları DefectVision kökünden çalıştırın. Python 3.12.10 ortamındaki NumPy
ve OpenCV sürümleri `requirements/core.txt` altında kayıtlıdır. Denetim mevcut
`data/raw/PCBData`, `data/raw/DeepPCB.zip` ve `artifacts/data/source.json` dosyalarını
kullanır. ZIP, geliştirme/test listeleri, görüntüler ve etiketler karşılaştırılır.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/data -v
.\.venv\Scripts\python.exe -B -m src.data.prepare --draft
.\.venv\Scripts\python.exe -B -m src.data.export_yolo --pilot
.\.venv\Scripts\python.exe -B -m src.data.export_yolo --draft
```

`audit.json` ve `audit_summary.csv`, sayılan kutuları PRD’deki makale sayılarıyla
karşılaştırır ve kutu genişliği, yüksekliği, alanı ile alan bantlarını özetler.
Küçük bant 1024 px² altı, orta bant 1024–9216 px² arası (üst sınır hariç),
büyük bant 9216 px² ve üstüdür. Makaledeki sayılar karşılaştırma içindir.

`pilot_manifest.csv` ve `pilot_gt.jsonl`, 12 geliştirme çiftini içerir. Her
sınıftan iki hedef kutu seçilir. `pilot_review_images/` içindeki her PNG referans,
incelenen görüntü, ham GT ve YOLO satırından geri çevrilen GT’yi gösterir. Kutu
köşeleri PRD v1.2’deki yarı açık xyxy kuralını kullanır. Her PNG’deki hedef kutu
daha kalın çizilir. Kontrol edenler çift uyumunu, kusur/kutu örtüşmesini ve
şüpheli kenarları gözlem alanına kendi bulgularıyla kaydeder.

`pilot_review_template.csv` dosyasından iki inceleme dosyası hazırlanır.
Işıl `artifacts/data/pilot_review.csv`, Beyza `artifacts/classic/pilot_review.csv`
dosyasını doldurur. Her 12 ID için `pair_ok` ve `gt_overlay_ok` alanlarına
`true`, `needs_review` alanına `false` yalnızca gerçekten doğrulanmış kayıtlar
için yazılır. Açık bir bulgu varsa gözlem kaydedilir ve denetim beklemede kalır.

`artifacts/data/candidate/` ve `data/processed/yolo_candidate/` ön inceleme
çıktılarıdır. `data/processed/yolo_pilot/` yalnızca geliştirme örneklerinden
üretilir ve test dizini içermez. PRD kabul kapısı gerçek eğitimden önce
iki görsel incelemenin tamamlanmasını gerektirir.

İki inceleme geçtikten sonra dondurulmuş manifest ve tam YOLO export üretilir.

```powershell
.\.venv\Scripts\python.exe -B -m src.data.prepare
.\.venv\Scripts\python.exe -B -m src.data.export_yolo
```

Tam paketin `data.yaml` dosyasında train/val/test dizinleri vardır. Eğitim
ve ayar seçimi sırasında yalnız train/val kullanılır. YAML, farklı bir konuma
taşındığında da içerideki dizinleri göreli gösterir. Çağıran süreç YAML dosyasını
mutlak yolu ile seçebilir. `export_audit.json` görüntü ve etiket eşlemesini,
bölüm sayılarını, satırların round-trip hatasını ve görsel kapının durumunu
belgeler. Farklı içeriğe sahip mevcut bir paket için yeni bir çıktı yolu kullanın.

Pilot ve tam export yerel araştırma çıktılarıdır. Ham görüntüler, etiketler
ve artefaktlar Git dışında tutulur.
