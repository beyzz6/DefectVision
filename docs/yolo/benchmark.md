# YOLO11n CPU süre ölçümü

Windows PowerShell ve Python 3.12 kullanın. ZIP SHA256 değerini teslim mesajındaki değerle karşılaştırın. Güvenilir kaynaktan gelmeyen model dosyalarını açmayın. Arşivi yeni, boş bir dizine çıkarın. Aşağıdaki komutları paketin kökünde, package.json dosyasının yanında çalıştırın.

## Kurulum ve kontrol

~~~powershell
$ErrorActionPreference = 'Stop'
py -3.12 -m venv .venv
if ($LASTEXITCODE) { throw 'Python kurulumu başarısız' }
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements/torch.txt
if ($LASTEXITCODE) { throw 'CPU bağımlılıkları kurulamadı' }
& $python -m pip install -r requirements/core.txt -r requirements/yolo.txt
if ($LASTEXITCODE) { throw 'Bağımlılıklar kurulamadı' }
& $python -m pip check
if ($LASTEXITCODE) { throw 'Bağımlılık uyumsuzluğu' }
& $python -B -m src.yolo.package_benchmark verify --root .
if ($LASTEXITCODE) { throw 'Paket doğrulanamadı' }
& $python -B -m src.yolo.benchmark --check-threads
if ($LASTEXITCODE) { throw 'Thread kontrolü başarısız' }
~~~

Kurulum için paket depolarına erişim gerekir. Doğrulama ağırlık yüklemez. Dosya özetlerini kontrol eder ve kayıtlı validation tahminlerini yeniden puanlar. Kaynak metadata içindeki eski mutlak yollar yalnızca geçmiş kaydıdır. Model ve karar dosyaları paket içindeki göreli konumlarından okunur. Dosyaları bir editörde yeniden kaydetmeyin.

## Girdi teslimi

Ölçüm için aynı bilgisayarda kullanılacak üç harici girdi gerekir.

- Dondurulmuş tam sürümün orijinal manifest.csv dosyası.
- Mevcut YOLO dışa aktarım sözleşmesine uyan tam paket dizini. export_audit.json içinde dataset=full, status=frozen, manifest_sha256, id_map_sha256 ve split_counts.test gerekir. data.yaml, id_map.csv ve images altındaki split dizinleri mevcut doğrulayıcıdan geçmelidir. Görüntüler ID eşlemesindeki stem ile bulunur. Ham görüntü dizini doğrudan kullanılamaz.
- Ortak benchmark_ids.txt ve bu dosya için teslim edenin bildirdiği SHA256. UTF-8, isteğe bağlı BOM, satır başına bir benzersiz test sample_id. Sıra korunur. Boş satır veya çevreleyen boşluk kabul edilmez. Beklenen hash'i dosyayı yeniden kaydederek üretmeyin.

ID listesi dışarıda seed 42 ile seçilir. Program örnek seçmez ve seçimin hangi yöntemle yapıldığını dosyadan kanıtlayamaz. Resmî teslim farklı yapıdaysa ölçümü başlatmayın.

## Resmî ölçüm

Yalnızca veri ve cihaz teslimi onaylandıktan sonra çalıştırın. Diğer yöntemlerle aynı güç profili ve cihazı kullanın. Arka plandaki ağır işleri kapatın. Yolları tırnak işareti eklemeden girin.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
$manifest = Read-Host 'Orijinal manifest.csv tam yolu'
$dataRoot = Read-Host 'Tam YOLO paket dizini'
$ids = Read-Host 'Ortak benchmark_ids.txt tam yolu'
$sha = Read-Host 'Teslim edilen ID listesi SHA256'
& $python -B -m src.yolo.benchmark --real --package . --manifest $manifest --data-root $dataRoot --sample-ids $ids --ids-sha256 $sha --experiment-id yolo11n_clean_cpu_001
if ($LASTEXITCODE) { throw 'Ölçüm tamamlanamadı' }
Get-Content .\artifacts\yolo\benchmark\real\yolo11n_clean_cpu_001\run_meta.json -Raw
~~~

Mevcut deney korunur. Yeni bir koşu için yeni deney kimliği kullanın. measurements.csv ve run_meta.json dosyalarını birlikte teslim edin. Yalnız complete=true, is_mock=false ve 90 geçerli ölçüm içeren koşular karşılaştırılabilir.

## Ölçüm kapsamı

CPU, tek thread, batch 1, clean. Önce toplam beş ısınma çağrısı yapılır. Ardından 30 görüntü aynı sırayla üç tur işlenir. perf_counter_ns ile yalnızca bellekteki tek görüntünün detect çağrısı ölçülür. Görüntü ön işleme, model, NMS, kutu dönüşümü ve doğrulama dahildir. Model yükleme, disk okuma, decode, ısınma, dosya yazımı ve puanlama hariçtir.

Özet 90 çağrının dağılımına dayanır. Standart sapma popülasyon tanımıyla, P95 sıralı değerler arasında doğrusal interpolasyonla hesaplanır. FPS, 1000 / ortalama milisaniyedir. Hatalar sıfır süreye çevrilmez. Thread değerleri ayrı süreçte, ısınma sonrasında ve ölçüm sonunda denetlenir. Ortam değişkenleri tek başına tüm sistem thread'lerinin sayısını göstermez.
