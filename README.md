# DefectVision

DefectVision, DeepPCB kartlarında kusur konumlarını beş klasik yöntem ve YOLO11n ile karşılaştırır. Streamlit arayüzü kayıtlı tahminleri, işlem aşamalarını ve ölçümleri gösterir. Klasik yöntemler sağlam referans ile incelenen kartı birlikte, YOLO11n yalnız incelenen kartı kullanır.

## Demoyu çalıştırma

`DefectVision_demo_v2.zip` dosyasını boş bir klasöre çıkarın. PowerShell’i `app` ve `requirements` klasörlerinin bulunduğu dizinde açın. Python 3.12 (64 bit) kullanın. Proje verileri Git dışında tutulduğu için tek başına bir Git kopyası demo için yeterli değildir.

Windows x64 için çevrimdışı kurulum ve başlatma komutları aşağıdadır. Bilgisayarda Python başlatıcısı yoksa ilk komutta `py -3.12` yerine Python 3.12’yi çalıştıran `python` komutunu kullanın.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --find-links wheels --require-hashes -r requirements/windows-py312.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B scripts/verify_streamlit_demo.py --pages
.\.venv\Scripts\python.exe -B -m streamlit run app/main.py --server.address 127.0.0.1 --server.port 8501
```

[Arayüzü açın](http://127.0.0.1:8501). Sonraki açılışlarda son komut yeterlidir. Durdurmak için `Ctrl+C` kullanın. Port doluysa son komutta ve tarayıcıda 8502 gibi boş bir port seçin.

Diğer işletim sistemlerinde Python 3.12 ile internet üzerinden kurulum yapılabilir. Paketle verilen çevrimdışı dosyalar Windows x64 içindir.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements/ui.txt
.venv/bin/python -B scripts/verify_streamlit_demo.py --pages
.venv/bin/python -B -m streamlit run app/main.py --server.address 127.0.0.1 --server.port 8501
```

Uygulama yolları proje kökünden çözer. `app/optimized_data.py` ve `app/team_results.py` yöntemleri dosyalarla eşleştirir. Kişisel Windows profili oluşturmak veya `app.configure_ui` çalıştırmak gerekmez. Paket içindeki `demo_profile.json` dosya eşlemesini, `SHA256SUMS.txt` bütünlük değerlerini listeler. Arşivdeki özgün koşu kayıtlarında görülen geçmiş veri kökleri dosya açmak için kullanılmaz.

Sunum sırasında tarayıcıdan bağımsız erişim için ZIP içindeki `figures/` dizininde test, CPU, dayanıklılık ve kararlılık grafiklerinin SVG kopyaları bulunur. Etkileşimli grafikler doğrudan CSV ve JSON kayıtlarını okur.

## Ekranlar ve değerlendirme kapsamı

| Ekran | Gösterilen kayıt |
|---|---|
| Genel bakış, Performans, Hata analizi | 500 resmî test çifti, 3.140 GT kutusu. Ana ölçüt sınıftan bağımsız, bire bir eşleşmeyle mikro F1 ve IoU ≥ 0,50. Genel bakışta IoU > 0,33 ek inceleme için seçilebilir. |
| PCB inceleme, Klasik yöntemler | Referans, incelenen kart, gerçek kutular ve seçili deneyin tahminleri. ● işaretli üç örnekte klasik işlem aşamaları kayıtlıdır. |
| YOLO analizi | Sınıflı mAP, kusur türüne ve boyutuna göre ölçümler. Konum eşleşmesi sınıfın doğru tahmin edildiğini göstermez. |
| Performans · CPU | 30 ortak örnek, 5 ısınma, 3 tekrar, tek iş parçacığı. YOLO11n önceki bir oturumda ölçüldü. |
| Dayanıklılık | Aynı 50 çiftin temiz, kaydırılmış ve parlaklığı azaltılmış görünümleri. Her koşulda 300 GT ve aynı ROI kullanıldı. |
| Advanced V5 kararlılığı | 1.000 geliştirme çifti, yedi PCB grubu, beş bölüm. Duyarlılık ve ablasyon sonuçları bu kapsama aittir. |
| Canlı kusur tespiti | Kullanıcı bir çift yükleyip düğmeye bastığında seçili klasik yöntem çalışır. Kayıtlı sonuçlar korunur. YOLO ağırlığı gerekmez. |

## Nihai sonuçlar

IEEE raporunun II–VI numaralı tabloları ve [klasik yöntemlerin kayıt eşlemesi](docs/classical/README.md) esas alınır. Tablodaki yüzdeler 500 çiftin **konum** ölçümleridir. CPU sütunu ayrı ölçüme aittir.

| Yöntem | Kesinlik (%) | Duyarlılık (%) | F1 (%) | CPU ortalaması (ms/örnek) |
|---|---:|---:|---:|---:|
| K1 | 89,92 | 51,69 | 65,64 | 1,992 |
| K2 | 82,36 | 33,76 | 47,89 | 2,467 |
| K3 | 55,60 | 47,74 | 51,37 | 2,119 |
| Advanced V3 | 72,83 | 76,59 | 74,67 | 3,747 |
| Advanced V5 | 87,06 | 76,08 | 81,20 | 4,217 |
| YOLO11n | 93,69 | 94,04 | 93,87 | 104,457 |

Klasik yöntemlerin son ölçümleri daha önce değerlendirilmiş test listesi üzerindeki ek sonuçlardır. Geliştirme analizleri yeni bir bağımsız test sağlamaz. İşlem sürelerini yorumlarken ölçüm zamanı ve girdi sayısı farkını dikkate alın.

## Kaynaklar ve ekip

- Zeynep Işıl Pelit veri hazırlama ve ortak değerlendirmeden, Beyza Ayan klasik yöntemlerden, Nisanur Gören YOLO11n’den, Elif Nur Aydın dayanıklılık deneyleri ve arayüzden sorumludur. Proje sözleşmeleri kaynak depoda `docs/prd/` altındadır.
- [DeepPCB veri kaynağı](https://github.com/tangsanli5201/DeepPCB) ve [özgün çalışma](https://arxiv.org/abs/1902.06197). Araştırma amaçlı kullanım koşullarını gözetin. Görüntü içeren paketi ekip içinde paylaşın. Ham veriyi, ağırlıkları ve büyük deney çıktılarını Git'e eklemeyin.
