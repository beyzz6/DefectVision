# DefectVision

### Comparative PCB Defect Detection Using Classical Image Processing and YOLO

**Görüntü İşleme — BLM4142 | 2026–2027**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green)
![YOLO](https://img.shields.io/badge/YOLO-11n-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Interface-red)

## Proje Hakkında

DefectVision, baskılı devre kartlarında (PCB) meydana gelen üretim kusurlarının klasik görüntü işleme ve derin öğrenme yöntemleriyle tespit edilmesini amaçlayan bir görüntü işleme projesidir.

Proje kapsamında farklı kusur tespit yöntemleri geliştirilmiş; yöntemler tespit başarısı, işlem süresi ve görüntü değişimlerine karşı dayanıklılık açısından karşılaştırılmıştır.

## Projenin Amaçları

- PCB üzerindeki kusurların otomatik olarak tespit edilmesi.
- Klasik görüntü işleme yöntemlerinin geliştirilmesi.
- YOLO tabanlı nesne tespit modelinin eğitilmesi.
- Yöntemlerin ortak değerlendirme metrikleriyle karşılaştırılması.
- Parametre optimizasyonu ve hata analizlerinin gerçekleştirilmesi.
- Sonuçların etkileşimli bir kullanıcı arayüzünde sunulması.

## Proje Ekibi ve Görev Dağılımı

| Ekip Üyesi | Sorumluluk Alanı |
|---|---|
| Zeynep Işıl Pelit | Veri seti hazırlama ve ortak değerlendirme sistemi |
| Beyza Ayan | Klasik görüntü işleme ve algoritma optimizasyonu |
| Nisanur Gören | YOLO tabanlı kusur tespiti ve model eğitimi |
| Elif Nur Aydın | Dayanıklılık analizi ve kullanıcı arayüzü |

### Zeynep Işıl Pelit — Veri Hazırlama ve Değerlendirme

- DeepPCB veri setinin hazırlanması ve doğrulanması.
- Eğitim, doğrulama ve test kümelerinin oluşturulması.
- Kusur etiketlerinin ortak formata dönüştürülmesi.
- YOLO veri formatının hazırlanması.
- IoU tabanlı ortak değerlendirme sisteminin geliştirilmesi.
- Precision, Recall ve F1 metriklerinin hesaplanması.
- Veri bütünlüğü ve veri sızıntısı risklerinin incelenmesi.

### Beyza Ayan — Klasik Görüntü İşleme

- K1, K2 ve K3 kusur tespit yöntemlerinin geliştirilmesi.
- Gri seviyeye dönüştürme, fark alma ve eşikleme işlemleri.
- Gaussian filtreleme ve morfolojik işlemlerin uygulanması.
- Bağlı bileşen analizi ve bounding box oluşturulması.
- Toleranslı fark alma ve geometrik filtreleme.
- Advanced V3 ve V5 yöntemlerinin geliştirilmesi.
- Parametre optimizasyonu ve ablation deneyleri.
- Klasik yöntemlerin performans ve işlem süresi analizleri.
- Algoritma testleri ve metodolojik denetimler.

### Nisanur Gören — Derin Öğrenme ve YOLO

- YOLO11n tabanlı kusur tespit modelinin geliştirilmesi.
- Model eğitim ve doğrulama süreçlerinin yürütülmesi.
- Model parametrelerinin ve güven eşiklerinin değerlendirilmesi.
- PCB kusurlarının konum ve sınıf bazında tespit edilmesi.
- Model performansının analiz edilmesi.
- CPU çıkarım süresi ve hata analizlerinin gerçekleştirilmesi.
- Model çıktılarının ortak değerlendirme sistemine entegrasyonu.

### Elif Nur Aydın — Robustness ve Kullanıcı Arayüzü

- Görüntü değişimlerine karşı dayanıklılık deneylerinin hazırlanması.
- Parlaklık ve konum değişimlerinin yöntemler üzerindeki etkisinin incelenmesi.
- ROI tabanlı değerlendirme süreçleri.
- Streamlit tabanlı kullanıcı arayüzünün geliştirilmesi.
- Kusur tespit sonuçlarının görselleştirilmesi.
- Yöntemlerin performans ve işlem süresi karşılaştırmalarının arayüze aktarılması.

## Veri Seti

Projenin ana veri seti DeepPCB'dir. Veri seti sağlam referans görüntüleri ve incelenen PCB görüntülerinden oluşmaktadır.

| Özellik | Değer |
|---|---|
| Toplam görüntü çifti | 1.500 |
| Görüntü boyutu | 640 × 640 |
| Eğitim kümesi | 800 |
| Doğrulama kümesi | 200 |
| Test kümesi | 500 |
| Kusur kategorisi | 6 |

### Kusur Kategorileri

| Kategori | Açıklama |
|---|---|
| Open | Açık devre |
| Short | Kısa devre |
| Mousebite | Kenar aşınması |
| Spur | İstenmeyen çıkıntı |
| Copper | Fazladan bakır |
| Pin-hole | İğne deliği |

Veri seti: [DeepPCB Dataset](https://github.com/tangsanli5201/DeepPCB)

## Geliştirilen Yöntemler

### Klasik Görüntü İşleme

Klasik yöntemlerde sağlam referans görüntüsü ile incelenen PCB görüntüsü karşılaştırılarak kusurlu bölgeler belirlenmektedir.

| Yöntem | Temel Yaklaşım |
|---|---|
| K1 | Fark alma, eşikleme ve bağlı bileşen analizi |
| K2 | Gaussian filtreleme destekli kusur tespiti |
| K3 | Morfolojik işlemler destekli kusur tespiti |
| Advanced V3 | Toleranslı fark alma, çift eşikleme ve geometrik filtreleme |
| Advanced V5 | V3 üzerine bileşen yoğunluğu filtrelemesi |

Klasik yöntemler kusurların konumlarını belirlemekte olup kusur sınıfı tahmini yapmamaktadır.

### Derin Öğrenme — YOLO11n

YOLO11n modeli, PCB görüntülerindeki kusurların konumlarını ve sınıflarını otomatik olarak belirlemek amacıyla kullanılmıştır.

Model çıktıları klasik yöntemlerle ortak bir IoU tabanlı değerlendirme protokolü üzerinden karşılaştırılmıştır.

## Sistem İş Akışı

```mermaid
flowchart TD
    A[DeepPCB Veri Seti] --> B[Veri Hazırlama]
    B --> C[Klasik Görüntü İşleme]
    B --> D[YOLO11n]
    C --> E[K1 / K2 / K3]
    C --> F[Advanced V3 / V5]
    D --> G[Kusur Tahminleri]
    E --> G
    F --> G
    G --> H[Ortak Değerlendirme]
    H --> I[Performans Analizi]
    H --> J[CPU ve Robustness Analizi]
    I --> K[Streamlit Arayüzü]
    J --> K
```

## Deneysel Sonuçlar

DeepPCB test kümesinde IoU ≥ 0,50 koşuluyla gerçekleştirilen sınıftan bağımsız konum tespiti değerlendirmesi:

| Yöntem | Precision | Recall | F1 | Ortalama CPU |
|---|---:|---:|---:|---:|
| K1 Optimize | %89,92 | %51,69 | %65,64 | 3,98 ms |
| K2 Optimize | %82,36 | %33,76 | %47,89 | 2,26 ms |
| K3 Optimize | %55,60 | %47,74 | %51,37 | 2,28 ms |
| Advanced V3 | %72,83 | %76,59 | %74,67 | 4,20 ms |
| Advanced V5 | %87,06 | %76,08 | %81,20 | 4,22 ms |
| YOLO11n | %93,69 | %94,04 | %93,87 | 104,46 ms |

YOLO11n, DeepPCB değerlendirmesinde en yüksek F1 değerini elde etmiştir. Advanced V5 ise klasik yöntemler arasında en yüksek F1 değerine ulaşmıştır.

Ölçülen CPU çıkarım koşullarında Advanced V5, YOLO11n'e göre yaklaşık 24,8 kat daha kısa işlem süresine sahiptir. Bu karşılaştırma uçtan uca uygulama süresini kapsamamaktadır.

## Optimizasyon ve Ablation Analizi

Klasik yöntemlerin geliştirilmesi kapsamında farklı eşik değerleri, alan sınırları, geometrik filtreler ve bileşen yoğunlukları incelenmiştir.

Advanced V5 üzerinde gerçekleştirilen ablation deneyleriyle algoritma bileşenlerinin doğrulama performansına etkileri değerlendirilmiştir.

## Kullanıcı Arayüzü

Streamlit tabanlı arayüz üzerinden kusur tespit sonuçları, yöntem karşılaştırmaları, performans metrikleri ve işlem süresi analizleri görselleştirilmektedir.

## Kullanılan Teknolojiler

| Teknoloji | Kullanım Alanı |
|---|---|
| Python | Ana geliştirme dili |
| OpenCV | Görüntü işleme |
| NumPy | Sayısal işlemler |
| Pandas | Veri ve sonuç analizi |
| Ultralytics YOLO | Nesne tespiti |
| PyTorch | Derin öğrenme |
| Streamlit | Kullanıcı arayüzü |
| Matplotlib | Görselleştirme |
| Pytest | Yazılım testleri |
| Git & GitHub | Sürüm kontrolü ve ekip çalışması |

## Kurulum ve Çalıştırma

```bash
git clone https://github.com/beyzz6/DefectVision.git
cd DefectVision
python -m venv .venv
```

Windows — Git Bash:

```bash
source .venv/Scripts/activate
```

Bağımlılıkların kurulması:

```bash
pip install -r requirements/core.txt
pip install -r requirements/ui.txt
pip install -r requirements/yolo.txt
```

Arayüzün başlatılması:

```bash
python -m streamlit run app/main.py
```

Tarayıcı üzerinden `http://localhost:8501` adresine erişilebilir.

Veri seti ve eğitilmiş model dosyalarının ilgili proje dizinlerinde bulunması gerekmektedir.

## Deneysel Sınırlılıklar

DeepPCB veri bölümleri arasında ortak PCB grupları bulunmaktadır. Birebir görüntü tekrarları tespit edilmemiş olmakla birlikte grup örtüşmesi ve yakın görüntü benzerliği, değerlendirme açısından dikkate alınması gereken sınırlılıklardır.

Geliştirme sürecinde test kümesi birden fazla kez değerlendirildiğinden sonuçlar tamamen bağımsız nihai test performansı olarak yorumlanmamalıdır.

HRIPCB üzerinde gerçekleştirilen ek genelleme deneyinde YOLO11n %0 F1 elde etmiştir. Bu bulgu, farklı görüntü dağılımlarına genelleme konusundaki sınırlılığı göstermektedir. Tek başına veri sızıntısı veya ezberleme kanıtı değildir.

## Sonuç

DefectVision kapsamında klasik görüntü işleme ve derin öğrenme yaklaşımları ortak bir problem üzerinde karşılaştırılmıştır.

Elde edilen sonuçlar, yöntem seçiminin yalnızca tespit başarısına değil, hesaplama maliyetine ve görüntü koşullarına da bağlı olduğunu göstermektedir.

## Kaynaklar

- [DeepPCB Dataset](https://github.com/tangsanli5201/DeepPCB)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Ultralytics Documentation](https://docs.ultralytics.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

DefectVision — Görüntü İşleme Dersi Grup Projesi, 2026–2027.
