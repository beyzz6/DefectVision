# DefectVision

BLM4142 Görüntü İşleme — Baskılı devre kartlarında klasik görüntü işleme ve YOLO tabanlı kusur tespit yöntemlerinin karşılaştırmalı performans analizi.

## Durum

Başlangıç planı ve klasör iskeleti (PRD v1.2). Algoritmalar, eğitim ve gerçek test sonuçları henüz tamamlanmamıştır. Öğretim üyesinin özgün çalışma, dış destek ve hazır model/kütüphane kuralları önceliklidir; ekip kendi kodunu ve akademik raporunu hazırlar.

## Ekip ve PRD

Önce [Ortak PRD v1.2](docs/prd/00_Ortak_PRD.md), ardından kendi kişisel PRD'nizi okuyun.

| Üye | Sorumluluk | Kişisel PRD | Dal |
|---|---|---|---|
| Zeynep Işıl Pelit | Veri, YOLO etiket dönüşümü, ortak değerlendirici | [PRD](docs/prd/01_Zeynep_Isil_Pelit_PRD.md) | `feature/01-data-evaluation` |
| Beyza Ayan | K1/K2/K3 tek klasik akış | [PRD](docs/prd/02_Beyza_Ayan_PRD.md) | `feature/02-classical-vision` |
| Nisanur Gören | YOLO11n eğitimi, çıkarım, sınıflı değerlendirme | [PRD](docs/prd/03_Nisanur_Goren_PRD.md) | `feature/03-yolo-detection` |
| Elif Nur Aydın | Dayanıklılık, sonuç grafikleri, dosya tabanlı UI | [PRD](docs/prd/04_Elif_Nur_Aydin_PRD.md) | `feature/04-robustness-ui` |

## Başlangıç

```bash
git clone https://github.com/beyzz6/DefectVision.git
cd DefectVision
git fetch origin
git switch develop
```

Kendi feature dalınıza geçin (örnek: `git switch feature/02-classical-vision`). Kendi modülünüzde çalışın ve PR'ı `develop` dalına açın. `main` nihai teslim dalıdır. Başlangıçta klasörler boş; gerçek kod ve bağımlılık pinleri ekip tarafından hazırlanıp doğrulanacaktır.

## Veri ve deneyler

[DeepPCB](https://github.com/tangsanli5201/DeepPCB) — araştırma amaçlı kullanım koşullarına uyun. [Orijinal makale](https://arxiv.org/abs/1902.06197). Ham veri, etiket arşivi, ağırlıklar ve büyük deney çıktıları Git'e eklenmez. `data/`, `models/`, `artifacts/` yerel/izinli ortak depoda tutulur. Yalnız izinli küçük sayısal sonuç özetleri `reports/results/` altında paylaşılır. Mock çıktılar gerçek sonuçlardan ayrılır.

Teslim: 18 Aralık 2026. 17 Aralık tampon gündür. Ayrıntılı veri ve değerlendirme protokolü ortak PRD'dedir.
