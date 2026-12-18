# Klasik modül kabul kaydı · 18 Aralık 2026

Kaynak tabanı feea9adb60ab3d4024247d6c88857757d0c74172. Aşağıda C, `artifacts/classic/` dizinini, E ise `reports/results/data_evaluation/` dizinini gösterir. Yalın özet adları bu dosyayla aynı dizindedir. Durumlar yerel teknik kanıtı belirtir. Dosyanın varlığı ekip onayı veya zamanında teslim kanıtı değildir.

| Kişisel / ortak PRD | Durum | Denetim ve kanıt |
|---|---|---|
| 1, 2 / 1–5 | tamamlandı | `src/classical/{detector,run,benchmark}.py`, `configs/classic.json`, `tests/classical/`, `run_sources.csv`. Referanslı CPU çıkarımı, sınıfsız yarı açık kutular, gerçek ve mock dizinleri ayrı. |
| 3A / 5–6 | tamamlandı | `tests/classical/test_detector.py` ve C/mock/synthetic-comparison-v1/summary.csv. Gri/BGR, boyut, mutlak fark, katı eşik, alan, bileşen, kenar kutusu ve boş çift. |
| 3B / 6 | tamamlandı | Tek detect, kontrol değişkenleri sabit. Gauss ve açma/kapama davranışı, ince sinyal ve birleşme testleri. `validation_comparison.csv`. |
| 3C / 6–7, 9.1 | tamamlandı | `validation_k1.csv`, `config_freeze.json`, `docs/validation_decision.md`. Aynı 200 ID, 9+3 koşu. K1 15/10, ardından en yüksek ana F1 ile K3-Closing. |
| 3D / 5, 7 | tamamlandı | `clean_test.csv`, `cpu.csv`, `cpu_environment_supplement.json`. Her yöntemde aynı 500 ID, 30×3 zaman kaydı. Detector blob dondurma kaydıyla aynı. |
| 3D, 5.1 / 9.1 | tamamlandı | `error_review.csv` ve C/final_test_evidence/{sources.csv,stages/stage_index.csv}. 2 TP, 1 FP, 1 FN. E/classical_clean_test_error_ids_2026-12-18.csv ve E/classical_clean_test_diagnostics_2026-12-18.json görüntü sayımları ve TP IoU değerleriyle uyumlu. FP ve FN kutu bağlamı görsel incelemeden gelir. |
| 3D / 8 | tamamlandı | `robustness.csv`, C/robustness_2c9c2feb_posix_v1/K3-Closing-ROI.json. Aynı 50 ID, her koşuda 300 GT. Tüm tahminler ROI içinde. Alt küme tam teste eklenmez. |
| 4 / 5–6 | tamamlandı | `tests/classical/test_detector.py`, `test_classical_run.py`, `test_benchmark.py`. 83 unittest geçti. Aynı çift, kopuk/fazla hat, geçersiz girdi, null alanlar, deterministik çıktı, ROI ve ara maskeler, hata kaydı ve mock ayrımı denetlendi. |
| 4 / ek araç | eksik | Bu sanal ortamda pytest yok. İkinci test çalıştırıcısı denenmedi. |
| 5 / 5, 9 | tamamlandı | `delivery_checks.csv`, C/real ve C/benchmark/real. Altı yerel pakette CRC ve üye baytları doğrulandı. Pilot dışında SHA256 değerleri E altındaki teslim kayıtlarıyla da eşleşti. |
| 5.1 / 9.1 kapı 1–2 | tamamlandı | C/pilot_review.csv beş zorunlu alan ve 12 benzersiz ID içerir. C/pilot_predictions.jsonl, K1 train ve val tahminlerinin sıralı bayt birleşimidir. Aynı 12 ID. Eski pilot ZIP değişmedi. |
| 5.1 / 9.1 kapı 1–2 | tamamlandı | E/work_status_2026-12-18.json completed kaydında 12 çiftlik ortak pilot kapandı ve kaynak etiketler korundu. AI destekli pilot notlarındaki 00041172, 20085197 ve 13000046 işaretleri tarihsel gözlemlerdir. |
| 5.1 / 9.1 kapı 3–4 | tamamlandı | Aday bazında summary, per_image ve per_class_recall kayıtları iki kontrol arşivinde var. Işıl, Beyza’nın AI destekli yorumlarıyla iki TP, bir FP ve bir FN için [ortak hata analizini](../data_evaluation/final_joint_error_analysis_2026-12-18.md) tamamladı (e83210b). Bağımsız insan incelemesi iddia edilmiyor. |
| 5 / 7 | tamamlandı | E/cpu_comparison_2026-12-18.md ve aynı adlı CSV ile E/work_status_2026-12-18.json ortak CPU kontrolünü doğruluyor. Işıl 270 klasik ve 90 YOLO11n ölçümünün kayıtlarını denetledi. Fiziksel ölçüm tekrarlanmadı. |
| 6 / 10 | tamamlandı | 13–16 Aralık planındaki teknik çıktılar yukarıdaki pilot, validation, test, CPU, dayanıklılık ve C/final_figures kayıtlarıyla eşleşiyor. Gerçek karar ve değerlendirme belgeleri 17–18 Aralık tarihlidir. |
| 5–6 / 9–12 | doğrulama bekliyor | Drive teslimi, karşılıklı PR incelemesi, kişisel anlatım, akademik rapor, sunum ve demo ekip tarafından tamamlanır. |
| Ortak 3–4, 7–9, 12 | kapsam dışı | Veri ayrımı ve GT düzenleme, ortak evaluator, YOLO, dönüşüm üretimi, ortak grafik ve UI sahiplerine aittir. |

## Dosya ve indeks denetimi

C/real/<experiment_id>/stages/stage_index.csv deney köküne göre sample_id,stage,path içerir. Altı pilotta 156, üç dayanıklılık koşusunda 45 PNG var. Seçili aşamalar ayrıca PRD §5 yolunda C/<experiment_id>/stages/ altında bayt kopyalarıyla bulunur. İlk validation ve temiz test indeksleri başlıkla sınırlıdır. Üç test ID'sinin sonradan alınmış 15 tanısal PNG'si C/clean-test-K3-closing-v1/stages/ altında ayrıca indekslendi. Özgün koşulara ekleme yapılmadı. K1 ve K2 cleaned üretmez.

## Tabloları yeniden oluşturma

1. E/k1_validation_2026-12-17.csv satırlarını aynı adlı JSON ranking ile ana eşikte kontrol edin. E/classical_followup_2026-12-18.json comparison ve secondary kayıtlarını deney kimliğiyle birleştirin. K1'in iki satırını ilk tablodan alın. Ana sonuçları config_freeze.json validation ile karşılaştırın.
2. İki eşik için deney kimliği ve IoU üzerinden Işıl'ın kontrol ZIP'lerinde evaluations/<experiment_id>-isil-eval/summary.csv kaydını eşleyin. mean_matched_iou dahil ölçümleri buradan alın. Arşiv SHA256 değerleri aşağıdadır.
   - DefectVision_K1_validation_check.zip `f0f045c7b585d27b78050aa2368a3ccaf7e51cac24a42ad10f024ec1643c62e1`
   - DefectVision_Classical_validation_check.zip `d3f7f14903f6efcdd059cf42092769f4e6a327819a1b4c18c8ed0cece8d1ac5e`
3. E/final_clean_test_comparison_2026-12-18.csv içinde K1/K2/K3, E/robustness_result_check_2026-12-18.csv içinde K3 satırlarını alın. K3 kapamadır. Her iki eşik ayrı satırdır. Mikro oranlar 0–1, ana grafikler ×100. TP sıfırsa ortalama IoU boş kalır.
4. E/classical_cpu_check_2026-12-18.csv ve JSON değerlerini measurements.csv ile karşılaştırın. FPS için 1000'i yuvarlanmamış ortalama ms değerine bölün. Grafikler 01–02 validation, 03–04 temiz test, 05–06 CPU özetlerini kullanır.
