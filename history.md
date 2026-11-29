# Proje Geçmişi ve Kararlar

Bu dosya ekipte alınan kararları ve gerekçelerini tutar. Kod yazmadan önce oku. Bir kararı değiştirirsen buraya yeni bir madde ekle (eskisini silme, "değişti → madde N" diye işaretle).

**Kurallar**
- Kod yorumları ve docstring'ler İngilizce.
- Mantık `src/` altında fonksiyon olarak yazılır. Notebook'lar ince kalır: `src` fonksiyonlarını çağırır, çıktıları gösterir ve markdown ile açıklar.
- Sızıntı kuralı: **tek satıra bakan** işlem (satır silme, `?` → `Unknown`, ICD-9 gruplama) split'ten önce yapılabilir. **Birçok satırdan bir şey hesaplayan** işlem (ortalama, ölçek, kategori frekansı, eşik) yalnızca train'e fit edilir.
- Test seti yalnızca en sonda, bir kez kullanılır. Eşik ve hiperparametre seçimi val'de yapılır.

**Çalıştırma**
```bash
pip install -r requirements.txt
python -m src.split      # adım 1: yükle, temizle, böl ve her adımdaki sayıları yazdır
python -m src.model      # adım 2: modeli eğit, eşiği val'de seç, test'i bir kez skorla
python -m src.fairness   # adım 3: kaydedilen test tahminleri üzerinde grup metrikleri ve farklar
```
`notebooks/03_fairness.ipynb`: adım 3 tabloları ve figürleri (önce `src.model` çalışmış olmalı; notebook 02 de aynı dosyayı üretir).
Notebook'lar: `notebooks/01_data_split.ipynb` (adım 1: her filtreden sonra kalan satır/hasta, hasta başına yatış, split ve sızıntı kontrolü, grup boyutları), `notebooks/02_baseline_model.ipynb` (adım 2 çıktıları ve grafikleri).
- `notebooks/progress_check.ipynb`: progress check teslimi (29 Kasım). Adım 1–3'ü ham veriden baştan çalıştırır (baseline, ilk fairness sonuçları), model card taslağını `docs/model_card.md`'den gösterir, açık sorunları ve planı listeler. Yeni hesap yok, yalnızca `src` fonksiyonlarını çağırır. En üstteki "Open in Colab" bağlantısı `main` dalındaki dosyayı açar.
- Her notebook'un ilk kod hücresi **kurulum hücresi**dir. Yerelde (Jupyter `notebooks/` içinde açılır) yalnızca `src`'yi import edilebilir yapar. Colab'da public repoyu `main` dalından klonlar, `requirements.txt`'yi kurar ve `notebooks/` klasörüne geçer. Böylece `..` ve `../figures` gibi göreli yollar iki ortamda da aynı çalışır. Yeni notebook'lar aynı hücreyle başlamalı.
- Colab `main`'i klonladığı için bir dalda henüz merge edilmemiş değişiklikler Colab'da görünmez.

Veri (`data/diabetic_data.csv`) yoksa `data.load_raw()` UCI'den otomatik indirir. `data/` git'e girmez.

---

## Adım 1: Veri, temizlik, split (28 Kasım 2026, tamamlandı)

Kod: `src/data.py`, `src/split.py`

1. **Veri:** UCI Diabetes 130-US Hospitals (id 296), ham `diabetic_data.csv`.
   - pandas varsayılan olarak `"None"` metnini NaN okur. Oysa `max_glu_serum` ve `A1Cresult` sütunlarında `"None"` "test yapılmadı" anlamına gelir. Bu yüzden `keep_default_na=False, na_values=["?"]` ile okunuyor.
2. **Satır filtreleri** (bir satır = bir yatış/encounter; bir hasta birden çok kez yatmış olabilir):

   | Adım | Yatış | Hasta |
   |---|---|---|
   | 0. ham dosya | 101.766 | 71.518 |
   | 1. ölüm/hospice taburcuları çıkar (`discharge_disposition_id` ∈ {11, 13, 14, 19, 20, 21}) | 99.343 | 69.990 |
   | 2. `gender == Unknown/Invalid` çıkar | 99.340 | 69.987 |

   Ölüm veya hospice ile taburcu olan hasta geri dönemez, etiketi anlamsız olur.
3. **Hedef:** `readmitted == "<30"` → 1, `">30"` ve `"NO"` → 0. Pozitif oran **%11,39**.
4. **Sütunlar:**
   - Çıkarılanlar: `weight` (%97 boş), `examide` ve `citoglipton` (tek değerli).
   - `race`, `payer_code` ve `medical_specialty` sütunlarındaki `?` değerleri `"Unknown"` yapıldı. Irkı bilinmeyenler ayrı bir audit grubu olarak kalıyor.
   - `admission_type_id`, `discharge_disposition_id` ve `admission_source_id` sayı gibi görünüyor ama kategorik. String'e çevrildi.
   - `diag_1/2/3` sütunlarındaki ICD-9 kodları Strack et al. (2014)'ın 9 grubuna indirildi (Circulatory, Respiratory, Digestive, Diabetes, Injury, Musculoskeletal, Genitourinary, Neoplasms, Other). Boş olanlar `Missing`.
   - Yaş: `[70-80)` → `age_num = 75` (aralığın ortası). Model sıralı ilişkiyi tek katsayıyla öğrenebilsin diye.
5. **Feature kararı (`make_features(include_sensitive=False)`):**
   - **Race ve gender modele girmiyor** (fairness through unawareness). Gerekçe: bakım dağıtan bir sistemin ırkı girdi olarak kullanması doğrudan ayrımcılık sayılabilir; ırk ve sağlık verisi KVKK md. 6'ya göre özel nitelikli veridir; ırk readmission'ın biyolojik nedeni değildir.
   - **Uyarı (memoda ve raporda yazılacak):** bu, adil olmayı garanti etmez. `payer_code`, `admission_source_id` ve `number_emergency` gibi sütunlar ırk için proxy olabilir. Race ve gender ayrı bir `groups` tablosunda tutulup audit ediliyor.
   - **Yaş modelde kalıyor:** klinik olarak riskle doğrudan bağlantılı ve klinik skorlarda standart. Ama yaş da korunan bir özellik, bu yüzden `age_band` (<30, 30–60, 60+) ile audit ediliyor.
   - Modele asla girmeyenler: `encounter_id`, `patient_nbr`, `readmitted`, ham `age` metni.
6. **Split (`patient_split`):** `StratifiedGroupKFold` ile, `groups = patient_nbr`, seed 42. Yaklaşık %60/20/20. Aynı hasta iki kümede olamaz (kodda `assert` var).

   | | Yatış | Hasta | Pozitif | Oran |
   |---|---|---|---|---|
   | train | 59.605 | 42.043 | 6.788 | 0,1139 |
   | val | 19.868 | 13.993 | 2.263 | 0,1139 |
   | test | 19.867 | 13.951 | 2.263 | 0,1139 |

7. **Test setinde grup boyutları:**

   | Özellik | Grup | n | Pozitif | Oran |
   |---|---|---|---|---|
   | race | AfricanAmerican | 3.758 | 407 | 0,108 |
   | race | Caucasian | 14.826 | 1.731 | 0,117 |
   | race | Asian | 114 | **11** | 0,096 |
   | race | Hispanic | 378 | 43 | 0,114 |
   | race | Other | 328 | 34 | 0,104 |
   | race | Unknown | 463 | 37 | 0,080 |
   | gender | Female | 10.531 | 1.207 | 0,115 |
   | gender | Male | 9.336 | 1.056 | 0,113 |
   | age_band | <30 | 461 | **36** | 0,078 |
   | age_band | 30–60 | 6.082 | 626 | 0,103 |
   | age_band | 60+ | 13.324 | 1.601 | 0,120 |

   Asian (11 pozitif) ve <30 (36 pozitif) gruplarında recall güvenilir değil. Bu gruplar işaretlenecek, sonuç çıkarılmayacak.

**Proposal'dan sapmalar / netleştirmeler**
- Seyrek kategori birleştirme (ör. `medical_specialty` 72 kategori) adım 1'de **yapılmıyor**. Adım 2'de yalnızca train'e fit edilen `OneHotEncoder(min_frequency=..., handle_unknown="infrequent_if_exist")` yapacak. Böylece kategori frekansları test verisinden etkilenmiyor.
- Proposal hangi feature'ların kullanılacağını belirtmiyordu. Race ve gender'ın çıkarılması burada alınmış bir karar (madde 5).

---

## Adım 2: Baseline model (28 Kasım 2026, tamamlandı)

Kod: `src/model.py`. Notebook: `notebooks/02_baseline_model.ipynb`. Grafik: `figures/step2_roc_pr_test.png`.

1. **Pipeline** (`build_pipeline`, yalnızca train'e fit edilir):
   - 9 sayısal sütun (`age_num`, `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`) → `StandardScaler`.
   - 33 kategorik sütun → `OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist")`. One-hot sonrası modele 175 girdi gidiyor.
   - `LogisticRegression(max_iter=1000, random_state=42)`, varsayılan L2 cezası. Uyarı vermeden yakınsıyor.
   - **Karar: `min_frequency = 100`.** Train'de 100'den az görülen kategori (train'in yaklaşık %0,17'si) tek bir "infrequent" sütununa birleştirilir. Val ve test'te görülen yeni kategoriler de bu sütuna düşer.
2. **Eşik** (`top_k_threshold`): val skorlarının (1 − X) persentili. Eşikler val'de sabitlenip test'e aynen uygulanıyor.

   | İşaretleme oranı | Eşik (skor) |
   |---|---|
   | %10 | 0,1852 |
   | **%20 (ana)** | **0,1424** |
   | %30 | 0,1213 |

3. **Eşikten bağımsız metrikler:**

   | | ROC-AUC | PR-AUC | Brier |
   |---|---|---|---|
   | train | 0,669 | 0,220 | 0,0966 |
   | val | 0,670 | 0,216 | 0,0968 |
   | test | **0,663** | **0,220** | 0,0966 |

   PR-AUC, pozitif oranın (0,114) yaklaşık iki katı. Train, val ve test sonuçları birbirine yakın, yani model aşırı öğrenmiyor. Performans orta düzeyde; bu veri seti için literatürde bildirilen değerlerle uyumlu.
4. **Karar metrikleri (test):**

   | İşaretleme | Seçim oranı | Recall | Precision | FPR | TP | FP | FN | TN |
   |---|---|---|---|---|---|---|---|---|
   | %10 | 0,102 | 0,236 | 0,264 | 0,084 | 533 | 1.486 | 1.730 | 16.118 |
   | **%20** | **0,197** | **0,384** | **0,222** | **0,173** | 868 | 3.037 | 1.395 | 14.567 |
   | %30 | 0,297 | 0,500 | 0,192 | 0,271 | 1.132 | 4.768 | 1.131 | 12.836 |

   Ana ayarda (%20) 30 gün içinde geri dönen hastaların %38'i işaretleniyor. İşaretlenenlerin %22'si gerçekten geri dönüyor. Val'de seçilen eşik test'te de yaklaşık %20 seçim oranı veriyor.
5. **Katsayılara ilk bakış:** sayısal girdiler içinde açık ara en güçlüsü `number_inpatient` (1 standart sapma artışta odds ×1,40). Kategoriklerde `discharge_disposition_id` ve `medical_specialty` öne çıkıyor. One-hot'ta referans kategori olmadığından tek bir kategorinin katsayısı yalnızca aynı değişkenin diğer kategorilerine göre yorumlanabilir. Ayrıntılı açıklama 6. haftada SHAP ile yapılacak.
6. **Test tahminleri kaydedildi:** `data/test_predictions.csv` dosyasında `encounter_id`, `patient_nbr`, `race`, `gender`, `age_band`, `y`, `score`, `flag_10`, `flag_20` ve `flag_30` var. Adım 3 bu dosyayı kullanacak, böylece test seti yeniden skorlanmayacak. Dosya `data/` altında olduğu için git'e girmiyor; `python -m src.model` aynı seed ile aynı dosyayı yeniden üretir.
7. Tek model: logistic regression (proposal'a göre). Dummy model yok (bkz. uyum kontrolü, madde 5).

## Adım 3: İlk fairness sonuçları (29 Kasım 2026, tamamlandı)

Kod: `src/fairness.py` (`python -m src.fairness`). Notebook: `notebooks/03_fairness.ipynb`. Figürler: `figures/step3_recall_by_group.png`, `figures/step3_reliability.png`.

Girdi: adım 2'nin kaydettiği `data/test_predictions.csv`. Model yeniden eğitilmiyor, test seti yeniden skorlanmıyor. Aynı fonksiyonlar 4–5. haftada mitigation öncesi/sonrası karşılaştırması için kullanılacak.

**Proposal bölüm 5'e göre ölçülenler** (Fairlearn `MetricFrame`, test seti):
- Her grup için: n, pozitif sayısı, base rate, selection rate, recall (TPR), FPR, precision, Brier, reliability curve.
- Ana metrik: **recall farkı** (equal opportunity). İkinci metrik: **grup içi kalibrasyon**. Equalized odds raporlanır ama hedeflenmez (Kleinberg et al. 2017). Demographic parity yalnızca raporlanır.
- Grup metrikleri üç eşik (%10, %20, %30) için de raporlanıyor. Ana ayar %20; eşik bu sonuçlara bakılarak değiştirilmedi.

**Kararlar (Buse kabul etti, 29 Kasım; ilk ikisi proposal'daki "ana karşılaştırma" ve "küçük hücreleri işaretle" ifadelerinin somutlaştırılması):**
1. **Fark tanımı:** race için AfricanAmerican − Caucasian, gender için Female − Male, yaş için bantlar arası max − min. Fairlearn'ün "herhangi iki grup arasındaki en büyük fark" değeri (`all_groups_*`) yanında raporlanıyor.
2. **Küçük hücre kuralı:** testte pozitif sayısı 50'den az olan grup işaretlenir (`small_cell`), birleştirilmez. İşaretlenenler: Asian (11), Hispanic (43), Other (34), Unknown (37), <30 (36). Birleştirme kararı bootstrap CI'larından sonra, 4. haftada verilecek.
3. **Ek sütun `mean_score`:** grup başına ortalama skor, base rate ile karşılaştırılarak modelin grubun riskini ortalamada fazla mı az mı tahmin ettiğini gösterir (kalibrasyonun parçası; proposal'da açıkça yazmıyordu).

**Sonuçlar (%20 eşik, güven aralıkları henüz yok):**

| Grup | n | Pozitif | Base rate | Seçim | Recall | FPR | Precision | Ort. skor | Brier |
|---|---|---|---|---|---|---|---|---|---|
| AfricanAmerican | 3.758 | 407 | 0,108 | 0,193 | 0,371 | 0,172 | 0,208 | 0,115 | 0,093 |
| Caucasian | 14.826 | 1.731 | 0,117 | 0,203 | 0,395 | 0,177 | 0,227 | 0,115 | 0,099 |
| Asian* | 114 | 11 | 0,096 | 0,132 | 0,182 | 0,126 | 0,133 | 0,101 | 0,081 |
| Hispanic* | 378 | 43 | 0,114 | 0,185 | 0,395 | 0,158 | 0,243 | 0,111 | 0,094 |
| Other* | 328 | 34 | 0,104 | 0,128 | 0,176 | 0,122 | 0,143 | 0,102 | 0,093 |
| Unknown* | 463 | 37 | 0,080 | 0,104 | 0,243 | 0,092 | 0,188 | 0,093 | 0,071 |
| Female | 10.531 | 1.207 | 0,115 | 0,202 | 0,398 | 0,177 | 0,225 | 0,114 | 0,097 |
| Male | 9.336 | 1.056 | 0,113 | 0,190 | 0,367 | 0,168 | 0,219 | 0,114 | 0,096 |
| <30* | 461 | 36 | 0,078 | 0,102 | 0,417 | 0,075 | 0,319 | 0,093 | 0,065 |
| 30–60 | 6.082 | 626 | 0,103 | 0,156 | 0,366 | 0,132 | 0,241 | 0,106 | 0,087 |
| 60+ | 13.324 | 1.601 | 0,120 | 0,218 | 0,390 | 0,195 | 0,215 | 0,118 | 0,102 |

\* küçük hücre (< 50 pozitif)

| Fark (%20) | Race (AA − Cauc.) | Gender (F − M) | Age (max − min) |
|---|---|---|---|
| Recall farkı (equal opp.) | −0,024 | +0,030 | 0,051 |
| FPR farkı | −0,005 | +0,009 | 0,120 |
| Equalized odds | 0,024 | 0,030 | 0,120 |
| Seçim farkı (dem. parity) | −0,009 | +0,012 | 0,116 |
| Fairlearn tüm gruplar, recall | 0,219 | 0,030 | 0,051 |

Eşik duyarlılığı (AA − Caucasian recall farkı): %10'da −0,004, %20'de −0,024, %30'da −0,005. Gender farkı üç eşikte de yaklaşık +0,01 ile +0,03 arasında.

**Yorum (ilk bulgular):**
- AA − Caucasian recall farkı −0,024, yani 407 AA pozitif hastanın yaklaşık 10'u. FPR ve seçim oranı neredeyse eşit. Gürültüden büyük mü, bootstrap ile görülecek (4. hafta).
- En büyük farklar küçük race gruplarında (Asian ve Other'da recall ≈ 0,18), ama çok az hastaya dayanıyor. Proposal'da beklediğimiz quality-of-service zararıyla uyumlu, ama veri bunu doğrulamaya yetmiyor.
- Yaşta max − min recall farkını küçük <30 hücresi belirliyor. İki büyük bant arasında (60+ − 30–60) recall farkı 0,024. FPR ve seçim farkı daha büyük (60+ %21,8, 30–60 %15,6 seçiliyor) ve 60+'nın daha yüksek base rate'iyle uyumlu.
- Kalibrasyon: büyük gruplarda ortalama skor base rate'e yakın. Düşük base rate'li küçük gruplarda model riski fazla tahmin ediyor (Unknown 0,093 vs 0,080; <30 0,093 vs 0,078). En yüksek risk diliminde AA eğrisi köşegenin altında (tahmin ≈ 0,27, gözlenen ≈ 0,24), Caucasian köşegen üzerinde. Tek bir dilim, aralık gerekiyor.

**4. haftaya kalanlar:** bootstrap %95 güven aralıkları (Ahmet), kesişimsel görünüm race × gender ve race × age (Buse), küçük hücreleri birleştirme kararı.

**Taslak model card:** `docs/model_card.md` (İngilizce, Mitchell et al. 2019 başlıkları). Adım 1–3 sayılarını içeriyor; sonraki haftaların işleri **TODO** olarak işaretli. Her adımdan sonra güncellenecek.

---

## Proposal uyum kontrolü (28 Kasım 2026)

**Proposal'a uygun olanlar:** ham UCI verisi üzerinden kendi ön işlememiz; hedef `<30` (~%11); ölüm/hospice kayıtlarının çıkarılması; `patient_nbr`'ye göre train/val/test; `?` değerleri, ICD-9 grupları ve hedef (2. hafta temizlik işi); gruplar (race ana karşılaştırma AA–Caucasian ve diğerleri ayrı, gender'da 3 Unknown/Invalid çıkarıldı, age bantları <30 / 30–60 / 60+).

**Proposal'da belirtilmeyen, bizim karar verdiğimiz noktalar (Buse kabul etti, 28 Kasım; Ahmet onayladı, 29 Kasım. Bundan sonraki kararlar ikimiz birlikte alınıyor):**
1. Race ve gender modele feature olarak girmiyor (Adım 1, madde 5).
2. Eşik seçimi "val'de en riskli %X" kuralıyla yapılacak, **X = %20**. Proposal yalnızca "eşik sadece val'de seçilir" diyor. Gerekçe: takip kaynağı (hemşire araması, ev ziyareti) kapasiteyle sınırlı, yani eşik bir kapasite kararı. 0,5 eşiği %11 pozitif oranında neredeyse kimseyi işaretlemez. Duyarlılık için %10 ve %30 da raporlanacak.
3. Seyrek kategori birleştirme Pipeline içinde, yalnızca train'e fit ediliyor (sızıntı kuralının uygulaması, sapma değil). Eşik `min_frequency = 100` olarak seçildi (Adım 2, madde 1).
4. Yaş bandı sınırları: veri 10 yıllık aralıklarda geldiği için `[60-70)` aralığı "over 60" bandına giriyor. Bant etiketi bu yüzden `>60` yerine "60+" yapıldı.
5. Proposal 2. haftada "baseline models" (çoğul) diyor, ama model bölümünde yalnızca logistic regression var. Öneri: karşılaştırma için bir de "herkese aynı skoru veren" dummy model raporlanabilir (PR-AUC tabanını göstermek için). ~~Kabul edildi.~~ **Değişti (28 Kasım, Buse): dummy model yok.** Proposal'daki tek model kullanılır: logistic regression. "Baseline models" ifadesi tek modele işaret ediyor kabul edildi. PR-AUC değeri, modelsiz taban olan pozitif oranla (≈ 0,114) metin içinde karşılaştırılır, ayrı bir model eğitilmez.

**Henüz yapılmamış, proposal'da taahhüt edilenler:** "yalnızca ilk yatış" karşılaştırması (kod hazır, `first_only=True`), bootstrap CI, kesişimsel analiz, reweighing ve ThresholdOptimizer, SHAP, membership inference, datasheet, EU AI Act ve KVKK.

**İş bölümü notu:** Proposal iş planında patient-level split ve baseline model Ahmet'in 2. hafta işi. `src/split.py` ve `src/model.py` 29 Kasım'da Buse ve Ahmet tarafından birlikte gözden geçirildi.

**Eşik tartışması (29 Kasım):** %20 yerine %30 tartışıldı. Test'te %30'a geçmek recall'ı 0,384'ten 0,500'e çıkarıyor, ama işaretlenen hasta sayısını 3.905'ten 5.900'e (+%51) yükseltiyor. Fazladan işaretlenen 1.995 hastanın yalnızca 264'ü (≈ %13) gerçekten geri dönüyor; bu oran rastgele seçimdeki %11,4'e çok yakın. Kapasite varsayımı değişmediği için **%20 ana ayar olarak kaldı**, %10 ve %30 duyarlılık analizi olarak raporlanıyor. Eşik, Adım 3'teki test fairness sonuçlarına bakılarak değiştirilmeyecek. Adım 3'te grup metrikleri üç eşik için de raporlanacak.

**AI kullanım beyanı:** Ders kuralı her teslimde (memo, rapor) hangi AI aracının ne için kullanıldığının yazılmasını istiyor. Proposal'da da bu beyan var. Memoda bu bölüm unutulmamalı.

## Sonraki haftalar için notlar

- "Hasta başına yalnızca ilk yatış" karşılaştırması: `data.clean(raw, first_only=True)` hazır, 4. haftada çalıştırılacak.
- Deney fikri (4–5. hafta): `make_features(include_sensitive=True)` ile modeli race ve gender dahil eğitip recall farkının değişip değişmediğine bakmak. ThresholdOptimizer da ırkı karar anında kullandığı için bu, hukuki ve klinik tartışmaya bağlanır.
