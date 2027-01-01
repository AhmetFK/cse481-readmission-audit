# Proje Geçmişi ve Kararlar

Bu dosya ekipte alınan kararları ve gerekçelerini tutar. Kod yazmadan önce oku. Bir kararı değiştirirsen buraya yeni bir madde ekle (eskisini silme, "değişti → madde N" diye işaretle).

**Kurallar**
- Kod yorumları ve docstring'ler İngilizce.
- Mantık `src/` altında fonksiyon olarak yazılır. Notebook'lar ince kalır: `src` fonksiyonlarını çağırır, çıktıları gösterir ve markdown ile açıklar.
- Sızıntı kuralı: **tek satıra bakan** işlem (satır silme, `?` → `Unknown`, ICD-9 gruplama) split'ten önce yapılabilir. **Birçok satırdan bir şey hesaplayan** işlem (ortalama, ölçek, kategori frekansı, eşik) yalnızca train'e fit edilir.
- Test seti yalnızca en sonda, bir kez kullanılır. Eşik ve hiperparametre seçimi val'de yapılır.

> **İş bölümü (29 Aralık):** Ahmet, proposal'da kendisine ait işlerin (reweighing, SHAP ve faithfulness, KVKK, paydaş–zarar matrisi, README) Buse tarafından da yapılabileceğini kabul etti. Proposal'daki "diğer üye gözden geçirir" kuralı devam ediyor: kim yazdıysa diğeri gözden geçirir. **Raporda iş bölümü proposal'daki gibi yazılacak** (Buse, 29 Aralık): sınavda herkes projenin tamamından sorumlu, ikimiz de bütün işlere çalışıyoruz.
>
> **Ahmet'e not (Buse, 22 Aralık): mitigation adımına başlamadan önce Buse'ye sor.** Reweighing modeli yeniden eğitmeyi (re-training) gerektiriyor; yanlış ayarla eğitilirse ana sonuçlarla karşılaştırma bozulur. Başlamadan önce birlikte netleştirelim: aynı split ve seed, ağırlıkların yalnızca train'de hesaplanması, kullanılacak 4 grup (Adım 3, madde 2, "Grup kullanım kuralı") ve açık olan K2 kararı (kapasite, `plan.md`). Ana model ve `data/test_predictions.csv` değiştirilmemeli; mitigation sonuçları ayrı dosyaya yazılmalı.

**Çalıştırma**
```bash
pip install -r requirements.txt
python -m src.split      # adım 1: yükle, temizle, böl ve her adımdaki sayıları yazdır
python -m src.model      # adım 2: modeli eğit, eşiği val'de seç, test'i bir kez skorla
python -m src.fairness   # adım 3: kaydedilen test tahminleri üzerinde grup metrikleri ve farklar
python -m src.bootstrap  # adım 4: hasta bazında bootstrap %95 aralıkları (4a) ve kesişimsel görünüm (4b)
```
`notebooks/04_ci_intersectional.ipynb`: adım 4a ve 4b tabloları ve figürleri (önce `src.model` çalışmış olmalı).
`python -m src.first_only` / `notebooks/05_first_only.ipynb`: adım 4c, yalnızca ilk yatış varyantını eğitir ve ana modelle karşılaştırır (önce `src.model` çalışmış olmalı).
`python -m src.explain` / `notebooks/07_explanations.ipynb`: adım 6a, SHAP ve faithfulness testleri (önce `src.model` çalışmış olmalı).
`python -m src.reweighing`: adım 5b, reweighing ile modeli yeniden eğitir, `data/test_predictions_reweighed.csv` yazar (sonuçları da `notebooks/06_mitigation.ipynb` 2. bölümde).
`python -m src.mitigation` / `notebooks/06_mitigation.ipynb`: adım 5a, grup bazlı eşikler (ThresholdOptimizer + kapasite sabit %20); val ve test tahminlerini okur, model yeniden eğitilmez (önce `src.model` çalışmış olmalı).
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
     - *Gerekçe (22 Aralık'ta eklendi):* çok az satırda görülen bir kategorinin katsayısı birkaç hastaya göre öğrenilir ve kararsız olur (ör. `medical_specialty`'de onlarca nadir uzmanlık). 100, train'in ≈ %0,17'si; yuvarlak ve önceden seçilmiş bir sınır, test sonuçlarına bakılarak ayarlanmadı.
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
   - **Ek (22 Aralık):** val tahminleri de aynı sütunlarla `data/val_predictions.csv`'ye kaydediliyor. Gerekçe: ThresholdOptimizer (mitigation) val'de fit edilecek, test'e dokunmadan. Test dosyası değişmedi (birebir aynı olduğu kontrol edildi). Okuma: `fairness.load_predictions("val")`.
7. Tek model: logistic regression (proposal'a göre). Dummy model yok (bkz. uyum kontrolü, madde 5).

## Adım 3: İlk fairness sonuçları (29 Kasım 2026, tamamlandı)

Kod: `src/fairness.py` (`python -m src.fairness`). Notebook: `notebooks/03_fairness.ipynb`. Figürler: `figures/step3_recall_by_group.png`, `figures/step3_reliability.png`.

**Figür güncellemesi (29 Aralık):** `step3_reliability.png`'de ırk paneli ikiye ayrıldı: büyük gruplar (AA, Caucasian) ve küçük gruplar (Asian, Hispanic, Other, Unknown) + Pooled (Asian+Hispanic+Other) çizgisi; eksenler 0–0,3'e daraltıldı, her gruba ayrı işaret verildi. Gerekçe: tek panelde 6 çizgi üst üste biniyordu ve küçük grupların zikzakları büyük grupları okunmaz yapıyordu. Tüm 6 grup yine gösteriliyor (grup kullanım kuralı korunur); veriler ve sonuçlar değişmedi. `progress_check.ipynb` teslim edilmiş haliyle bırakıldı (yeniden çalıştırılmadı).

Girdi: adım 2'nin kaydettiği `data/test_predictions.csv`. Model yeniden eğitilmiyor, test seti yeniden skorlanmıyor. Aynı fonksiyonlar 4–5. haftada mitigation öncesi/sonrası karşılaştırması için kullanılacak.

**Proposal bölüm 5'e göre ölçülenler** (Fairlearn `MetricFrame`, test seti):
- Her grup için: n, pozitif sayısı, base rate, selection rate, recall (TPR), FPR, precision, Brier, reliability curve.
- Ana metrik: **recall farkı** (equal opportunity). İkinci metrik: **grup içi kalibrasyon**. Equalized odds raporlanır ama hedeflenmez (Kleinberg et al. 2017). Demographic parity yalnızca raporlanır.
- Grup metrikleri üç eşik (%10, %20, %30) için de raporlanıyor. Ana ayar %20; eşik bu sonuçlara bakılarak değiştirilmedi.

**Kararlar (Buse kabul etti, 29 Kasım; ilk ikisi proposal'daki "ana karşılaştırma" ve "küçük hücreleri işaretle" ifadelerinin somutlaştırılması):**
1. **Fark tanımı:** race için AfricanAmerican − Caucasian, gender için Female − Male, yaş için bantlar arası max − min. Fairlearn'ün "herhangi iki grup arasındaki en büyük fark" değeri (`all_groups_*`) yanında raporlanıyor.
   - *Gerekçe (22 Aralık'ta eklendi):* AA − Caucasian proposal'daki ana karşılaştırma ve iki büyük grup. Gender'da iki grup olduğu için tek bir fark var. Yaşta doğal bir referans bant olmadığı için en kötü durumu gösteren max − min seçildi (max − min'in sınırı ve ek karşılaştırma 60+ − 30–60 için bkz. Adım 4a, madde 3). Fark işareti hep "ilk grup − ikinci grup": negatifse ilk grup daha düşük.
2. **Küçük hücre kuralı:** testte pozitif sayısı 50'den az olan grup işaretlenir (`small_cell`), birleştirilmez. İşaretlenenler: Asian (11), Hispanic (43), Other (34), Unknown (37), <30 (36). Birleştirme kararı bootstrap CI'larından sonra, 4. haftada verilecek.
   - **Neden 50 (22 Aralık'ta eklendi):** 50 pozitifte tek bir hasta recall'u 2 puan oynatır; 11 pozitifte (Asian) 9 puan. 50, sonuçlara bakılmadan önce konmuş yuvarlak bir kuraldır. Sonradan bootstrap aralıkları bunu doğruladı: 50'nin altındaki grupların recall aralıkları 0,26–0,50 genişliğinde, üstündekilerde 0,05–0,11 (Adım 4a).
   - **Gerekçe (22 Aralık'ta eklendi):**
     - Proposal bölüm 5 "pool or mark" diyor, yani işaretlemek de proposal'a uygun. Aynı bölüm Asian, Hispanic, Other ve "?" için "reported separately" diyor; baştan birleştirmek bununla çelişirdi.
     - Birleştirmek aradığımız quality-of-service zararını gizler. Bu gruplar tek bir nüfus değil (Unknown bir grup bile değil, eksik veri). Örnek: Asian recall 0,18, Hispanic 0,40. Birleşince ortalama bir sayı çıkar ve hangi grubun zarar gördüğü görünmez.
     - İşaretleme geri alınabilir, birleştirme alınamaz. Sayılar tabloda kalır, yalnızca yorumlanmaz.
     - 50 pozitif kaba bir sınır (Hispanic 43, Asian 11). Belirsizliği CI genişliği gösterir, bu yüzden karar CI'lardan sonra.
     - <30'u 30–60 ile birleştirmek proposal'daki yaş bantlarını değiştirirdi.
     - Kural: birleştirme kararı CI'ların **genişliğine** göre verilir, farkın yönüne ya da büyüklüğüne göre değil (eşikteki "sonuca bakarak değiştirme" kuralının aynısı).
   - **Karar (22 Aralık, Buse kabul etti; Ahmet'in onayı bekleniyor), sonuçları Adım 4a sonunda:**
     - Ayrı gruplar **her tabloda kalıyor**, küçük olanlar işaretli (proposal: "reported separately"). Bu değişmedi.
     - **Ek görünüm:** **"Pooled (Asian+Hispanic+Other)"** (testte 88 pozitif, 50 sınırının üstünde). Gerekçe aralık genişliği: birleşik recall aralığı %20'de 0,22 genişliğinde, ayrı gruplarda 0,29–0,50.
     - **Unknown birleştirilmiyor:** bir ırk değil, eksik veri. Ayrı ve işaretli kalıyor.
     - **Kesişim hücreleri ve <30 birleştirilmiyor:** kesişimler birleşik grupla bile çok küçük kalıyor; <30'u birleştirmek proposal'daki yaş bantlarını değiştirirdi. İşaretli kalıyorlar, rapor bölüm 8'de "test edemediklerimiz"e yazılacak.
     - **Şeffaflık notu:** öneriyi desteklemek için birleşik grubun aralığı hesaplanırken sonucu da görüldü. Karar yine yalnızca genişliğe dayanıyor; ayrı gruplar da raporda duruyor.
     - Kod: `fairness.POOLED_RACE`, sütun `race_pooled` (`add_intersections` ekliyor). Mitigation için önerilen gruplar (K3): AA, Caucasian, Pooled (Asian+Hispanic+Other), Unknown.
   - **Grup kullanım kuralı (22 Aralık, Buse kabul etti; Ahmet'in onayı bekleniyor).** Projenin her yerinde aynı, iki seviyeli kural:
     1. **Raporlama: her zaman 6 race grubu.** Her tabloda AfricanAmerican, Caucasian, Asian, Hispanic, Other, Unknown ayrı gösterilir; küçük hücreler işaretlenir. Yanlarında tek bir ek satır: "Pooled (Asian+Hispanic+Other)", her tabloda aynı adla ve "ek görünüm" notuyla. Mitigation öncesi/sonrası tablolar da bu formatta.
     2. **Yöntemin gruptan bir şey öğrendiği her yerde: 4 grup** (AfricanAmerican, Caucasian, Pooled (Asian+Hispanic+Other), Unknown). Bu hem reweighing ağırlıklarını (K6) hem ThresholdOptimizer eşiklerini (K3) kapsar.
     - Gerekçe: validation'da Asian'ın 19 pozitifi var (Other 29, Unknown 39, Hispanic 49); 19 kişiye göre seçilen bir eşik rastgele olur ve testte (11 pozitif) işe yarayıp yaramadığı görülemez. Reweighing için 6 grup teknik olarak mümkündü (train'de küçük grupların 35–120 pozitifi var), ama ağırlıklar zaten birbirine yakın (Asian 1,23, Hispanic 1,16, Other 1,20; birleşik ≈ 1,18). Tutarlılık için iki yöntemde de 4 grup kullanılıyor.
     - Tek cümleyle: "Raporlamada hiçbir grubu gizlemedik, ama 19 kişiden bir şey öğrenmeye çalışmadık."
     - Not (reweighing'den beklenti): AA'nın train'deki geri yatma oranı (0,118) ortalamaya yakın, bu yüzden Kamiran & Calders ağırlığı AA pozitifleri için ≈ 0,97. Reweighing grupların oran farkını hedefliyor, AA farkı ise skorun AA hastaları (özellikle kadınları) daha kötü ayırmasından geliyor. Reweighing'in AA farkını az değiştirmesi bekleniyor; bu da raporlanacak bir sonuç.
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

## Adım 4a: Bootstrap %95 güven aralıkları (22 Aralık 2026, tamamlandı)

Kod: `src/bootstrap.py` (`python -m src.bootstrap`). Proposal iş planında Ahmet'in işi; Buse yazdı, Ahmet gözden geçirecek.

Girdi yine `data/test_predictions.csv`. Model yeniden eğitilmiyor, test seti yeniden skorlanmıyor, test setine hiçbir şey eklenmiyor. Yalnızca kaydedilmiş tahminler bellekte yeniden örnekleniyor. Nokta tahminleri Adım 3 tablolarıyla birebir aynı (kodla kontrol edildi).

**Kararlar (Buse kabul etti, 22 Aralık):**
1. **Örnekleme birimi hasta (proposal'da yok; proposal yalnızca "bootstrap 95% CI" diyor).** Bir hastanın birden çok yatışı olabilir ve bunlar bağımsız değil. Seçilen hasta tüm test yatışlarıyla birlikte gelir. Yatış bazında örnekleme aralıkları yapay olarak daraltırdı.
2. **1.000 tekrar, seed 42, yüzdelik (percentile) aralık** (%2,5 ve %97,5). Gerekçe: 1.000 tekrarda her uçta 25 değer kalır, %95 aralığın sınırları için yeterince kararlı ve hesap birkaç saniye sürüyor. Seed 42 split ve modelle aynı, sonuçlar birebir tekrar üretilebiliyor. Yüzdelik aralık, dağılımın simetrik olduğunu varsaymıyor; küçük gruplarda recall 0'a yakın olduğu için aralıklar simetrik değil (ör. Asian [0,00, 0,50]), normal yaklaşımı burada 0'ın altına düşen anlamsız sınırlar verirdi.
3. **Ek karşılaştırma: yaşta 60+ − 30–60 (proposal'da yok, öneri).** max − min her zaman ≥ 0 olduğu için aralığı 0'ı hiçbir zaman içeremez, yani "fark var mı" sorusuna cevap veremez. İki büyük bant arasındaki işaretli fark bu soruyu cevaplayabilir. max − min de raporlanmaya devam ediyor. Aynı sebeple Fairlearn'ün "tüm gruplar" farkı da bu soru için kullanılmıyor.
4. **Ek sütun `calib_gap` = ortalama skor − base rate (proposal'da yok, Adım 3'teki `mean_score`'un devamı).** > 0 ise model grubun riskini ortalamada fazla tahmin ediyor. Adım 3'teki kalibrasyon yorumunu doğrudan test etmek için.
5. **Okuma kuralı:** işaretli bir farkın aralığı 0'ı içeriyorsa "fark şanstan ayırt edilemiyor" denir. Bu, "fark yok" demek değildir. Aralığın uçları kaçırılabilecek en büyük farkı gösterir.

**Sonuçlar, ana karşılaştırmalar (fark [%95 aralık]):**

| Fark | %10 | %20 (ana) | %30 |
|---|---|---|---|
| Recall, AA − Caucasian | −0,004 [−0,059, 0,054] | −0,024 [−0,086, 0,038] | −0,005 [−0,063, 0,059] |
| Recall, Female − Male | 0,010 [−0,035, 0,055] | 0,030 [−0,016, 0,079] | 0,032 [−0,016, 0,079] |
| Recall, 60+ − 30–60 | −0,003 [−0,059, 0,055] | 0,024 [−0,034, 0,086] | **0,068 [0,012, 0,131]** |
| FPR, AA − Caucasian | 0,007 [−0,007, 0,022] | −0,005 [−0,024, 0,014] | −0,010 [−0,032, 0,012] |
| FPR, Female − Male | 0,003 [−0,008, 0,013] | 0,009 [−0,005, 0,023] | **0,019 [0,002, 0,035]** |
| FPR, 60+ − 30–60 | **0,023 [0,012, 0,035]** | **0,063 [0,048, 0,078]** | **0,111 [0,094, 0,129]** |
| Seçim, 60+ − 30–60 | **0,023 [0,008, 0,038]** | **0,062 [0,045, 0,081]** | **0,110 [0,092, 0,130]** |

Kalın: aralık 0'ı içermiyor.

**Sonuçlar, gruplar (%20 eşik, recall [%95 aralık]):**

| Grup | Pozitif | Recall | Aralık genişliği | calib_gap |
|---|---|---|---|---|
| AfricanAmerican | 407 | 0,371 [0,316, 0,425] | 0,11 | 0,006 [−0,003, 0,017] |
| Caucasian | 1.731 | 0,395 [0,368, 0,424] | 0,06 | −0,002 [−0,007, 0,004] |
| Asian* | 11 | 0,182 [0,000, 0,500] | 0,50 | 0,005 [−0,051, 0,051] |
| Hispanic* | 43 | 0,395 [0,231, 0,553] | 0,32 | −0,003 [−0,033, 0,029] |
| Other* | 34 | 0,176 [0,040, 0,333] | 0,29 | −0,001 [−0,031, 0,029] |
| Unknown* | 37 | 0,243 [0,115, 0,378] | 0,26 | 0,013 [−0,015, 0,038] |
| Female | 1.207 | 0,398 [0,364, 0,431] | 0,07 | 0,000 [−0,006, 0,006] |
| Male | 1.056 | 0,367 [0,331, 0,404] | 0,07 | 0,000 [−0,006, 0,007] |
| <30* | 36 | 0,417 [0,200, 0,605] | 0,41 | 0,015 [−0,010, 0,039] |
| 30–60 | 626 | 0,366 [0,310, 0,417] | 0,11 | 0,003 [−0,005, 0,011] |
| 60+ | 1.601 | 0,390 [0,363, 0,417] | 0,05 | −0,002 [−0,007, 0,004] |

\* küçük hücre (< 50 pozitif). Tüm eşikler ve metrikler için: `python -m src.bootstrap`.

**Yorum:**
- **Race (ana karşılaştırma):** AA − Caucasian recall farkı üç eşikte de şanstan ayırt edilemiyor. Ama aralık geniş: %20'de AA aleyhine 0,086'ya kadar bir fark (407 AA pozitifin ≈ 35'i) dışlanamıyor. "Irk farkı yok" değil, "bu test setiyle tespit edilemiyor" denmeli.
- **Gender:** recall farkı üç eşikte de 0'ı içeriyor. %30'da FPR ve seçim farkı küçük ama 0'dan ayrı (kadınlar biraz daha sık işaretleniyor).
- **Yaş:** 60+ daha sık işaretleniyor ve FPR'si daha yüksek, üç eşikte de açıkça. Bu, 60+'nın daha yüksek base rate'iyle (0,120'ye karşı 0,103) uyumlu. Demographic parity yalnızca raporlanıyor. Recall farkı yalnızca %30'da 0'dan ayrı (60+ lehine).
- **Kalibrasyon:** hiçbir grupta `calib_gap` aralığı 0'dan ayrı değil. Adım 3'teki "model düşük base rate'li küçük gruplarda (Unknown, <30) riski fazla tahmin ediyor" yorumu **aralıklarla desteklenmiyor**. Raporda bu şekilde yazılmamalı.
- **Küçük hücreler:** recall aralıkları 0,26–0,50 genişliğinde, büyük gruplarda 0,05–0,11. Asian'ın aralığı [0,00, 0,50], yani bu grup hakkında recall ile ilgili hiçbir şey söylenemiyor. Other ve Unknown'ın nokta tahminleri düşük (0,18 ve 0,24). Other'ın üst sınırı (0,333) %20'de Caucasian'ın alt sınırının (0,368) altında kalıyor. Ama bu üç eşikte tutarlı değil ve çok sayıda karşılaştırma yapıldığı için tek başına bulgu sayılmamalı.
- **max − min ve "tüm gruplar" farkları:** aralıkları yapısı gereği 0'ı içermiyor ve küçük hücrelerden belirleniyor (race "tüm gruplar" recall farkı 0,219 [0,168, 0,495]). "Fark var mı" sorusu için kullanılmamalı.

**Açık konu:** küçük hücre birleştirme kararı (Adım 3, madde 2) bu aralıklarla verilecek. Kural: aralık genişliğine göre, farkın yönüne göre değil. → **Karar verildi (22 Aralık), bkz. Adım 3, madde 2.**

**Ek görünüm: küçük race grupları birleşik ("Pooled (Asian+Hispanic+Other)"; Unknown ayrı):**

| Grup | n | Pozitif | Recall %20 [%95] | FPR %20 [%95] |
|---|---|---|---|---|
| Pooled (Asian+Hispanic+Other) | 820 | 88 | 0,284 [0,170, 0,394] | 0,139 [0,111, 0,169] |
| Unknown* | 463 | 37 | 0,243 [0,115, 0,378] | 0,092 [0,063, 0,123] |
| Caucasian (referans) | 14.826 | 1.731 | 0,395 [0,368, 0,424] | 0,177 [0,169, 0,186] |

| Pooled (Asian+Hispanic+Other) − Caucasian | %10 | %20 | %30 |
|---|---|---|---|
| Recall farkı | −0,024 [−0,124, 0,074] | −0,110 [−0,227, 0,004] | −0,098 [−0,214, 0,021] |
| FPR farkı | −0,017 [−0,038, 0,006] | **−0,038 [−0,068, −0,007]** | **−0,047 [−0,081, −0,010]** |

- Recall farkı %20 ve %30'da yaklaşık −0,10, ama aralık 0'ı içeriyor (%20'de üst uç 0,004, sınırda). FPR farkı %20 ve %30'da 0'dan ayrı: bu hastalar genel olarak daha az işaretleniyor. `calib_gap` 0'a yakın (−0,001 [−0,020, 0,020]).
- Proposal'daki quality-of-service zararı için bir ipucu, kanıtlanmış bir fark değil. Ayrı gruplar hâlâ yorumlanamayacak kadar küçük.

---

## Adım 4b: Kesişimsel görünüm (22 Aralık 2026, tamamlandı)

Kod: `src/fairness.py` (`add_intersections`, birleşik grup sütunları `race_gender` ve `race_age`) ve `src/bootstrap.py` (`intersection_ci`). Notebook: `notebooks/04_ci_intersectional.ipynb` (Adım 4a ve 4b birlikte). Figürler: `figures/step4_recall_ci.png`, `figures/step4_intersectional_recall.png`.

Proposal bölüm 5: "Intersectional view: race × gender and race × age band." Girdi ve bootstrap ayarları Adım 4a ile aynı (hasta bazında, 1.000 tekrar).

**Kararlar (22 Aralık; proposal yalnızca "intersectional view" diyor, karşılaştırmanın nasıl yapılacağını belirtmiyor):**
1. **Hücreler:** her race × gender ve race × age band birleşimi bir grup (ör. "AfricanAmerican × Female"). Her hücre için Adım 3'teki tüm metrikler ve %95 aralık.
2. **Karşılaştırma (proposal'da yok):** ana race karşılaştırması (AA − Caucasian) her gender ve her yaş bandının **içinde** tekrarlanıyor. **Kesişim etkisi** = iki seviyedeki race farklarının farkı: race × gender için (Female'deki fark) − (Male'deki fark), race × age için (60+'daki fark) − (30–60'taki fark). Bu farkın aralığı 0'ı içermiyorsa ırk farkı cinsiyete/yaşa göre değişiyor demektir. Gerekçe: proposal'ın ana karşılaştırmasını (AA − Caucasian) her seviyenin içinde tekrarlamak, sonucu genel farkla (−0,024) doğrudan karşılaştırılabilir kılıyor. "Farkların farkı", bir etkinin başka bir değişkene göre değişip değişmediğinin (etkileşim) standart ölçüsü. Hücre recall'larını tek tek yan yana koymak yerine bunu seçtik, çünkü 12–18 hücrenin her birini ayrı ayrı yorumlamak çok sayıda karşılaştırma demek.
3. **Küçük hücre kuralı aynı:** < 50 pozitif işaretlenir, birleştirilmez. Küçük bir hücreye dayanan karşılaştırma da işaretlenir.
4. **Tanımsız metrikler:** hiç pozitifi olmayan hücrede recall, hiç işaretlenmemiş hücrede precision tanımsızdır ve `NaN` olarak gösterilir (Fairlearn bunlara 0 veriyor, 0 yanıltıcı olurdu). race × age'de 4 hücrenin hiç pozitifi yok (Asian × <30, Asian × 30–60, Hispanic × <30, Unknown × <30).

**Sonuçlar, race × gender (%20 eşik):**

| Hücre | n | Pozitif | Recall [%95] | calib_gap [%95] |
|---|---|---|---|---|
| AfricanAmerican × Female | 2.261 | 224 | 0,335 [0,261, 0,405] | **0,013 [0,003, 0,025]** |
| AfricanAmerican × Male | 1.497 | 183 | 0,415 [0,321, 0,500] | −0,004 [−0,021, 0,013] |
| Caucasian × Female | 7.607 | 911 | 0,417 [0,379, 0,455] | −0,004 [−0,011, 0,004] |
| Caucasian × Male | 7.219 | 820 | 0,370 [0,330, 0,411] | 0,000 [−0,007, 0,007] |
| Diğer 8 hücre* | 53–243 | 5–27 | aralık genişliği 0,35–0,67 | |

\* Asian, Hispanic, Other, Unknown × gender; hepsi küçük hücre.

| Recall farkı | %10 | %20 (ana) | %30 |
|---|---|---|---|
| Female içinde AA − Caucasian | −0,023 [−0,092, 0,045] | **−0,082 [−0,164, −0,004]** | −0,076 [−0,155, 0,001] |
| Male içinde AA − Caucasian | 0,018 [−0,076, 0,123] | 0,046 [−0,062, 0,141] | 0,078 [−0,022, 0,172] |
| Kesişim etkisi (Female farkı − Male farkı) | −0,041 [−0,168, 0,073] | −0,128 [−0,251, 0,007] | **−0,154 [−0,274, −0,022]** |

**Sonuçlar, race × age band (%20 eşik):**

| Recall farkı | %10 | %20 (ana) | %30 |
|---|---|---|---|
| <30 içinde AA − Caucasian* | −0,059 [−0,433, 0,362] | 0,099 [−0,298, 0,527] | 0,016 [−0,383, 0,412] |
| 30–60 içinde AA − Caucasian | −0,048 [−0,150, 0,055] | −0,029 [−0,134, 0,079] | −0,003 [−0,111, 0,108] |
| 60+ içinde AA − Caucasian | 0,015 [−0,057, 0,092] | −0,024 [−0,106, 0,060] | 0,002 [−0,077, 0,080] |
| Kesişim etkisi (60+ farkı − 30–60 farkı) | 0,063 [−0,062, 0,189] | 0,006 [−0,131, 0,147] | 0,005 [−0,129, 0,144] |

\* küçük hücreye dayanıyor (AA × <30: 19 pozitif, Caucasian × <30: 16).

Kalın: aralık 0'ı içermiyor. AA ve Caucasian dışındaki tüm race × age hücreleri küçük (0–32 pozitif).

**Yorum:**
- **Ana kesişimsel bulgu (race × gender):** genel race farkının küçük olması (−0,024), cinsiyete göre **ters yönlü** iki farkı gizliyor. Kadınlarda AA recall'u 0,335, Caucasian kadınlarda 0,417: fark −0,082 ve aralığı 0'ı içermiyor. Ana gruplarda aralığı 0'dan ayrı olan tek race farkı bu. Erkeklerde fark ters yönde (+0,046) ama 0'dan ayrı değil. %20'de geri dönen 224 AA kadının ≈ 75'i işaretleniyor. Caucasian kadınlarla aynı recall olsaydı ≈ 93 olurdu, yani ≈ 18 yüksek riskli AA kadın takip araması almıyor. Genel tabloda kadın ve erkeklerdeki ters yönlü farklar birbirini götürdüğü için bu görünmüyordu.
- **Ne kadar güvenilir:** yön %20 ve %30'da aynı, %10'da zayıf (−0,023). Kesişim etkisi %30'da 0'dan ayrı, %20'de sınırda (üst uç 0,007). Çok sayıda aralık hesaplandı (her biri tek başına %5 hata payı taşıyor), bu yüzden bu bir **güçlü ipucu**, kanıtlanmış bir etki değil. Raporda bu şekilde yazılmalı.
- **Kalibrasyonla birlikte:** model AA kadınların ortalama riskini biraz fazla tahmin ediyor (`calib_gap` 0,013, aralık 0'dan ayrı), ama geri dönenleri daha az yakalıyor. Yani bu grupta skor ortalamada yüksek, ama geri dönen ile dönmeyeni daha kötü ayırıyor. Proposal'daki allocative zarar tam olarak bu: yüksek riskli AA kadınlar daha az takip araması alır.
- **race × age:** 30–60 ve 60+ içinde race farkları küçük, aralıklar geniş, kesişim etkisi yok. <30 hücreleri bir şey söyleyemeyecek kadar küçük.
- **Küçük gruplar:** kesişimde AA ve Caucasian dışındaki hücrelerin hepsi küçük. Proposal'daki quality-of-service zararı bu veriyle ne doğrulanabiliyor ne dışlanabiliyor. Bu, bölüm 8'deki "test edemediklerimiz" listesine girmeli.
- **Mitigation için anlamı (Adım 5, ThresholdOptimizer):** ThresholdOptimizer yalnızca race'e göre eşik ayarlarsa AA erkekleri ve AA kadınları aynı yöne iter, kadınlardaki farkı kapatırken erkeklerdeki farkı büyütebilir. Mitigation sonrası tabloda kesişimsel farklar da raporlanmalı.

---

## Adım 4c: Yalnızca ilk yatış karşılaştırması (22 Aralık 2026, tamamlandı)

Kod: `src/first_only.py` (`python -m src.first_only`). Notebook: `notebooks/05_first_only.ipynb`. Çıktı: `data/test_predictions_first_only.csv`. **Ana model ve `data/test_predictions.csv` değişmedi.**

Proposal bölüm 2: ölüm/hospice yatışlarını çıkarıyoruz ve "we will compare this with keeping only each patient's first encounter, as Strack et al. did".

**Kararlar (Buse kabul etti, 22 Aralık; proposal karşılaştırmanın nasıl yapılacağını belirtmiyor):**
1. **Aynı hastalar:** ana analizin hasta bölmesi korunuyor, her kümenin içinde yalnızca hastanın ilk yatışı tutuluyor. Böylece ilk-yatış test seti, ana test setinin bir alt kümesi (aynı 13.951 hasta). Veriyi baştan yeniden bölseydik test setine başka hastalar düşerdi ve farkın nereden geldiği anlaşılmazdı.
2. **"İlk yatış"** = ölüm/hospice ve gender filtrelerinden sonra kalan yatışlar içinde en küçük `encounter_id` (`data.clean(first_only=True)`). Filtreler önce, ilk yatış seçimi sonra uygulanıyor. Gerekçe: böylece ilk-yatış verisi ana verinin tam bir alt kümesi olur ve iki analiz aynı dışlama kurallarıyla yapılır. Ölüm/hospice ile biten yatışın etiketi anlamsız olduğu için, filtre sonra uygulansaydı bazı hastalar ilk yatışları atıldığı için tamamen kaybolurdu. Veride tarih yok, bu yüzden `encounter_id`'nin zamanla arttığı **varsayılıyor**. Bu bir varsayım, veri setinin belgelerinde doğrulanmadı; raporda kısıtlar arasında yazılmalı.
3. **Aynı pipeline**, eşikler (%10/20/30) ilk-yatış val setinde yeniden seçiliyor.
4. **Üç ayar karşılaştırılıyor (proposal'da yok, öneri):** A = ana model, tüm test yatışları (Adım 2–4); B = ana model, yalnızca ilk-yatış test satırları; C = ilk-yatış modeli, ilk-yatış test satırları. A ile B arasındaki fark **kimin değerlendirildiğinden**, B ile C arasındaki fark **eğitim verisinden** geliyor.

Not: ilk-yatış verisinde `glimepiride-pioglitazone` sütunu sabit kaldığı için `clean` onu da düşürüyor. Etkisi yok.

**Veri:**

| | Yatış (train / val / test) | Pozitif oranı (train / val / test) |
|---|---|---|
| Tüm yatışlar | 59.605 / 19.868 / 19.867 | 0,114 / 0,114 / 0,114 |
| İlk yatışlar | 42.043 / 13.993 / 13.951 | 0,091 / 0,090 / 0,088 |

Pozitif oranı düşüyor, çünkü tekrar tekrar yatan (ve sık geri dönen) hastalar artık bir kez sayılıyor.

**Model başarısı (test):**

| Ayar | ROC-AUC | PR-AUC | Pozitif oranı | %20'de recall | %20'de precision |
|---|---|---|---|---|---|
| A. ana model, tüm yatışlar | 0,663 | 0,220 | 0,114 | 0,384 | 0,222 |
| B. ana model, ilk yatışlar | 0,637 | 0,158 | 0,088 | (0,231)* | (0,201)* |
| C. ilk-yatış modeli, ilk yatışlar | 0,633 | 0,155 | 0,088 | 0,360 | 0,163 |

\* B ana modelin eşiğini kullandığı için ilk yatışların yalnızca %10'unu işaretliyor. Recall ve precision'ı C ile karşılaştırılamaz, yalnızca ROC-AUC ve PR-AUC karşılaştırılır.

**Fairness farkları (recall farkı [%95 aralık]):**

| Fark | Eşik | A | B | C |
|---|---|---|---|---|
| AA − Caucasian | %20 | −0,024 [−0,086, 0,038] | −0,026 [−0,087, 0,039] | −0,050 [−0,121, 0,020] |
| AA − Caucasian | %30 | −0,005 [−0,063, 0,059] | −0,062 [−0,133, 0,007] | −0,071 [−0,145, 0,001] |
| Female içinde AA − Caucasian | %20 | **−0,082 [−0,164, −0,004]** | **−0,088 [−0,164, −0,005]** | −0,076 [−0,177, 0,019] |
| Female içinde AA − Caucasian | %30 | −0,076 [−0,155, 0,001] | **−0,121 [−0,211, −0,023]** | **−0,106 [−0,204, −0,002]** |
| Kesişim etkisi (Female − Male race farkı) | %20 | −0,128 [−0,251, 0,007] | **−0,146 [−0,270, −0,012]** | −0,058 [−0,199, 0,097] |
| Female − Male | %20 | 0,030 [−0,016, 0,079] | 0,034 [−0,012, 0,079] | 0,034 [−0,017, 0,089] |
| 60+ − 30–60 | %10 | −0,003 [−0,059, 0,055] | **0,065 [0,026, 0,103]** | **0,132 [0,086, 0,179]** |
| 60+ − 30–60 | %20 | 0,024 [−0,034, 0,086] | **0,109 [0,056, 0,160]** | **0,199 [0,138, 0,254]** |
| 60+ − 30–60 | %30 | **0,068 [0,012, 0,131]** | **0,151 [0,090, 0,212]** | **0,206 [0,139, 0,275]** |

Kalın: aralık 0'ı içermiyor. FPR farkı, AA − Caucasian, C'de %20: −0,039 [−0,055, −0,022]. Tüm eşikler: `python -m src.first_only`.

**Yorum:**
- **Başarı düşüşünün kaynağı:** B ve C neredeyse aynı (ROC-AUC 0,637 ve 0,633). Yani düşüş eğitim verisinden değil, **kimin değerlendirildiğinden** geliyor. İlk yatışı tahmin etmek daha zor, çünkü önceki yatış geçmişi az (modelin en güçlü girdisi `number_inpatient`). Ana modelin 0,663'lük ROC-AUC'u kısmen tekrar yatan, tahmini kolay hastalardan geliyor. Bu, bölüm 3'te (baseline) dürüst değerlendirme için yazılmalı.
- **Race:** AA − Caucasian recall farkı her ayarda negatif ve aralığı 0'ı içeriyor; C'de biraz büyüyor (−0,050). C'de FPR farkı da negatif ve 0'dan ayrı. Yani ilk-yatış modelinde AA hastalar genel olarak daha az işaretleniyor.
- **AA kadınlar (Adım 4b bulgusu):** kadınlar içindeki race farkı **her ayarda ve her eşikte negatif** (−0,07 ile −0,12 arası, %20 ve %30'da). Ama C'de %20'de aralığı 0'ı içeriyor. Bulgunun yönü veri seçimine göre değişmiyor, gücü değişiyor. Raporda yine "güçlü ipucu" olarak yazılmalı.
- **Yaş (en büyük değişiklik):** 60+ − 30–60 recall farkı A'da 0,024 iken C'de 0,199. İlk yatışlarda 30–60 yaş hastalar çok daha sık kaçırılıyor. Olası açıklama: tüm yatışlarda 30–60 yaştaki sık yatan hastalar `number_inpatient` sayesinde kolay yakalanıyor; ilk yatışta bu bilgi olmadığı için model yaşa daha çok dayanıyor ve yaşlıları işaretliyor. **Yaş bulgusu veri seçimine bağlı**; raporda bu açıkça yazılmalı.
- **Gender:** belirgin bir değişiklik yok.
- **Hangi sonuç ana sonuç:** ana analiz tüm yatışlarla kalıyor (proposal'daki ana tanım). İlk-yatış sonuçları bölüm 3 ve 4'te duyarlılık analizi olarak raporlanır.

---

## Mitigation hazırlığı: kapasite kararı K2 (29 Aralık 2026)

**Soru:** gruplara ayrı eşik verildiğinde toplam kaç hasta işaretlenir ve sonuç ana modelle nasıl adil karşılaştırılır? Fairlearn `ThresholdOptimizer` recall'ları eşitlerken toplam işaretleme oranını %20'de tutmuyor. Varsayılan hedefi doğruluk (accuracy) olduğu için, %11 pozitif oranında çok az hasta işaretleyebilir; başka bir hedefle çok daha fazla. Oran değişirse "recall arttı" sonucu mitigation'dan değil, daha çok hasta işaretlenmesinden gelebilir; hastanenin kapasitesi ise aynı.

**Karar (Buse, 29 Aralık): ikisi birden yapılıp karşılaştırılacak.**
1. **Fairlearn `ThresholdOptimizer`** (proposal bölüm 5'teki araç, Hardt et al. 2016), `constraints="true_positive_rate_parity"`, val tahminlerine fit edilir, test bir kez. Sonuç **işaretlenen hasta oranı ve sayısıyla birlikte** raporlanır.
2. **Kapasite sabit (%20) grup eşikleri (proposal'dan küçük sapma: Fairlearn aracı değil, kendi kodumuz).** Grup başına eşikler val'de, grupların recall'ı eşit olacak ve toplam işaretleme oranı %20 kalacak şekilde aranır; test bir kez. Gerekçe: projenin sorusu "aynı kaynakla daha adil dağıtım mümkün mü?"; ana modelle birebir karşılaştırma ancak aynı kapasitede yapılabilir. Yöntem yine Hardt et al.'ın grup bazlı eşik fikri; yalnızca kapasite kısıtı ekleniyor.
- Raporda iki sonuç ana modelle yan yana: recall farkları (race, Pooled grup, race × gender), genel recall/precision, işaretlenen hasta sayısı, grup içi kalibrasyon (Kleinberg trade-off'u).
- Gruplar: 4 grup (AA, Caucasian, Pooled (Asian+Hispanic+Other), Unknown), Adım 3, madde 2, "Grup kullanım kuralı".
- **Reweighing için de geçerli:** yeniden eğitilen modelde de eşik val'de "en riskli %20" kuralıyla seçilir, kapasite kendiliğinden korunur.

**Ek karar (Buse, 29 Aralık): ThresholdOptimizer ayarları.**
- **`objective="balanced_accuracy_score"`** (varsayılan `accuracy_score` yerine). Gerekçe: pozitif oranı %11. Accuracy'yi en yüksek yapmanın yolu neredeyse kimseyi işaretlememek; o zaman tüm grupların recall'u ≈ 0 olur ve kısıt "eşit" görünür ama sonuç işe yaramaz. `true_positive_rate` hedefi ise tersine herkesi işaretlemeye kayar. Balanced accuracy, recall ile (1 − FPR) ortalaması olduğu için iki hatayı dengeler ve %11 pozitif oranında anlamlı bir eşik verir.
- **`random_state=42`.** Fairlearn bazı gruplarda iki eşik arasında rastgele seçim yapabilir (aynı skorlu iki hastadan biri işaretlenip diğeri işaretlenmeyebilir). Seed sonucu tekrarlanabilir yapar. Bu rastgeleliğin bireysel adalet sorunu raporda tartışılır; kapasite sabit sürümde rastgelelik yoktur.
- **Kapasite sabit sürümün yöntemi:** ortak bir hedef recall `r` için her grupta recall'u `r`'ye ulaştıran eşik val'de bulunur; `r`, toplam işaretleme oranı %20 olana kadar ikili aramayla ayarlanır.

---

## Adım 5a: Grup bazlı eşikler, A6 (29 Aralık 2026, tamamlandı)

Kod: `src/mitigation.py` (`python -m src.mitigation`). Notebook: `notebooks/06_mitigation.ipynb` (reweighing, A5, aynı notebook'a eklenecek). Çıktı: `data/test_predictions_threshold.csv` (baseline + iki yeni karar sütunu: `flag_to`, `flag_cap20`). Figür: `figures/step5_threshold_mitigation.png`. **Model ve `data/test_predictions.csv` değişmedi.**

**Uygulama kararları:**
- **Model yeniden eğitilmedi; kaydedilen skorlar kullanıldı.** Fairlearn'e, tahmini kaydedilmiş skorun kendisi olan boş bir "model" verildi (`prefit=True`). Gerekçe: eşik yöntemi modelin skorunu değiştirmez, yalnızca kararı değiştirir; aynı skorla çalışmak önce/sonra karşılaştırmasını birebir yapar ve test'in tekrar skorlanmasını önler.
- **Eşikler val'de seçildi, test bir kez.** Adım 2'deki kuralla aynı.
- **Gruplar: 4 grup (`race_pooled`).** Adım 3 "grup kullanım kuralı". Asian, Hispanic ve Other aynı eşiği paylaşır.
- **Kontrol:** baseline satırları Adım 3 ve 4a'daki sayılarla birebir aynı.

**Val'de (eşiklerin seçildiği yer):**
- ThresholdOptimizer hastaların %39,4'ünü işaretledi (kapasitenin yaklaşık iki katı). Gruplarda iki eşik arasında rastgele seçim yapıyor (eşikler 0,089–0,120).
- Kapasite sabit: ortak hedef recall 0,383; eşikler AA 0,1450, Caucasian 0,1419, Pooled 0,1440, Unknown 0,1252 (baseline tek eşik 0,1424). Eşikler neredeyse aynı, yalnızca Unknown'ınki belirgin düşük.
- **Önemli:** val'de baseline recall AA 0,408, Caucasian 0,382, Pooled 0,392, Unknown 0,308. Yani val'de AA − Caucasian farkı test'tekinin **ters işaretli** (+0,026'ya karşı −0,024).

**Test sonuçları (%95 CI, hasta bazında bootstrap):**

| | İşaretlenen | Genel recall | Precision | FPR |
|---|---|---|---|---|
| Baseline (en riskli %20) | 3.905 | 0,384 | 0,222 | 0,173 |
| ThresholdOptimizer | 7.840 | 0,604 | 0,174 | 0,368 |
| Kapasite sabit %20 | 3.919 | 0,385 | 0,222 | 0,173 |

| Recall farkı | Baseline | ThresholdOptimizer | Kapasite sabit |
|---|---|---|---|
| AA − Caucasian | −0,024 [−0,086, 0,038] | −0,039 [−0,096, 0,024] | −0,038 [−0,098, 0,024] |
| Pooled − Caucasian | −0,110 [−0,227, 0,004] | −0,043 [−0,165, 0,064] | **−0,124 [−0,236, −0,011]** |
| Female − Male | 0,030 [−0,016, 0,079] | 0,027 [−0,016, 0,071] | 0,031 [−0,016, 0,079] |
| 60+ − 30-60 | 0,024 [−0,034, 0,086] | **0,092 [0,038, 0,154]** | 0,028 [−0,030, 0,093] |
| Kadınlarda AA − Caucasian | **−0,082 [−0,164, −0,004]** | **−0,087 [−0,170, −0,012]** | **−0,099 [−0,180, −0,017]** |

Grup recall'u (baseline → ThresholdOptimizer → kapasite sabit): AA 0,371 → 0,572 → 0,359; Caucasian 0,395 → 0,611 → 0,397; Pooled 0,284 → 0,568 → 0,273; Unknown 0,243 → 0,676 → 0,378. FPR farkları ThresholdOptimizer'da netleşti (AA − Caucasian −0,034 [−0,057, −0,011]; 60+ − 30-60 0,146 [0,128, 0,165]).

**Yorum:**
1. **ThresholdOptimizer adaleti değil kapasiteyi artırdı.** Her grubun recall'u yükseldi, çünkü iki kat hasta işaretlendi; ama ırk farkları kapanmadı, yaş farkı ise büyüdü. Precision 0,222'den 0,174'e düştü: fazladan her 100 aramanın yalnızca ~13'ü tekrar yatacak birine gidiyor (fazladan 3.935 işaretle 498 ek hasta bulundu). K2'de "recall artışı daha çok işaretlemeden gelebilir" endişesi doğrulandı.
2. **Kapasite sabit sürüm test'te farkları kapatmadı.** Val'de tüm grupların recall'u 0,383'e eşitlendi; test'te AA farkı aynı kaldı, Pooled farkı biraz büyüyüp 0'ı dışlar hale geldi. Yalnızca Unknown iyileşti (0,243 → 0,378).
3. **Neden aktarılmadı?** Val'de gruplar zaten birbirine yakındı ve farkın işareti test'tekinin tersiydi. Eşikler neredeyse aynı kaldı. Test'teki tek-özellik farkları büyük ölçüde örneklem gürültüsü (Adım 4a'da da aralıklar 0'ı içeriyordu); başka bir örneklemde öğrenilen eşik bu gürültüyü düzeltemez. Bu, raporda önemli bir sonuç: **güven aralığı olmadan bakılsaydı, mitigation "işe yaramadı" ya da "işe yaradı" diye yanlış okunabilirdi.**
4. **Kesişimsel fark kaldı.** Eşikler yalnızca ırka göre; kadınlarda AA − Caucasian farkı iki sürümde de duruyor (hatta biraz büyüdü). Grup bazlı eşik, kullanılmayan bir alt grubun (ırk × cinsiyet) farkını düzeltmez.
5. **Kalibrasyon değişmedi**, çünkü skorlar aynı; Kleinberg trade-off'u (A7) asıl reweighing'de (skor değişir) incelenecek.
6. **Karar anında ırk kullanımı:** iki sürüm de karar anında hastanın ırkını kullanıyor; ThresholdOptimizer ayrıca aynı skorlu iki hastaya rastgele farklı karar verebiliyor. Hukuki ve klinik sorunları raporda tartışılacak (proposal bölüm 5; EU AI Act ve KVKK için `docs/governance.md`).

---

## Adım 5b: Reweighing, A5 (29 Aralık 2026, tamamlandı)

Kod: `src/reweighing.py` (`python -m src.reweighing`). Notebook: `notebooks/06_mitigation.ipynb`, 2. bölüm. Çıktı: `data/test_predictions_reweighed.csv`. Figür: `figures/step5_reweighing_reliability.png`. Proposal iş planında Ahmet'in işi; Ahmet izin verdiği için Buse yaptı, Ahmet gözden geçirecek. **Ana model ve `data/test_predictions.csv` değişmedi.**

**Uygulama kararları:**
- **Ağırlık:** `w(g, y) = P(g)·P(y) / P(g, y)` (Kamiran & Calders 2012), yalnızca train'de hesaplandı. Gerekçe: proposal'daki yöntem; test/val bilgisi eğitime sızmaz.
- **Gruplar: 4 grup (`race_pooled`).** Adım 3 "grup kullanım kuralı". Irk yalnızca ağırlık için kullanıldı, model girdisi değil (fairness through unawareness korunur).
- **Aynı split, seed ve pipeline.** Ölçekleyici ve one-hot encoder ağırlıksız fit edildi; ağırlık yalnızca lojistik regresyona verildi (`clf__sample_weight`). Gerekçe: karşılaştırmada değişen tek şey ağırlık olsun.
- **Eşik yine val'de "en riskli %20"** (K2): kapasite korunur.
- **Kontrol:** tüm ağırlıklar 1 iken yeniden eğitim Adım 2'nin test skorlarını birebir üretti (en büyük fark 0,0).

**Ağırlıklar (train):**

| Grup | Train'de tekrar yatış oranı | w(y=0) | w(y=1) |
|---|---|---|---|
| AA | 0,118 | 1,004 | 0,968 |
| Caucasian | 0,115 | 1,001 | 0,991 |
| Pooled | 0,096 | 0,981 | 1,183 |
| Unknown | 0,082 | 0,965 | 1,392 |

**Test sonuçları (%20, %95 CI):**
- ROC-AUC 0,663, PR-AUC 0,220, Brier 0,097, recall 0,384: üç basamağa kadar aynı. Precision 0,222 → 0,221; işaretlenen 3.905 → 3.929.
- 19.867 karardan yalnızca **110'u değişti** (67 yeni işaret, 43 kaldırıldı; 87'si Caucasian, 17'si AA). Skorların korelasyonu 0,9994.
- AA − Caucasian recall farkı −0,024 → −0,019 [−0,080, 0,043]; kadınlarda AA − Caucasian −0,082 → **−0,087 [−0,168, −0,005]**; Pooled − Caucasian −0,110 → **−0,122 [−0,235, −0,009]**; F − M 0,025; 60+ − 30-60 0,033.
- Grup içi kalibrasyon farkı (`calib_gap`) hiçbir grupta değişmedi; AA kadınlardaki fazla tahmin 0,013 [0,003, 0,025] olarak kaldı.

**Yorum:**
1. **Reweighing burada neredeyse hiçbir şey değiştirmedi.** Yöntem, eğitim verisinde etiketi gruptan bağımsız yapar, yani grupların tekrar yatış oranlarını eşitler. AA ve Caucasian'ın oranları zaten neredeyse aynı (0,118 ve 0,115), bu yüzden ağırlıklar ≈ 1. Düzeltecek bir şey yok.
2. **Küçük gruplar daha büyük ağırlık aldı ama etkisi olmadı**, çünkü ırk model girdisi değil: model bu gruplara ancak vekil (proxy) özellikler üzerinden tepki verebilir; gruplar da küçük. Pooled farkının 0'ı dışlaması, 88 pozitifli bir grupta birkaç kararın değişmesinin etkisi; mitigation'ın bir sonucu olarak yorumlanmamalı.
3. **Yöntem ile metrik uyuşmuyor:** reweighing etiket–grup bağımsızlığını hedefler (demographic parity'ye yakın); bizim ana metriğimiz equal opportunity (recall farkı). Taban oranlar zaten eşitse bu yöntem recall farkına dokunmaz. Raporda önemli bir ders olarak yazılacak.
4. **Kleinberg trade-off'u görülmedi**, çünkü skorlar neredeyse değişmedi; kalibrasyon bozulmadı ama adalet de iyileşmedi.
5. **Üç yöntemin ortak sonucu (A7'ye girdi):** hiçbiri AA − Caucasian farkını ya da kadınlardaki farkı kapatmadı. ThresholdOptimizer yalnızca kapasiteyi iki katına çıkararak tüm recall'ları yükseltti. Test'teki tek-özellik farklarının çoğu gürültü düzeyinde; kesişimsel fark ise yalnızca ırka göre çalışan yöntemlerin göremediği bir alt grupta.

---

## Privacy testi hazırlığı: membership inference yöntemi K4 (29 Aralık 2026)

Proposal "membership-inference test ... run only on our own model" diyor, yöntemi belirtmiyor (**proposal'da yok**, aşağıdaki seçimler bizim).

**Karar (Buse, 29 Aralık):**
1. **Üye / üye olmayan:** üyeler train yatışları, üye olmayanlar test yatışları. Split hasta bazında olduğu için bir hastanın yatışları hep aynı tarafta.
2. **Ana saldırı: loss/güven eşiği** (Yeom et al. 2018). Modelin bir hastadaki kaybı düşükse "eğitimdeydi" tahmini. Ek model gerekmez, yorumu kolay.
3. **Güçlü saldırı: LiRA** (Carlini et al. 2022). Modelin kopyaları (gölge modeller, ilk ayar 16) hastaların rastgele yarılarıyla, hasta bazında eğitilir; her hasta için "eğitimdeyken" ve "değilken" skor dağılımı çıkar; asıl modelin skoru hangisine benziyorsa o tahmin edilir. Gerekçe: basit saldırı herkese aynı eşiği uygular, doğal olarak kolay tahmin edilen hastaları yanlışlıkla "üye" sayar; LiRA her hastayı kendi zorluğuna göre değerlendirir. LR birkaç saniyede eğitildiği için yapılabilir. Basit saldırının "risk yok" sonucu tek başına zayıf kanıt olurdu.
4. **Ölçüler:** saldırı AUC'si, advantage (TPR − FPR) ve **düşük yanlış alarm oranında yakalanan üye oranı** (TPR @ FPR %1 ve %0,1; Carlini et al.'ın önerdiği ölçü).
5. **Grup bazında:** raporlama kuralına göre 6 race grubu + Pooled ek satırı, gender ve yaş bandı; küçük gruplar daha açık olabilir. Küçük hücreler yine işaretli.
6. **Beklenti (önceden yazılıyor):** model basit (175 girdi), veri büyük, train ve test ROC-AUC neredeyse aynı (0,669 / 0,663); saldırıların şansa (AUC ≈ 0,5) yakın çıkması bekleniyor.
7. **Ek robustness kanıtı (rapor bölüm 6):** Adım 4c'deki ilk-yatış sonucu bir **dağılım kayması (distribution shift)** testi olarak da yorumlanacak: aynı model yalnızca ilk yatışlarda (A → B) ROC-AUC 0,663 → 0,637, yaş recall farkı (60+ − 30–60, %20 eşiği) 0,024 → 0,109 [0,056, 0,160]. Not: eşik sabit kaldığı için B'de yatışların yalnızca %10'u işaretleniyor. (Düzeltme, 2 Ocak 2027: önceden 0,199 yazıyordu; o değer yeniden eğitilen C modeline ait.) Yeni analiz değil, var olan sonucun ek yorumu; proposal'a aykırı değil.
8. **Test edilemeyenler (bölüm 8'e):** zaman kayması (veride tarih yok), hastane kayması (hastane kimliği yok), Türkiye verisine taşıma (veri yok).

---

## Açıklamalar hazırlığı: faithfulness yöntemi K5 (29 Aralık 2026)

Proposal (iş planı 6. hafta, Ahmet): "SHAP explanations; faithfulness check". Faithfulness yöntemi belirtilmemiş (**proposal'da yok**, aşağıdaki seçimler bizim). Karar Buse tarafından alındı; B1–B2 Ahmet'in işi olduğu için **Ahmet'in onayı bekleniyor**.

**Karar (Buse, 29 Aralık): üç yöntem birlikte.**
1. **SHAP** (Lundberg & Lee 2017; proposal'daki yöntem). Yerel: örnek hastalar (doğru pozitif, kaçırılan pozitif, mümkünse farklı gruplardan). Global: ortalama |SHAP|. One-hot sütunlar özellik başına toplanarak yorumlanır (ör. `medical_specialty`'nin 70'ten fazla sütunu tek özellik). Irkla bağlantılı olabilecek özelliklere (`payer_code`, `admission_source_id`) ayrıca bakılır (Adım 1, madde 5'teki proxy uyarısı).
2. **Deletion testi (asıl faithfulness testi).** Her örnek hastada SHAP'ın o hasta için en önemli dediği k özellik nötr değere (train ortalaması / referans) çekilir, skor değişimi ölçülür; aynı sayıda rastgele özellik çekmekle karşılaştırılır. SHAP'ın önemli dediği özellikler skoru rastgelelerden belirgin şekilde daha çok değiştiriyorsa açıklama faithful sayılır. Gerekçe: açıklamanın gerçekten skoru belirleyen özellikleri gösterip göstermediğini doğrudan test ediyor; etiket gerektirmiyor.
3. **Permutation importance (yöntemler arası uyum, ek; proposal'da yok).** Test setinde her özellik hastalar arasında karıştırılır, ROC-AUC düşüşü ölçülür; çıkan global sıralama SHAP'ın global sıralamasıyla karşılaştırılır (ör. ilk 10'daki örtüşme, sıra korelasyonu). Uyum açıklamalara güveni artırır; çelişki raporda tartışılır ("disagreement problem", Krishna et al. 2022).
- **Not:** model doğrusal olduğu için SHAP değerleri büyük ölçüde katsayılardan hesaplanabiliyor; "SHAP modele sadık mı" sorusunun cevabı neredeyse kesin evet. Bu yüzden deletion ve permutation sonuçları, özellikle ilişkili özellikler ve one-hot grupları açısından yorumlanmalı. Katsayı karşılaştırması ve kararlılık testi (bootstrap ile yeniden eğitim) isteğe bağlı ek olarak kalıyor.

---

## Adım 6a: SHAP ve faithfulness, B1–B2 (30 Aralık 2026, tamamlandı; Buse gözden geçirecek)

Kod: `src/explain.py` (`python -m src.explain`). Notebook: `notebooks/07_explanations.ipynb`. Figürler: `figures/step6_shap_global.png`, `step6_shap_local.png`, `step6_deletion.png`. Yöntem: K5 (yukarıda). **Ana model, eşik ve kaydedilen tahminler değişmedi.**

**Uygulama kararları:**
1. **Model aynı split, seed ve pipeline ile yeniden eğitildi**, çünkü açıklama için modelin kendisi gerekiyor. Test skorları kaydedilenlerle birebir aynı (en büyük fark 0,0; kodda `assert` var).
2. **SHAP log-odds ölçeğinde**, arka plan train seti. One-hot sütunlar özellik başına toplanıyor. Kontrol: SHAP kütüphanesinin değerleri `katsayı × (değer − train ortalaması)` ile birebir aynı.
3. **Silme testinde nötr değer: ham veride train medyanı (sayısal) / en sık kategori (kategorik).** K5 "train ortalaması / referans" diyordu. Ortalama kullanılsaydı test döngüsel olurdu: doğrusal modelde skor değişimi tanım gereği SHAP değerinin kendisine eşit çıkar.
4. **Dört karşılaştırma:** hastaya özel SHAP top-k; herkes için aynı global top-k; nötr olmayan özelliklerden rastgele k; tüm özelliklerden rastgele k. Sonuncusu fazla kolay, çünkü çoğu özellik (verilmeyen ilaçlar) zaten nötr.
5. **Yerel örnekler elle seçilmedi:** her kategoride skoru kategori medyanına en yakın hasta.
6. **Ek analiz (proposal'da ve K5'te yok):** kadınlarda AA − Caucasian ortalama log-odds farkının özelliklere ayrılması. Gerekçe: ana bulgumuzu (Adım 4b) açıklamalara bağlıyor.

**Global (test):**

| Özellik | Ort. \|SHAP\| | ROC-AUC düşüşü | SHAP sırası | Permutation sırası |
|---|---|---|---|---|
| `number_inpatient` | 0,215 | 0,059 | 1 | 1 |
| `discharge_disposition_id` | 0,199 | 0,041 | 2 | 2 |
| `payer_code` | 0,077 | 0,003 | 3 | 8 |
| `medical_specialty` | 0,077 | 0,006 | 4 | 3 |
| `diag_1` | 0,072 | 0,003 | 5 | 7 |

İlk 10'da 8 ortak özellik; sıra korelasyonu (Spearman) tüm özelliklerde 0,78, SHAP'ın ilk 10'unda 0,67.

**Silme testi (ortalama |log-odds değişimi|):**

| k | SHAP top-k | Global top-k | Rastgele, nötr olmayan | Rastgele, hepsi | SHAP / rastgele nötr olmayan [%95] |
|---|---|---|---|---|---|
| 1 | 0,284 | 0,162 | 0,083 | 0,025 | 3,41 [3,33, 3,49] |
| 3 | 0,362 | 0,315 | 0,176 | 0,068 | 2,06 [2,02, 2,09] |
| 5 | 0,379 | 0,331 | 0,241 | 0,102 | 1,57 [1,55, 1,59] |
| 10 | 0,395 | 0,366 | 0,354 | 0,169 | 1,12 [1,11, 1,13] |

**Yorum:**
- **SHAP bu modele sadık.** En önemli dediği özellik silinince skor, nötr olmayan rastgele bir özelliğe göre 3,4 kat, global sıralamaya göre 1,75 kat daha çok değişiyor.
- **k büyüdükçe fark kapanıyor:** hasta başına medyan 12 nötr olmayan özellik var; 10 tanesi silinince rastgele seçim de çoğunu siliyor.
- **Testin gösterdiği sınır:** yatışların %45'inde SHAP'ın en önemli dediği özellik zaten nötr değerinde (%84'ü `number_inpatient = 0`). SHAP "ortalama hastaya göre" açıklıyor; "tipik hastaya göre" bakınca bu hastada olağandışı bir şey yok. Açıklama referansa bağlı ve kullanıcıya hangi referansın kullanıldığı söylenmeli.
- **`payer_code`:** skoru oynatan 3. özellik ama tahmine katkısı çok küçük. En büyük kategorisi "Unknown" (eksik veri) riski artırıyor. İdari bir alan klinik bir neden gibi görünüyor.
- **Kadınlarda AA − Caucasian (tekrar yatanlar):** ortalama log-odds farkı −0,077 [−0,192, 0,034], aralık 0'ı içeriyor. En büyük pay `discharge_disposition_id`: −0,064 [−0,118, −0,006]. AA kadınlar daha sık eve (%66'ya karşı %54), daha az bakım tesisine (SNF; %10'a karşı %18) taburcu ediliyor; model "eve" kodunu düşük risk okuyor. Taburcu yeri kısmen bakıma erişimi yansıtıyorsa skor, az erişimi düşük risk olarak ölçüyor olabilir. **Bu bir hipotez, neden değil**; çok sayıda özellik karşılaştırıldı.
- **Sadık olması doğru olması demek değil:** SHAP modeli açıklar, hastalığı değil; ROC-AUC 0,663.

---

## Adım 6b: Membership inference, C1 (2 Ocak 2027, tamamlandı; Ahmet gözden geçirecek)

Kod: `src/privacy.py` (`python -m src.privacy`). Notebook: `notebooks/08_privacy.ipynb`. Figür: `figures/step6_membership.png`. Çıktı: `data/membership_scores.csv`. Yöntem: K4 (yukarıda). **Ana model, eşik ve kaydedilen tahminler değişmedi.**

**K4'e ek kararlar (Buse kabul etti, 2 Ocak; proposal'da yok):**
1. **Gölge model havuzu: train + val + test hastaları.** Yarısı verinin %50'si eder ve ana modelin eğitim boyutuna (%60) yakındır; yalnızca train + test olsaydı %40'ta kalırdı. Saldırı yalnızca train ve test yatışlarında ölçülüyor.
2. **16 yerine 64 gölge model.** Her hasta tam 32 modelde eğitimde, 32'sinde değil. 16 modelde hasta başına 8 + 8 skor gürültülü kalırdı.
3. **Birim yatış, %95 aralıklar hasta bazında bootstrap** (1.000 tekrar; üye ve üye olmayan hastalar ayrı ayrı çekiliyor).
4. **TPR @ FPR %0,1 yalnızca genel sonuçta** (testte yaklaşık 20 yatış). Gruplarda FPR %1, küçük hücrelerde yalnızca AUC.

**Uygulama ayrıntıları:**
- **Advantage önceden sabit eşikte** ölçülüyor (loss: ortalama eğitim kaybı, Yeom et al.; LiRA: log olabilirlik oranı 0). En iyi eşik aynı veride seçilseydi advantage şansla bile hep 0'dan büyük çıkardı.
- **LiRA'da yatış başına tek varyans** (eğitimde / değil ortak); 32'şer değerden iki ayrı varyans tahmininden daha kararlı.
- **Pozitif kontrol (K4'te yok, ek):** aynı kod, bilerek ezberletilmiş bir modele (2.000 hasta, neredeyse düzenlileştirmesiz) uygulanıyor. Orada da 0,5 çıksaydı ana sonuç hiçbir şey kanıtlamazdı.

**Sonuçlar:**

| | Ana model, loss | Ana model, LiRA | Kontrol, loss | Kontrol, LiRA | Şans |
|---|---|---|---|---|---|
| AUC | 0,504 [0,498, 0,510] | 0,505 [0,500, 0,509] | 0,518 [0,490, 0,544] | **0,589 [0,560, 0,619]** | 0,5 |
| Advantage | 0,001 [−0,006, 0,009] | 0,006 [−0,003, 0,014] | 0,020 [−0,022, 0,060] | **0,098 [0,051, 0,144]** | 0 |
| TPR @ FPR %1 | 0,010 [0,008, 0,012] | 0,010 [0,009, 0,012] | 0,008 [0,002, 0,015] | **0,087 [0,044, 0,125]** | 0,01 |
| TPR @ FPR %0,1 | 0,001 [0,001, 0,002] | 0,001 [0,001, 0,002] | 0,001 [0,000, 0,004] | **0,014 [0,007, 0,050]** | 0,001 |

Kalın: aralık şans değerini içermiyor. Üye 59.605, üye olmayan 19.867 yatış.

**Yorum:**
- **Ana modelde ölçülebilir bir sızıntı yok;** bütün aralıklar şans değerini içeriyor. LiRA AUC'sinin alt sınırı 0,4996, yani sınırda; ama aralığın üst ucu (0,509) bile pratikte çok küçük. K4'teki beklentiyle uyumlu.
- **Basit saldırı kontrolde de başarısız.** Yalnızca onu kullansaydık "risk yok" demek zayıf kanıt olurdu; LiRA eklemenin gerekçesi doğrulandı.
- **Gruplar:** hiçbir grup öne çıkmıyor. Küçük gruplarda aralıklar geniş (Asian, LiRA 0,483 [0,415, 0,546]); orada yalnızca güçlü bir sızıntı dışlanabiliyor. "Küçük gruplar daha güvenli" denemez.
- **Saldırgan varsayımı:** hastanın kaydını ve gerçek sonucunu biliyor, benzer veriye sahip.
- **Kısıtlar (bölüm 8'e):** bu bir gizlilik garantisi değil. Katsayıları gören saldırgan, attribute inference ve yeniden kimliklendirme test edilmedi. Tek eğitilmiş model var; aralıklar eğitim rastgeleliğini içermiyor.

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

## Yönetişim: EU AI Act (22 Aralık 2026, taslak)

Taslak: `docs/governance.md` (İngilizce, rapor bölüm 7). Yasa metni artificialintelligenceact.eu'dan okundu (22 Aralık), Digital Omnibus değişiklikleri dahil. "To check" maddeleri EUR-Lex'ten doğrulanacak. KVKK bölümü Ahmet'in (TODO).

**Kararlar / tespitler (Buse, 22 Aralık):**
1. **Yasa Türkiye'de doğrudan uygulanmıyor** (Madde 2: AB pazarı, AB'deki deployer ya da çıktının AB'de kullanılması). Yine de analiz yasaya göre yapılıyor. Gerekçe: en ayrıntılı AI düzenlemesi ve Türkiye için referans; aynı skoru AB hastanelerine satan bir provider tamamen kapsamda olur; ders bunu istiyor. Türkiye'de doğrudan geçerli olan KVKK.
2. **Varsayılan senaryo: devlet hastanesi.** Proposal yalnızca "Turkish hospital" diyor (proposal'da yok, netleştirme). Gerekçe: Annex III 5(a) "public authorities" diyor; özel hastane için sınıflandırma belirsizleşiyor.
3. **Sınıf: yüksek risk** (Madde 6(2) + Annex III 5(a): kamu otoritesinin sağlık hizmeti dahil kamu hizmetlerine uygunluğu değerlendirmesi). Takip araması/ev ziyareti bir sağlık hizmeti, skor kimin alacağını belirliyor. Madde 6(3) istisnası uygulanmıyor: sağlık verisinden risk tahmini profilleme sayılır ve profilleme yapan Annex III sistemi her zaman yüksek risklidir.
4. **Belirsizlikler raporda açıkça yazılacak:** hastane içi önceliklendirmenin "eligibility" sayılıp sayılmadığı; özel hastanede Madde 6(1) + MDR (tıbbi cihaz yazılımı) yolunun tartışmalı olması. Öneri: her hastanede yüksek risk gibi davranmak.
5. **Tarihler:** Annex III yüksek risk yükümlülükleri Digital Omnibus ile **2 Aralık 2027**'ye ertelendi (önceden 2 Ağustos 2026). Madde 86 (açıklama hakkı) 2 Ağustos 2026'dan beri geçerli.
6. **Madde 10(5) silindi, yerine Madde 4a geldi** (önyargı tespiti için özel nitelikli veri işleme koşulları). Bizim ırkı yalnızca audit için kullanmamız bu maddeye bağlanıyor.
7. **Impact assessment Madde 27 FRIA yapısında (a–f)** yazıldı; devlet hastanesi kamu hukuku tüzel kişisi olduğu için FRIA zorunlu. Riskler bizim bulgularımıza bağlandı (AA kadınlar, Pooled grup, etiket yanlılığı, yaş bulgusunun veri seçimine bağlılığı, ABD verisinin Türkiye'ye taşınması).

## Rapor formatı (22 Aralık 2026)

**Değişti (22 Aralık, Buse): iki sütun yok.** Rapor LaTeX'te **tek sütun** yazılacak. Gerekçe: proje tanımı 8–12 sayfa istiyor ve sayfa ölçüsü belirtmiyor; iki sütun sayfaya çok metin sığdırdığı için 8 sayfanın altında kalma riski var. Şablon ayrıntısı sonra seçilecek.

~~**Karar (Buse):** final rapor LaTeX'te, IEEE iki sütun formatında (`IEEEtran`) yazılacak.~~ Proje tanımı dosya formatı belirtmiyor; yalnızca model card ve datasheet'in ekte olmasını istiyor (ekler 8–12 sayfa sınırına sayılmıyor). Model card ve datasheet şimdilik Markdown'da (`docs/`) tamamlanıyor, **en sonda** LaTeX ekine aktarılacak; böylece iki kopya birbirinden ayrışmıyor.

## Sonraki haftalar için notlar

- "Hasta başına yalnızca ilk yatış" karşılaştırması: `data.clean(raw, first_only=True)` hazır, 4. haftada çalıştırılacak.
- Deney fikri (4–5. hafta): `make_features(include_sensitive=True)` ile modeli race ve gender dahil eğitip recall farkının değişip değişmediğine bakmak. ThresholdOptimizer da ırkı karar anında kullandığı için bu, hukuki ve klinik tartışmaya bağlanır.
