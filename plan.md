# Kalan İşler Planı (22 Aralık 2026 → final rapor 8 Ocak 2027)

Bu plan proposal'ın (bölüm 2, 5, 6) ve ders proje tanımının (final rapor bölümleri, notlandırma tablosu) yeniden okunmasıyla hazırlandı. Kararlar `history.md`'ye yazılır, bu dosya yalnızca iş listesi ve takvimdir.

**İş bölümü notu (29 Aralık):** Ahmet, kendi işlerinin (A5, B1–B2, D3–D4, E3) Buse tarafından da yapılabileceğini kabul etti. Aşağıdaki "sahibi" bilgisi proposal'daki dağılımı gösterir; işi kim yaparsa diğeri gözden geçirir.

## Durum özeti

| Proposal haftası | İş | Sahibi | Durum |
|---|---|---|---|
| 1–2 | Veri, temizlik, patient-level split, baseline LR | Buse / Ahmet | ✅ bitti (Adım 1–2) |
| 3 | İlk grup metrikleri, taslak model card, değerlendirme, progress memo | Buse / Ahmet | ✅ bitti (Adım 3) |
| 4 (30 Kas–6 Ara) | Tam fairness audit + kesişimsel görünüm / Bootstrap CI | Buse / Ahmet | ✅ bitti (Adım 4a–4c: CI, kesişim, küçük hücre kararı, ilk yatış; A1–A4) |
| 5 (7–13 Ara) | Threshold mitigation + trade-off grafikleri / Reweighing + önce-sonra tabloları | Buse / Ahmet | 🟡 (A5 ve A6 bitti, 29 Aralık; A7 tartışması rapora yazılacak) |
| 6 (14–20 Ara) | Datasheet + membership inference / SHAP + faithfulness | Buse / Ahmet | 🟡 datasheet taslağı hazır; SHAP ve faithfulness bitti (30 Aralık); membership inference bitti (2 Ocak) |
| 7 (21–27 Ara) | EU AI Act sınıfı + impact assessment / KVKK + paydaş–zarar matrisi | Buse / Ahmet | 🟡 EU AI Act + impact assessment taslağı hazır; KVKK ve paydaş–zarar matrisi yok |
| 8 (28 Ara–3 Oca) | Rapor 1, 4, 7, 8 / Rapor 2–3, 5–6 + README | Buse / Ahmet | ❌ |
| 9 (4–8 Oca) | Düzenleme, figürler / Tüm kodu README'den yeniden çalıştırma | Buse / Ahmet | ❌ |

## Takvim

Kod gerektirmeyen işler (datasheet, EU AI Act, KVKK, paydaş–zarar matrisi) kod işleriyle **paralel** yürür. Bu sayede 17 güne sığıyor.

| Tarih | Buse | Ahmet |
|---|---|---|
| **22–25 Ara** | Kesişimsel analiz (race × gender, race × age); "yalnızca ilk yatış" karşılaştırması; EU AI Act taslağına başla | Bootstrap %95 CI (tüm grup metrikleri ve farklar); val tahminlerini kaydet (aşağıda T1) |
| **26 Ara** | Küçük hücre birleştirme kararı (CI'lar ile birlikte, ortak) | ← ortak |
| **26–29 Ara** | ThresholdOptimizer + trade-off grafikleri; datasheet | Reweighing + önce/sonra tabloları; KVKK + paydaş–zarar matrisi |
| **29–31 Ara** | Membership inference testi; EU AI Act + impact assessment bitir | SHAP (global + yerel) + faithfulness kontrolü |
| **1–4 Oca** | Rapor bölüm 1, 4, 7, 8 | Rapor bölüm 2, 3, 5, 6; README |
| **5–6 Oca** | Çapraz okuma (Ahmet'in bölümleri), figür düzenleme, model card'ı tamamla | Çapraz okuma (Buse'nin bölümleri), temiz ortamda README'den baştan çalıştırma |
| **7 Oca** | Son okuma, sayfa sınırı (8–12), AI kullanım beyanı | ← ortak |
| **8 Oca** | **Teslim** (rapor + kod linki + peer evaluation formu, ikimiz de) | |

8 Ocak sonrası: sunum slaytları (birlikte, 10 dk + 5 dk soru, teknik olmayan "product owner"a hitap eder), sınav için tüm projeyi ikimiz de çalışıyoruz.

---

## İş listesi (detay)

### A. Fairness audit tamamlama (rapor bölüm 4, 20 puan)

- [x] **A1. Bootstrap %95 CI** (22 Aralık, `src/bootstrap.py`, sonuçlar history.md Adım 4a; Ahmet gözden geçirecek). Eski tanım: Test seti üzerinde, grup metrikleri ve farklar (AA − Caucasian, F − M, yaş max − min) için. Ana eşik %20; %10 ve %30 için de. `src/fairness.py`'ye fonksiyon olarak.
- [x] **A2. Kesişimsel görünüm** (22 Aralık, sonuçlar history.md Adım 4b, `notebooks/04_ci_intersectional.ipynb`). Eski tanım: race × gender ve race × age band. Her hücrede n ve pozitif sayısı; küçük hücre kuralı (< 50 pozitif) uygulanır. Proposal: "pool or mark cells that are too small".
- [x] **A3. Küçük hücre kararı** (22 Aralık; ayrı gruplar kalıyor + ek görünüm "Pooled (Asian+Hispanic+Other)", Unknown ayrı; history.md Adım 3 madde 2; Ahmet'in onayı bekleniyor). Eski tanım: İşaretli gruplar: Asian, Hispanic, Other, Unknown, <30. Birleştirilecek mi, yalnızca işaretli mi kalacak.
- [x] **A4. "Yalnızca ilk yatış" karşılaştırması** (22 Aralık, `src/first_only.py`, `notebooks/05_first_only.ipynb`, sonuçlar history.md Adım 4c). Eski tanım: `data.clean(raw, first_only=True)` hazır. Proposal bölüm 2'de taahhüt edilmiş (Strack et al.). Model metrikleri ve ana fairness farkları iki veri sürümünde yan yana.
- [x] **A5. Mitigation 1: Reweighing** (Ahmet). ✅ 29 Aralık, Buse yaptı (Ahmet gözden geçirecek): `src/reweighing.py`, `notebooks/06_mitigation.ipynb` 2. bölüm, sonuçlar history.md Adım 5b. Eski tanım: **⚠ Başlamadan önce Buse'ye sor:** model yeniden eğitilecek (re-training); split, seed ve gruplar birlikte netleştirilmeli (K2 kararlaştırıldı: eşik yine val'de en riskli %20) (bkz. history.md başındaki not). Kamiran & Calders sample weight'leri, yalnızca train'de hesaplanır, `model.fit(..., sample_weight=...)`. Önce/sonra: recall farkı, kalibrasyon, genel PR-AUC/recall.
- [x] **A6. Mitigation 2: ThresholdOptimizer** (Buse). ✅ 29 Aralık: `src/mitigation.py`, `notebooks/06_mitigation.ipynb`, sonuçlar history.md Adım 5a. Eski tanım: Fairlearn, `constraints="true_positive_rate_parity"` (ana metrik equal opportunity olduğu için). Val'de fit edilir, test bir kez. Trade-off grafiği: recall farkı vs. genel recall / precision / işaretlenen hasta sayısı. Irkın karar anında kullanılmasının hukuki ve klinik sorunu tartışılır (proposal bölüm 5).
- [ ] **A7. Trade-off tartışması.** 🟡 Dört sürümün yan yana tablosu notebook 06'nın sonunda, ilk yorum history.md Adım 5b madde 4–5; rapor metni kaldı. Kleinberg et al.: equal opportunity iyileşirken grup içi kalibrasyon ne oldu?

### B. Açıklamalar ve dokümantasyon (rapor bölüm 5, 15 puan)

- [x] **B1. SHAP** (Ahmet). ✅ 30 Aralık: `src/explain.py`, `notebooks/07_explanations.ipynb`, sonuçlar history.md Adım 6a (Buse gözden geçirecek). Eski tanım: Global (ortalama |SHAP|, katsayılarla karşılaştırma) ve yerel (örnek hastalar: bir doğru pozitif, bir kaçırılan pozitif, mümkünse farklı gruplardan). `requirements.txt`'ye `shap` eklenecek.
- [x] **B2. Faithfulness kontrolü** (Ahmet). ✅ 30 Aralık, sonuçlar history.md Adım 6a. Eski tanım: Açıklamaların modeli gerçekten yansıtıp yansıtmadığı. Yöntem kararlaştırıldı (K5): deletion testi + permutation importance ile SHAP sıralamasının karşılaştırılması.
- [x] **B3. Datasheet** (22 Aralık, taslak: `docs/datasheet.md`; iki "To check" maddesi Strack et al. 2014'ten doğrulanacak). Eski tanım: Gebru et al. başlıkları, ek (appendix) olarak.
- [x] **B4. Model card'ı tamamla** (Buse). 🟡 CI, kesişimsel gruplar, pooled grup, EU AI Act özeti ve first-only yazıldı (29 Aralık). Mitigation da yazıldı (29 Aralık). Açıklamalar yazıldı (30 Aralık). MIA yazıldı (2 Ocak). Kalan: son okuma.

### C. Privacy testi (rapor bölüm 6, 10 puan)

- [x] **C1. Membership inference** (Buse). ✅ 2 Ocak: `src/privacy.py`, `notebooks/08_privacy.ipynb`, sonuçlar history.md Adım 6b (Ahmet gözden geçirecek). Eski tanım: Yalnızca kendi modelimize. Train vs. test kayıtları üzerinde saldırı, sonuç AUC/advantage olarak. LR basit ve düzenlileştirilmiş bir model, sonucun şansa yakın çıkması muhtemel; bu da raporlanabilir bir bulgu. Grup bazında da bakılabilir (küçük gruplar daha açık mı?).

### D. Yönetişim (rapor bölüm 7, 10 puan)

- [x] **D1. EU AI Act risk sınıfı + gereken kontroller** (22 Aralık, taslak: `docs/governance.md`; "To check" maddeleri EUR-Lex'ten doğrulanacak). Eski tanım: Türkiye'deki varsayımsal bir hastanede kullanım (proposal etik bölümü). Gerekçeli sınıflandırma ve yüksek risk ise gereken kontroller.
- [x] **D2. Impact assessment** (22 Aralık, taslak: `docs/governance.md` bölüm 4, Madde 27 FRIA yapısında). Eski tanım: Kısa özet.
- [ ] **D3. KVKK noktaları** (Ahmet). Sağlık ve ırk verisi özel nitelikli kişisel veri (md. 6); hukuki dayanak, güvenceler.
- [ ] **D4. Paydaş–zarar matrisi** (Ahmet). Rapor bölüm 2 bunu açıkça istiyor. Proposal bölüm 3'teki paydaşlar × bölüm 4'teki üç zarar, her zararın pipeline'da girdiği aşama.

### E. Rapor ve teslim (8–12 sayfa, ekler hariç)

- [ ] **E0. Rapor formatı (karar, 22 Aralık; değişti: iki sütun yok):** LaTeX, **tek sütun** (şablon sonra seçilecek). Model card (`docs/model_card.md`) ve datasheet (`docs/datasheet.md`) **en son**, Markdown'da tamamlandıktan sonra ek (appendix) olarak LaTeX'e aktarılır; o zamana kadar tek kaynak Markdown dosyaları. Ekler 8–12 sayfa sınırına sayılmıyor.
- [ ] **E1.** Rapor bölümleri: Buse 1, 4, 7, 8; Ahmet 2, 3, 5, 6 (proposal iş planı).
- [ ] **E2.** Bölüm 8 "test etmediklerimiz" listesi dürüst olmalı: tek model, tek veri seti, ABD verisi, etiket = "bakıma erişim" sorunu (Obermeyer), distribution shift test edilmedi vb.
- [ ] **E3.** README: kurulum + tüm adımları baştan çalıştırma komutları (Ahmet, temiz ortamda deneyecek).
- [ ] **E4.** AI kullanım beyanı (ders kuralı, her teslimde).
- [ ] **E5.** Kaynakça: Fairlearn, SHAP, Kamiran & Calders, Hardt et al., Gebru et al., Mitchell et al., veri seti DOI.
- [ ] **E6.** Peer evaluation formu (ikimiz ayrı ayrı, Teams).

### Teknik ön işler

- [x] **T1.** Val tahminleri + gruplar `data/val_predictions.csv`'ye kaydediliyor (22 Aralık), `fairness.load_predictions("val")` ile okunur. Not: reweighing modeli yeniden eğitir; aynı split ve seed kullanılmalı.
- [ ] **T2.** Her yeni adım için ince notebook: `04_ci_intersectional` (hazır), `05_first_only` (hazır), `06_mitigation` (hazır), `07_explanations` (hazır), `08_privacy` (hazır; kurulum hücresiyle başlar; `07_explain_privacy` ikiye ayrıldı, aynı dosyada iki kişi çalışmasın diye).

---

## Karar gerekiyor (proposal'da belirtilmeyen noktalar)

Bunlar ekip olarak karar verilip `history.md`'ye yazılmalı. Önerilerim parantez içinde.

- ~~**K1. Bootstrap ayrıntıları**~~ **Karar verildi (22 Aralık):** 1.000 tekrar, hasta bazında, yüzdelik aralık. Bkz. history.md Adım 4a.
- ~~**K2. ThresholdOptimizer kapasite uyumu:**~~ **Karar verildi (29 Aralık): ikisi birden** (Fairlearn ThresholdOptimizer + kapasite sabit %20 grup eşikleri), yan yana raporlanacak; reweighing'de eşik yine "en riskli %20". Bkz. history.md "Mitigation hazırlığı: kapasite kararı K2". Eski metin: ThresholdOptimizer genel işaretleme oranını %20'de tutmaz. Kapasite varsayımımızla çelişebilir. (Öneri: hem ham sonucu hem de işaretlenen hasta sayısını raporla, karşılaştırmayı aynı kapasitede de göster.)
- ~~**K3. ThresholdOptimizer hangi gruplar için**~~ **Karar verildi (22 Aralık):** 4 race grubu (AA, Caucasian, Pooled (Asian+Hispanic+Other), Unknown). Gerekçe: 6 grupta Asian'ın val'de 19 pozitifi var, eşik rastgele olurdu; her hastaya bir eşik atanabilmeli; race × gender hücreleri çok küçük ve kararda iki hassas özelliği kullanmak hukuken daha tartışmalı. Mitigation sonrası race × gender farkları da raporlanacak (AA erkeklerdeki fark büyüyebilir). Bkz. history.md Adım 3, madde 2, "Grup kullanım kuralı".
- ~~**K4. Membership inference yöntemi**~~ **Karar verildi (29 Aralık):** ana saldırı loss/güven eşiği (Yeom et al. 2018) + güçlü saldırı LiRA (Carlini et al. 2022, 16 gölge model); AUC, advantage, TPR @ düşük FPR; grup bazında. İlk-yatış sonucu bölüm 6'da distribution shift olarak da yorumlanacak. Bkz. history.md "Privacy testi hazırlığı".
- ~~**K5. Faithfulness yöntemi**~~ **Karar verildi (29 Aralık, Ahmet'in onayı bekleniyor):** üç yöntem birlikte: SHAP (proposal), deletion testi (asıl faithfulness testi), permutation importance (yöntemler arası uyum, ek). Bkz. history.md "Açıklamalar hazırlığı".
- **K6. Reweighing hangi özelliğe göre:** race mi, race × label mı? (Kamiran & Calders tanımı grup × etiket ağırlığıdır.) **Gruplar kararlaştırıldı (22 Aralık):** K3 ve K6'da 4 grup (AA, Caucasian, Pooled (Asian+Hispanic+Other), Unknown), raporlamada 6 grup + "Pooled (Asian+Hispanic+Other)" ek satırı. Bkz. history.md Adım 3, madde 2, "Grup kullanım kuralı".

## Proposal'da olmayan, isteğe bağlı

- `make_features(include_sensitive=True)` deneyi (history.md, "Sonraki haftalar" notu). **Proposal'da yok.** Zaman kalırsa ek olarak; kalmazsa bölüm 8'de "test etmediklerimiz"e yazılır.
