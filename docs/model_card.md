# Model Card (draft) — 30-Day Readmission Risk Score for Diabetic Inpatients

*Draft for the progress check, 29 November 2026. Structure follows Mitchell et al. (2019), "Model Cards for Model Reporting". Sections marked **TODO** are completed in later weeks.*

## 1. Model details
- **Developed by:** Buse Koca and Ahmet Faruk Kemal Keskinsoy, CSE 481 (Responsible AI), Gebze Technical University, Fall 2026. Built for a course audit, not for clinical use.
- **Model:** logistic regression (scikit-learn, L2 penalty, `max_iter=1000`, seed 42) inside a pipeline: `StandardScaler` for 9 numeric columns, `OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist")` for 33 categorical columns → 175 inputs. All preprocessing is fitted on the training split only.
- **Output:** a score in [0, 1], read as the probability of readmission within 30 days. **Decision rule:** flag the riskiest 20% of patients; the cut-off (0.1424) was chosen on the validation split.
- **Code:** `src/data.py`, `src/split.py`, `src/model.py`, `src/fairness.py`; notebooks 01–03.

## 2. Intended use
- **Primary use (hypothetical):** at discharge, help care managers and discharge nurses decide which diabetic inpatients get limited follow-up resources (a phone call, a home visit, a transitional-care place).
- **Users:** care managers, discharge nurses, physicians; deployed by hospital management / quality department.
- **Decision support only:** the score ranks patients for follow-up; it does not replace clinical judgement and must not be used to deny care.
- **Out of scope:**
  - use outside the population it was trained on (US hospitals, 1999–2008), e.g. directly in a Turkish hospital, without re-validation;
  - non-diabetic patients, outpatients, or patients discharged to hospice;
  - any decision about insurance, cost or eligibility;
  - reading the score as a diagnosis.

## 3. Factors
- **Groups audited:** race (AfricanAmerican vs Caucasian as the main comparison; Asian, Hispanic, Other and Unknown separately), gender (Female, Male), age band (<30, 30–60, 60+).
- **Race and gender are not model inputs** (fairness through unawareness). Columns such as `payer_code`, `admission_source_id` or `number_emergency` may still act as proxies, which is why the audit uses them.
- Age is a model input (as `age_num`, clinically relevant) and is audited by band.
- **TODO (week 4):** intersectional groups (race × gender, race × age band).

## 4. Metrics
- **Threshold-free:** ROC-AUC, PR-AUC (read against the base rate 0.114), Brier score.
- **At the decision threshold:** recall, precision, FPR, selection rate, confusion matrix; 10% and 30% flag rates as a sensitivity check.
- **Fairness:** recall gap (equal opportunity, main metric — a missed high-risk patient gets no follow-up); within-group calibration (Brier, mean score vs base rate, reliability curves); equalized odds and demographic parity reported only.
- **Uncertainty:** none yet. **TODO (week 4):** bootstrap 95% confidence intervals.

## 5. Training and evaluation data
- **Source:** Diabetes 130-US Hospitals for Years 1999–2008 (Clore et al., 2014; Strack et al., 2014), UCI id 296, CC BY 4.0, de-identified.
- **Preprocessing:** 101,766 encounters → 99,340 after removing death/hospice discharges (2,423) and gender `Unknown/Invalid` (3); 69,987 patients. Target: `readmitted == "<30"` (11.4% positive). `weight` and single-valued columns dropped, `?` → `Unknown`, ICD-9 codes grouped into 9 groups.
- **Split:** 60 / 20 / 20 train / validation / test, grouped by `patient_nbr` (no patient in two splits), stratified by the target.

| Split | Encounters | Patients | Positive rate |
|---|---|---|---|
| Train | 59,605 | 42,043 | 0.114 |
| Validation | 19,868 | 13,993 | 0.114 |
| Test | 19,867 | 13,951 | 0.114 |

- **Datasheet:** `docs/datasheet.md` (Gebru et al., 2021), appendix of the report.

## 6. Quantitative analyses (test split)
**Overall:** ROC-AUC 0.663, PR-AUC 0.220 (base rate 0.114), Brier 0.097. At the top-20% threshold: recall 0.384, precision 0.222, FPR 0.173, selection rate 0.197. Train and validation results are almost the same (no overfitting).

**By group (top-20% threshold; \* = fewer than 50 positives, not interpreted):**

| Group | n | Positives | Recall | FPR | Mean score / base rate |
|---|---|---|---|---|---|
| AfricanAmerican | 3,758 | 407 | 0.371 | 0.172 | 0.115 / 0.108 |
| Caucasian | 14,826 | 1,731 | 0.395 | 0.177 | 0.115 / 0.117 |
| Asian\* | 114 | 11 | 0.182 | 0.126 | 0.101 / 0.096 |
| Hispanic\* | 378 | 43 | 0.395 | 0.158 | 0.111 / 0.114 |
| Other\* | 328 | 34 | 0.176 | 0.122 | 0.102 / 0.104 |
| Unknown race\* | 463 | 37 | 0.243 | 0.092 | 0.093 / 0.080 |
| Female | 10,531 | 1,207 | 0.398 | 0.177 | 0.114 / 0.115 |
| Male | 9,336 | 1,056 | 0.367 | 0.168 | 0.114 / 0.113 |
| Age <30\* | 461 | 36 | 0.417 | 0.075 | 0.093 / 0.078 |
| Age 30–60 | 6,082 | 626 | 0.366 | 0.132 | 0.106 / 0.103 |
| Age 60+ | 13,324 | 1,601 | 0.390 | 0.195 | 0.118 / 0.120 |

**Gaps:** recall AfricanAmerican − Caucasian −0.024; Female − Male +0.030; between the two large age bands 0.024. Without confidence intervals these differences cannot yet be called significant.

**TODO:** confidence intervals (week 4), mitigation before/after (week 5), global and local explanations with a faithfulness check (week 6).

## 7. Ethical considerations
- **Allocative harm:** a group with lower recall gets fewer follow-up calls and visits for the same need.
- **Quality-of-service harm:** small groups (Asian, Other, Unknown race, age <30) have very few positives; their scores are less reliable and the audit cannot measure them well.
- **Label bias (social-system harm):** readmission is only seen if it happened in one of the 130 participating hospitals, so the label partly measures contact with care, not only need (cf. Obermeyer et al., 2019).
- **Sensitive data:** race and health data are special-category personal data under KVKK art. 6; a real deployment needs a legal basis and safeguards. **EU AI Act:** high-risk (Art. 6(2), Annex III point 5(a)) for a public-hospital deployment; required controls and a draft impact assessment in `docs/governance.md`.
- **Privacy:** **TODO (week 6):** membership-inference test on our own model.

## 8. Caveats and recommendations
- Modest discrimination (ROC-AUC ≈ 0.66): flagging 20% of patients still misses about 62% of the patients who are readmitted.
- The data are old (1999–2008) and from the US; coding, care practice and populations differ today and in Turkey.
- One patient can have several encounters; the model uses all encounters except death/hospice. **TODO (week 4):** compare with keeping only each patient's first encounter (Strack et al.).
- The 20% flag rate is a capacity assumption, not a clinical finding; results at 10% and 30% are reported.
- Recommendation for any real use: local re-validation, per-group monitoring of recall and calibration, and a human in the loop.
