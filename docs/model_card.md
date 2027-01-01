# Model Card (draft) — 30-Day Readmission Risk Score for Diabetic Inpatients

*Draft, updated 2 January 2027 with the membership-inference test, on 30 December 2026 with the explanations (SHAP, faithfulness), and on 29 December with the week-4 results (confidence intervals, intersectional groups, first-encounter-only check) and the mitigation results (group thresholds, reweighing). Structure follows Mitchell et al. (2019), "Model Cards for Model Reporting". Sections marked **TODO** are completed in later weeks.*

## 1. Model details
- **Developed by:** Buse Koca and Ahmet Faruk Kemal Keskinsoy, CSE 481 (Responsible AI), Gebze Technical University, Fall 2026. Built for a course audit, not for clinical use.
- **Model:** logistic regression (scikit-learn, L2 penalty, `max_iter=1000`, seed 42) inside a pipeline: `StandardScaler` for 9 numeric columns, `OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist")` for 33 categorical columns → 175 inputs. All preprocessing is fitted on the training split only.
- **Output:** a score in [0, 1], read as the probability of readmission within 30 days. **Decision rule:** flag the riskiest 20% of patients; the cut-off (0.1424) was chosen on the validation split.
- **Code:** `src/data.py`, `src/split.py`, `src/model.py`, `src/fairness.py`, `src/bootstrap.py`, `src/first_only.py`, `src/mitigation.py`, `src/reweighing.py`, `src/explain.py`, `src/privacy.py`; notebooks 01–08.

## 2. Intended use
- **Primary use (hypothetical):** at discharge, help care managers and discharge nurses decide which diabetic inpatients get limited follow-up resources (a phone call, a home visit, a transitional-care place).
- **Users:** care managers, discharge nurses, physicians; deployed by hospital management / quality department.
- **Decision support only:** the score ranks patients for follow-up; it does not replace clinical judgement and must not be used to deny care.
- **Out of scope:**
  - use outside the population it was trained on (US hospitals, 1999–2008), e.g. directly in a Turkish hospital, without re-validation;
  - non-diabetic patients, outpatients, or patients discharged to hospice;
  - any decision about insurance coverage, billing, or access to care other than the follow-up programme;
  - reading the score as a diagnosis.

## 3. Factors
- **Groups audited:** race (AfricanAmerican vs Caucasian as the main comparison; Asian, Hispanic, Other and Unknown separately), gender (Female, Male), age band (<30, 30–60, 60+).
- **Race and gender are not model inputs** (fairness through unawareness). Columns such as `payer_code`, `admission_source_id` or `number_emergency` may still act as proxies, which is why the audit uses them.
- Age is a model input (as `age_num`, clinically relevant) and is audited by band.
- **Intersectional groups:** race × gender and race × age band. Inside each level we compare AfricanAmerican with Caucasian, and we also report the "difference of gaps" (for example, the race gap among women minus the race gap among men).
- **Small groups:** a group with fewer than 50 positives in the test split is marked (\*) and not interpreted on its own; it is not merged away. As an extra view, Asian, Hispanic and Other are also shown together as **"Pooled (Asian+Hispanic+Other)"** (820 encounters, 88 positives). This is not the dataset's own "Other" category. Unknown race stays separate because it is a missing value, not a group.
- **Group-use rule:** reports always show the 6 race groups plus the pooled row. Methods that learn from groups (mitigation, week 5) use 4 groups: AfricanAmerican, Caucasian, Pooled, Unknown.

## 4. Metrics
- **Threshold-free:** ROC-AUC, PR-AUC (read against the base rate 0.114), Brier score.
- **At the decision threshold:** recall, precision, FPR, selection rate, confusion matrix; 10% and 30% flag rates as a sensitivity check.
- **Fairness:** recall gap (equal opportunity, main metric — a missed high-risk patient gets no follow-up); within-group calibration (Brier, mean score vs base rate, reliability curves); equalized odds and demographic parity reported only.
- **Calibration gap:** `calib_gap` = mean score − base rate within a group. A positive value means the group's risk is overestimated.
- **Uncertainty:** 95% confidence intervals from a **patient-level cluster bootstrap**: we resample patients, not encounters, 1,000 times (seed 42) and take the percentile interval. Because one patient can have several encounters, resampling encounters would make the intervals too narrow. A gap is called clear only if its interval excludes 0.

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

**By group (top-20% threshold; recall with 95% patient-level bootstrap CI; \* = fewer than 50 positives, not interpreted):**

| Group | n | Positives | Recall [95% CI] | FPR | Mean score / base rate |
|---|---|---|---|---|---|
| AfricanAmerican | 3,758 | 407 | 0.371 [0.316, 0.425] | 0.172 | 0.115 / 0.108 |
| Caucasian | 14,826 | 1,731 | 0.395 [0.368, 0.424] | 0.177 | 0.115 / 0.117 |
| Asian\* | 114 | 11 | 0.182 [0.000, 0.500] | 0.126 | 0.101 / 0.096 |
| Hispanic\* | 378 | 43 | 0.395 [0.231, 0.553] | 0.158 | 0.111 / 0.114 |
| Other\* | 328 | 34 | 0.176 [0.040, 0.333] | 0.122 | 0.102 / 0.104 |
| Pooled (Asian+Hispanic+Other) | 820 | 88 | 0.284 [0.170, 0.394] | 0.139 | 0.106 / 0.107 |
| Unknown race\* | 463 | 37 | 0.243 [0.115, 0.378] | 0.092 | 0.093 / 0.080 |
| Female | 10,531 | 1,207 | 0.398 [0.364, 0.431] | 0.177 | 0.114 / 0.115 |
| Male | 9,336 | 1,056 | 0.367 [0.331, 0.404] | 0.168 | 0.114 / 0.113 |
| Age <30\* | 461 | 36 | 0.417 [0.200, 0.605] | 0.075 | 0.093 / 0.078 |
| Age 30–60 | 6,082 | 626 | 0.366 [0.310, 0.417] | 0.132 | 0.106 / 0.103 |
| Age 60+ | 13,324 | 1,601 | 0.390 [0.363, 0.417] | 0.195 | 0.118 / 0.120 |

**Gaps at the top-20% threshold (difference [95% CI]):**

| Comparison | Recall gap | Note |
|---|---|---|
| AfricanAmerican − Caucasian | −0.024 [−0.086, 0.038] | includes 0 |
| Female − Male | 0.030 [−0.016, 0.079] | includes 0 |
| Age 60+ − 30–60 | 0.024 [−0.034, 0.086] | recall gap includes 0, but the FPR gap 0.063 [0.048, 0.078] does not: older patients are flagged more often without being readmitted |
| Pooled − Caucasian | −0.110 [−0.227, 0.004] | just includes 0; FPR gap −0.038 [−0.068, −0.007] |

At the level of single attributes no recall gap is clear, and all calibration-gap intervals include 0. The pooled group is the closest to a clear gap: the model seems to flag Asian, Hispanic and Other patients less often overall, but the group is small.

**Intersectional (race × gender, top-20% threshold):**

| Group | Recall [95% CI] |
|---|---|
| AfricanAmerican × Female | 0.335 [0.261, 0.405] |
| AfricanAmerican × Male | 0.415 [0.321, 0.500] |
| Caucasian × Female | 0.417 [0.379, 0.455] |
| Caucasian × Male | 0.370 [0.330, 0.411] |

- Among **women**, the AfricanAmerican − Caucasian recall gap is **−0.082 [−0.164, −0.004]**: the interval excludes 0. In numbers, about 18 of the 224 readmitted African American women in the test split would have been flagged if they had the Caucasian women's recall. Among men the gap is +0.046 [−0.062, 0.141].
- The difference of gaps (women − men) is −0.128 [−0.251, 0.007] at 20% and −0.154 [−0.274, −0.022] at 30%.
- African American women are also slightly over-scored (calib_gap 0.013 [0.003, 0.025]), so the lower recall is not caused by under-scoring their average risk.
- We read this as a **strong lead, not a confirmed effect**: the upper end of the interval is close to 0, and we checked several intersections, so one interval excluding 0 can happen by chance.

**First-encounter-only check (sensitivity analysis, same patient split, test set):** A = model trained on all encounters, evaluated on all; B = trained on all, evaluated only on each patient's first encounter; C = trained and evaluated on first encounters only.

| Setting | ROC-AUC | PR-AUC | Positive rate |
|---|---|---|---|
| A (main) | 0.663 | 0.220 | 0.114 |
| B | 0.637 | 0.158 | 0.088 |
| C | 0.633 | 0.155 | 0.088 |

- The drop happens between A and B, and B and C are almost the same. So the drop comes from **who is evaluated** (first encounters have fewer readmissions: positive rate 0.088 vs 0.114), not from the training data.
- The age recall gap (60+ − 30–60) grows from 0.024 to **0.199 [0.138, 0.254]** on first encounters: in the main setting, repeat encounters hide an age effect.
- The African American women gap stays negative in all three settings.

**Mitigation 1, group-specific thresholds (post-processing, fitted on validation, 4 race groups):**

| Version | Flagged (test) | Recall | Precision | AA − Caucasian recall gap | Women: AA − Caucasian |
|---|---|---|---|---|---|
| Baseline (top 20%) | 3,905 | 0.384 | 0.222 | −0.024 [−0.086, 0.038] | −0.082 [−0.164, −0.004] |
| Fairlearn ThresholdOptimizer | 7,840 | 0.604 | 0.174 | −0.039 [−0.096, 0.024] | −0.087 [−0.170, −0.012] |
| Capacity-fixed 20% | 3,919 | 0.385 | 0.222 | −0.038 [−0.098, 0.024] | −0.099 [−0.180, −0.017] |

- ThresholdOptimizer raises every group's recall by flagging twice as many patients; it does not close the race gaps and makes the age recall gap clear (0.092 [0.038, 0.154]).
- The capacity-fixed version equalises recall on validation (0.383 in every group) but not on test. On validation the race groups were already close, with the opposite sign to test, so the test gaps are mostly sampling noise that thresholds cannot remove. Only Unknown race improves (0.243 → 0.378).
- Thresholds use race only, so the gap among women stays. Both versions use race at decision time, and ThresholdOptimizer randomises some decisions.

**Mitigation 2, reweighing (Kamiran & Calders, 2012; model refitted, threshold again top 20% on validation):** almost no effect. ROC-AUC 0.663, PR-AUC 0.220, recall 0.384 and within-group calibration are unchanged; only 110 of 19,867 test decisions change. AfricanAmerican − Caucasian recall gap −0.019 [−0.080, 0.043]; among women −0.087 [−0.168, −0.005]. The two large groups already have the same readmission rate in training (0.118 vs 0.115), so their weights are ≈ 1: reweighing targets label–group independence, while our main metric is equal opportunity.

**Conclusion of the mitigation step:** none of the three versions closes the race gaps or the gap among African American women; the only large recall gain (ThresholdOptimizer) comes from flagging twice as many patients.

**Explanations (SHAP, log-odds; `notebooks/07_explanations.ipynb`):**
- **Global:** `number_inpatient` (mean |SHAP| 0.215) and `discharge_disposition_id` (0.199) dominate; `payer_code`, `medical_specialty` and `diag_1` follow (0.07–0.08). Permutation importance agrees on the first two and on 8 of the top 10 features, but ranks `payer_code` only 8th (ROC-AUC drop 0.003).
- **Faithfulness (deletion test):** setting a patient's top SHAP feature to a neutral value changes the log-odds 3.4 times [3.33, 3.49] as much as a random non-neutral feature; the advantage shrinks to 1.12 when 10 features are deleted. The explanations are faithful to the model.
- **Limits:** SHAP explains a score relative to the *average* training encounter. In 45% of encounters the top feature already has its most typical value (mostly "no earlier inpatient stay"). Some reasons are missing-data codes (e.g. payer unknown). Explanations are not causal.
- **Gap among women (exploratory):** the largest part of the lower mean score of readmitted African American women comes from the discharge destination (−0.064 [−0.118, −0.006] log-odds): they are sent to a skilled nursing facility less often (10% vs 18%) and home more often. The total difference, −0.077 [−0.192, 0.034], includes 0.

## 7. Ethical considerations
- **Allocative harm:** a group with lower recall gets fewer follow-up calls and visits for the same need. The clearest example in our audit is African American women (recall 0.335 vs 0.417 for Caucasian women; see Section 6).
- **Quality-of-service harm:** small groups (Asian, Other, Unknown race, age <30) have very few positives; their scores are less reliable and the audit cannot measure them well.
- **Label bias (social-system harm):** readmission is only seen if it happened in one of the 130 participating hospitals, so the label partly measures contact with care, not only need (cf. Obermeyer et al., 2019).
- **Sensitive data:** race and health data are special-category personal data under KVKK art. 6; a real deployment needs a legal basis and safeguards. **EU AI Act:** high-risk (Art. 6(2), Annex III point 5(a)) for a public-hospital deployment; required controls and a draft impact assessment in `docs/governance.md`.
- **Privacy:** membership-inference test on our own model (`src/privacy.py`, notebook 08). Neither attack does measurably better than guessing: loss attack AUC 0.504 [0.498, 0.510], LiRA with 64 shadow models AUC 0.505 [0.500, 0.509]; at a 1% false positive rate LiRA finds 1.0% of the members. The same LiRA code succeeds on a model overfitted on purpose (AUC 0.589 [0.560, 0.619]). No group stands out, but intervals for small groups are wide. This is not a privacy guarantee: an attacker with access to the coefficients, attribute inference and re-identification were not tested.

## 8. Caveats and recommendations
- Modest discrimination (ROC-AUC ≈ 0.66): flagging 20% of patients still misses about 62% of the patients who are readmitted.
- The data are old (1999–2008) and from the US; coding, care practice and populations differ today and in Turkey.
- One patient can have several encounters; the model uses all encounters except death/hospice. When the model is trained and tested on first encounters only (Strack et al.), performance is lower (ROC-AUC 0.633) and the age recall gap is much larger (0.199); see Section 6. "First encounter" assumes that a smaller `encounter_id` means an earlier visit, because the data have no dates.
- Several gaps have intervals that only just include or exclude 0; with a larger test set the conclusions could change.
- The 20% flag rate is a capacity assumption, not a clinical finding; results at 10% and 30% are reported.
- Recommendation for any real use: local re-validation, per-group monitoring of recall and calibration, and a human in the loop.
