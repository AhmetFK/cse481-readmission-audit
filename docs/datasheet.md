# Datasheet — Diabetes 130-US Hospitals for Years 1999–2008

*Appendix to the CSE 481 term project report. Structure follows Gebru et al. (2021), "Datasheets for Datasets". Facts about the original dataset come from the UCI page (archive.ics.uci.edu/dataset/296, read 22 December 2026) unless marked otherwise; counts were computed by us from the raw file `diabetic_data.csv`. Items marked **To check** are not stated on the UCI page and must be verified against Strack et al. (2014) before the final report.*

## 1. Motivation

- **Purpose of the dataset.** The UCI page states the task as determining "the early readmission of the patient within 30 days of discharge". It was released together with a study of whether HbA1c measurement is linked to readmission (Strack et al., 2014).
- **Creators.** John Clore, Krzysztof Cios, Jon DeShazo and Beata Strack (Clore et al., 2014). Donated to the UCI Machine Learning Repository on 2 May 2014.
- **Funding.** Not stated on the UCI page.
- **Why we use it.** It contains real hospital encounters with sensitive attributes (race, gender, age), a clinically meaningful binary target, and is public under an open license, so a readmission risk score can be built and audited without collecting personal data.

## 2. Composition

- **Instances.** 101,766 rows; each row is one inpatient **encounter** (hospital stay) of a diabetic patient. 71,518 distinct patients (`patient_nbr`); 16,773 patients have more than one encounter, up to 40. Encounters of the same patient are therefore not independent.
- **Columns.** 50 in the file: 2 identifiers (`encounter_id`, `patient_nbr`), the target `readmitted`, and 47 features (as on the UCI page): demographics, admission and discharge information, length of stay, counts of lab tests, procedures, medications and earlier visits, three ICD-9 diagnoses, two lab results, 23 diabetes-medication columns, `change` and `diabetesMed`.
- **Target.** `readmitted`: `<30` (11,357; 11.2%), `>30` (35,545; 34.9%), `NO` (54,864; 53.9%). We use `<30` vs the rest.
- **Sensitive attributes.** The UCI page states that the data "contain information about the age, gender, and race of the patients".
  - `race`: Caucasian 76,099; AfricanAmerican 19,210; Hispanic 2,037; Other 1,506; Asian 641; missing (`?`) 2,273 (2.2%).
  - `gender`: Female 54,708; Male 47,055; Unknown/Invalid 3.
  - `age`: 10-year bands only. 60 and older are 67.4% of encounters (68,541); under 30 only 2,509 encounters (2.5%).
  - `payer_code` (insurance type) and `medical_specialty` are not protected attributes but may act as proxies for socio-economic status.
- **Missing values.** Missing values are coded as `?`: `weight` 96.9%, `medical_specialty` 49.1%, `payer_code` 39.6%, `race` 2.2%, `diag_3` 1.4%, `diag_2` 0.4%. In `max_glu_serum` (94.7%) and `A1Cresult` (83.3%) the text `None` means "test not done", not a missing record.
- **Coded fields.** `admission_type_id`, `discharge_disposition_id` and `admission_source_id` are integer codes; their meaning is in `IDS_mapping.csv`, shipped with the data. Diagnoses are ICD-9 codes.
- **Confidentiality.** Direct identifiers (names, dates, addresses) are not present; patients are identified only by a number. **To check:** the de-identification procedure is not described on the UCI page (Strack et al., 2014 should be cited for it).
- **Not represented.** Hospitals outside the 130 participating US hospitals and delivery networks; non-diabetic patients; outpatients; stays shorter than 1 day or longer than 14 days; any period after 2008. There is no hospital identifier and no date column.

## 3. Collection process

- **Source.** The UCI page says the information "was extracted from the database for encounters" from 130 US hospitals and integrated delivery networks over 1999–2008. **To check:** the name of the source database (clinical records database used by Strack et al., 2014) is not given on the UCI page.
- **Inclusion criteria (UCI page, verbatim):**
  1. "It is an inpatient encounter (a hospital admission)."
  2. "It is a diabetic encounter, that is, one during which any kind of diabetes was entered into the system as a diagnosis."
  3. "The length of stay was at least 1 day and at most 14 days."
  4. "Laboratory tests were performed during the encounter."
  5. "Medications were administered during the encounter."
- **Consequence for the label.** A readmission is only recorded if it happened in a participating hospital. Patients readmitted elsewhere look like "not readmitted", so the label partly measures contact with these hospitals, not only need (cf. Obermeyer et al., 2019). This is the social-system harm in our proposal.
- **Consent.** The data are secondary use of routine clinical records; no information on patient consent is given on the UCI page.

## 4. Preprocessing we applied

Code: `src/data.py` (`load_raw`, `clean`, `make_target`, `make_groups`, `make_features`). Decisions and reasons: `history.md`, step 1.

| Step | Encounters | Patients |
|---|---|---|
| Raw file | 101,766 | 71,518 |
| Remove death/hospice discharges (`discharge_disposition_id` ∈ {11, 13, 14, 19, 20, 21}) | 99,343 | 69,990 |
| Remove `gender == Unknown/Invalid` | 99,340 | 69,987 |
| *Variant only (step 4c):* keep each patient's first encounter | 69,987 | 69,987 |

- **Target:** `readmitted == "<30"` → 1, otherwise 0 (11.4% positive after the filters).
- **Reading:** `?` is read as missing; the text `None` is kept as a category ("test not done").
- **Columns:** `weight` dropped (96.9% missing); single-valued columns dropped (`examide`, `citoglipton`). Missing `race`, `payer_code`, `medical_specialty` → `Unknown` (unknown race is audited as its own group). ICD-9 codes grouped into the 9 groups of Strack et al. (2014). Age band midpoint used as a numeric feature (`age_num`).
- **Audit groups, not model inputs:** race and gender are not used as features; age band (<30, 30–60, 60+) is used for the audit. Small race groups are reported separately and, as an extra view, pooled as "Pooled (Asian+Hispanic+Other)".
- **Split:** 60/20/20 train/validation/test by `patient_nbr` (no patient in two splits), stratified by the target, seed 42.

## 5. Uses

- **Used for:** the original HbA1c study (Strack et al., 2014); widely used as a teaching and benchmark dataset for readmission prediction and fairness.
- **Suitable for:** research and teaching on readmission risk models and their audit, with the limitations below.
- **Not suitable for, without new data and re-validation:**
  - deployment in a real hospital, in particular outside the US (e.g. a Turkish hospital): care practice, coding and populations differ, and the data are from 1999–2008;
  - conclusions about small groups (Asian, Hispanic, Other, unknown race, under 30): too few readmitted patients for reliable estimates (see the small-cell rule in `history.md`);
  - inferring causal effects of race or of any treatment: the data are observational.
- **Risks for people represented:** a model trained on these data can give lower recall to some groups (our audit finds a possible gap for African American women) and can reinforce existing differences in access to care through the label bias above.

## 6. Distribution

- **Access:** public, from the UCI Machine Learning Repository; DOI 10.24432/C5230J. Files: `diabetic_data.csv`, `IDS_mapping.csv`.
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0): sharing and adaptation are allowed with credit.
- **Our repository** does not redistribute the data: `data/` is not in git, and `data.load_raw()` downloads the file from UCI.

## 7. Maintenance

- No update schedule or maintainer contact is stated on the UCI page; the dataset appears to be a fixed snapshot (2014 release of 1999–2008 data).
- Questions about the original collection should go to the creators via the UCI page or the paper.

## References

- Clore, J., Cios, K., DeShazo, J., Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999–2008 [Dataset]. UCI Machine Learning Repository. doi:10.24432/C5230J.
- Gebru, T. et al. (2021). Datasheets for datasets. Communications of the ACM, 64(12), 86–92.
- Obermeyer, Z. et al. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. Science, 366(6464), 447–453.
- Strack, B. et al. (2014). Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. BioMed Research International, 2014, 781670.
