# Who Gets the Follow-up Call? Auditing a 30-Day Hospital Readmission Risk Model

Responsible-AI audit of a 30-day readmission risk score for diabetic inpatients: fairness, explanations, privacy and the EU AI Act. CSE 481 Artificial Intelligence (Responsible AI), Gebze Technical University, Fall 2026, term project (Track A: audit a classifier).

**Team:** Buse Koca, Ahmet Faruk Kemal Keskinsoy.

> Built for a course audit, not for clinical use.

## The system

Hospitals use readmission risk scores at discharge to decide who gets limited follow-up care (a nurse's phone call, a home visit, a transitional-care place). We build such a score ourselves and audit it.

- **Data:** [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296) (UCI id 296, CC BY 4.0, DOI 10.24432/C5230J). 101,766 inpatient encounters of 71,518 diabetic patients from 130 US hospitals. The raw file is downloaded automatically; it is not stored in this repository.
- **Model:** logistic regression (scikit-learn). Target: readmitted within 30 days (11.4% positive after our filters). Race and gender are **not** model inputs; they are used only for the audit.
- **Decision rule:** the riskiest 20% of patients are flagged (a capacity assumption); 10% and 30% are reported as a sensitivity check. Thresholds are chosen on the validation split only.
- **Split:** 60/20/20 train/validation/test by patient (no patient appears in two splits), stratified by the target, seed 42.

## Main results so far (test split, top-20% threshold)

| | Result |
|---|---|
| Model | ROC-AUC 0.663, PR-AUC 0.220 (base rate 0.114); recall 0.384, precision 0.222 |
| Race, African American − Caucasian recall gap | −0.024 [95% CI −0.086, 0.038]: cannot be told apart from noise |
| **Race × gender: among women**, African American − Caucasian | **−0.082 [−0.164, −0.004]**: among men the gap goes the other way (+0.046). A strong lead, not a confirmed effect |
| Small race groups pooled (Asian + Hispanic + the dataset's "Other") − Caucasian | −0.110 [−0.227, 0.004] |
| Only each patient's first encounter | ROC-AUC drops to 0.633; the 60+ − 30–60 recall gap grows from 0.024 to 0.199 |
| Group-specific thresholds (fitted on validation) | Fairlearn ThresholdOptimizer doubles the number of flagged patients (recall 0.604, precision 0.174) without closing the race gaps; a capacity-fixed 20% version keeps the gaps almost unchanged (AA − Caucasian −0.038). The gap among women stays in both |
| Reweighing (Kamiran & Calders) | Almost no effect: only 110 of 19,867 decisions change, gaps and calibration unchanged. The two large groups already have the same readmission rate in training, so the weights are ≈ 1 |
| Membership inference (privacy) | No measurable leak: LiRA attack AUC 0.505 [0.500, 0.509], where 0.5 is guessing. The same attack succeeds on a model overfitted on purpose (0.589) |
| Explanations (SHAP) | Earlier inpatient stays and discharge destination dominate. Deleting a patient's top SHAP feature moves the score 3.4 times as much as a random non-neutral one: faithful to the model, but not causal |

Confidence intervals: patient-level bootstrap, 1,000 resamples. Groups with fewer than 50 positives on test are marked as small cells. Full tables, decisions and reasons are in [`history.md`](history.md) (in Turkish).

## Setup

Tested with Python 3.12.10, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, fairlearn 0.15.0, matplotlib 3.11.2, shap 0.54.1.

```bash
git clone https://github.com/AhmetFK/cse481-readmission-audit.git
cd cse481-readmission-audit
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter        # only needed for the notebooks
```

The raw data (`data/diabetic_data.csv`) is downloaded from UCI on first use by `src.data.load_raw()`. The `data/` folder is not tracked by git.

## Reproduce the results

Run from the repository root, in this order. Every step prints its tables; seed 42 everywhere, so the numbers are the same on every run.

```bash
python -m src.split        # step 1: load, clean, split; prints the count after every filter
python -m src.model        # step 2: train the model, choose thresholds on validation, score test once
                           #         -> data/test_predictions.csv, data/val_predictions.csv
python -m src.fairness     # step 3: group metrics and fairness gaps on the saved test predictions
python -m src.bootstrap    # step 4a/4b: bootstrap 95% intervals, pooled small groups, intersectional view
python -m src.first_only   # step 4c: first-encounter-only variant, compared with the main model
                           #         -> data/test_predictions_first_only.csv
python -m src.reweighing   # step 5b: reweighing, model refitted with weights
                           #         -> data/test_predictions_reweighed.csv
python -m src.mitigation   # step 5a: group-specific thresholds (ThresholdOptimizer, capacity-fixed 20%)
                           #         -> data/test_predictions_threshold.csv
python -m src.explain      # step 6a: SHAP explanations, deletion test, permutation importance
python -m src.privacy      # step 6b: membership inference (loss attack, LiRA), about 1-2 minutes
                           #         -> data/membership_scores.csv
```

Steps 3–4 read the saved predictions, so the model is not refitted and the test set is not scored again.

### Notebooks

Each notebook calls the functions in `src/` and explains the outputs. Start Jupyter inside `notebooks/`. Every notebook begins with a setup cell that also works in Google Colab (it clones the `main` branch and installs the requirements). Run `python -m src.model` (or notebook 02) before notebooks 03–08.

| Notebook | Content |
|---|---|
| [`01_data_split.ipynb`](notebooks/01_data_split.ipynb) | Step 1: filters, encounters per patient, patient-level split and leakage check, group sizes |
| [`02_baseline_model.ipynb`](notebooks/02_baseline_model.ipynb) | Step 2: pipeline, thresholds, ROC/PR curves, decision metrics, coefficients |
| [`03_fairness.ipynb`](notebooks/03_fairness.ipynb) | Step 3: first group metrics (recall, FPR, precision, calibration) and gaps |
| [`04_ci_intersectional.ipynb`](notebooks/04_ci_intersectional.ipynb) | Step 4a–4b: confidence intervals, pooled small race groups, race × gender and race × age band |
| [`05_first_only.ipynb`](notebooks/05_first_only.ipynb) | Step 4c: keeping only each patient's first encounter |
| [`06_mitigation.ipynb`](notebooks/06_mitigation.ipynb) | Step 5: group-specific thresholds (5a) and reweighing (5b), all versions side by side |
| [`07_explanations.ipynb`](notebooks/07_explanations.ipynb) | Step 6a: global and local SHAP explanations, faithfulness checks |
| [`08_privacy.ipynb`](notebooks/08_privacy.ipynb) | Step 6b: membership-inference attacks, positive control, results per group |
| [`progress_check.ipynb`](notebooks/progress_check.ipynb) | Progress check submission (29 November 2026): steps 1–3 end to end |

## Repository structure

```
src/
  data.py         load the raw file, clean, target, audit groups, model features
  split.py        patient-level train/validation/test split with leakage checks
  model.py        pipeline, thresholds chosen on validation, metrics, saved predictions
  fairness.py     group metrics and gaps (Fairlearn MetricFrame), intersections, pooled group, plots
  bootstrap.py    patient-level bootstrap 95% intervals, intersectional comparisons, plots
  first_only.py   first-encounter-only variant and the three-way comparison
  mitigation.py   group-specific thresholds (ThresholdOptimizer, capacity-fixed 20%)
  reweighing.py   reweighing (Kamiran & Calders) and the before/after comparison
  explain.py      SHAP explanations, deletion test, permutation importance
  privacy.py      membership inference: loss attack, LiRA, positive control
notebooks/        one thin notebook per step (see above)
figures/          figures saved by the notebooks
docs/
  model_card.md   model card (Mitchell et al., 2019), draft
  datasheet.md    datasheet for the dataset (Gebru et al., 2021), draft
  governance.md   EU AI Act classification, required controls, impact assessment, draft
history.md        decision log with reasons and all result tables (Turkish)
plan.md           remaining work and schedule (Turkish)
```

## Key design decisions

Full reasons in [`history.md`](history.md).

- **No leakage:** every fitted step (scaling, one-hot categories, rare-category grouping, the model, the threshold) sees the training split only; thresholds are chosen on validation; the test set is scored once.
- **Groups audited:** race (African American vs Caucasian as the main comparison; Asian, Hispanic, Other and Unknown reported separately; Asian + Hispanic + Other also pooled as an extra view), gender, age band (<30, 30–60, 60+), and race × gender, race × age band.
- **Metrics:** equal opportunity (recall gap) is the main metric, within-group calibration the second; equalized odds and demographic parity are reported only.
- **Small cells:** groups with fewer than 50 positives on test are marked, not dropped.

## Status

| Part | Status |
|---|---|
| Data, split, baseline model, first fairness results | done |
| Confidence intervals, intersectional view, first-encounter comparison | done |
| Datasheet, EU AI Act analysis and impact assessment | draft |
| Mitigation (reweighing; group-specific thresholds) | done (trade-off discussion in the report) |
| SHAP explanations and faithfulness check | done |
| Membership-inference test | done |
| KVKK points, stakeholder–harm matrix | in progress |
| Final report | 8 January 2027 |

## Data and license

The dataset is by Clore, Cios, DeShazo and Strack (2014), released under CC BY 4.0 on the UCI Machine Learning Repository. Introductory paper: Strack, B. et al. (2014). Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. *BioMed Research International*, 2014, 781670.
