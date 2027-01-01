# Governance — EU AI Act classification, required controls and impact assessment

*Working draft for report section 7 (owner: Buse; KVKK points and the stakeholder–harm matrix: Ahmet). Legal text was read on artificialintelligenceact.eu on 22 December 2026, including the amendments of the Digital Omnibus on AI. Items marked **To check** must be confirmed against the official text (EUR-Lex) before the final report. This is a student analysis of a hypothetical deployment, not legal advice.*

## 1. Scenario and scope

- **System.** Our logistic-regression score ranks diabetic inpatients at discharge by their risk of readmission within 30 days. The riskiest 20% are flagged for limited follow-up care (nurse phone call, home visit, transitional-care place). Care managers and discharge nurses use it; hospital management deploys it (proposal, section 2).
- **Roles under the Act.** Whoever builds and supplies the score is the **provider** (here: us); the hospital that uses it is the **deployer**.
- **Hypothetical deployment: a public (state) hospital in Turkey** (proposal, ethics section).
- **Does the Act apply in Turkey?** Not directly. Art. 2(1) covers providers placing systems on the EU market, deployers established in the EU, and third-country providers and deployers "where the output produced by the AI system is used in the Union". A Turkish hospital using the score for patients in Turkey is outside this scope. We still analyse the system under the Act because (i) it is the most detailed AI regulation and a reference point for Turkey's own rules, (ii) a provider selling the same score to EU hospitals would be fully covered, and (iii) the course asks for it. Turkish law that applies directly is KVKK (Section 5).

## 2. Risk class

**Not prohibited.** The system does not perform any practice listed in Art. 5 (e.g. social scoring, manipulation, biometric categorisation by race).

**High-risk, through Art. 6(2) and Annex III point 5(a).** Annex III point 5 covers "Access to and enjoyment of essential private services and essential public services and benefits". Point 5(a) lists AI systems "intended to be used by public authorities or on behalf of public authorities" to evaluate the eligibility of natural persons for essential public assistance benefits and services, "including healthcare services", and to grant, reduce or revoke them.

Reasoning:
1. A state hospital is a public authority (or acts on its behalf).
2. Post-discharge follow-up (calls, home visits, transitional care) is a healthcare service.
3. The score decides who is offered it: flagged patients get the service, the others do not. This is an evaluation that grants or withholds a healthcare service.

**The Art. 6(3) exception does not apply.** An Annex III system is not high-risk if it does not pose a significant risk of harm, e.g. because it only performs a narrow procedural or preparatory task. But Art. 6(3) also says an Annex III system "shall always be considered to be high-risk where the AI system performs profiling of natural persons". Profiling (GDPR Art. 4(4)) is automated evaluation of personal aspects, including health. Predicting a patient's readmission risk from their health record is profiling. In addition, the score materially influences who gets care, so it is not a narrow or preparatory task.

**Uncertainties (to state honestly in the report):**
- Whether in-hospital prioritisation of follow-up care counts as evaluating "eligibility" for a public service under 5(a) is not settled by the text. Our reading: the score functions as an eligibility gate for a limited service, so 5(a) applies.
- For a **private** hospital, 5(a) does not apply (not a public authority). The score could then still be high-risk through **Art. 6(1)**, if it qualifies as medical-device software under the Medical Device Regulation (an Annex I law) that needs third-party conformity assessment. Whether a readmission score is a medical device (intended for "prognosis") is debatable. **To check:** MDR Art. 2(1) and classification rule 11.
- Point 5(d) (emergency patient triage) does not fit: it concerns emergency calls and dispatch, not discharge planning.

**Conclusion.** For a public-hospital deployment the system is **high-risk**. Because the alternatives are uncertain, we recommend treating it as high-risk in any hospital.

**When obligations apply.** The Act applies from 2 August 2026, but for Annex III high-risk systems the requirements of Chapter III, Sections 1–3 apply from **2 December 2027** (Art. 113(c)(i), as amended by the Digital Omnibus on AI, Regulation (EU) 2026/1744; originally 2 August 2026). The right to explanation (Art. 86) applies from 2 August 2026. **To check** the Omnibus reference in EUR-Lex.

## 3. Required controls and where our audit stands

### Provider obligations

| Requirement | What the Act asks | Our evidence / gap |
|---|---|---|
| Risk management (Art. 9) | A continuous process to identify, evaluate and reduce risks | Our harm analysis (proposal section 4) and audit; must become a living process with monitoring (Section 4 below) |
| Data governance and bias (Art. 10(2)(f)–(g)) | "examination in view of possible biases", and "appropriate measures to detect, prevent and mitigate possible biases" | Bias examination done: recall gap for African American women −0.082 [−0.164, −0.004]; pooled small race groups −0.110 [−0.227, 0.004]; label bias (readmissions outside the 130 hospitals are invisible). Mitigation tested (reweighing, ThresholdOptimizer, capacity-fixed group thresholds): none closes the race gaps or the gap among women. **Gap:** no effective mitigation yet |
| Representative data (Art. 10) | Training data relevant and representative for the intended purpose | **Gap:** US data from 1999–2008, not representative of a Turkish hospital today; small groups have too few positives to be assessed |
| Special-category data for bias detection (Art. 4a, which replaced Art. 10(5)) | Race and health data may be processed for bias detection only if this cannot be done with other data, with security, access control, no transfer to others, deletion when done, and records of why | Race is used **only** to audit, never as a model input. A real deployment must document these conditions |
| Technical documentation (Art. 11) | Documentation of design, data and performance | Model card (`docs/model_card.md`), datasheet (`docs/datasheet.md`), code and decision log (`history.md`) |
| Record-keeping (Art. 12) | Automatic logs of operation | **Gap:** a real system must log each score, flag and override |
| Transparency to deployers (Art. 13) | Instructions for use: intended purpose, accuracy, known risks, per-group performance | Model card: intended use, out-of-scope uses, per-group metrics with intervals |
| Human oversight (Art. 14) | Overseers must be able to "remain aware of the possible tendency of automatically relying or over-relying on the output" and "to otherwise disregard, override or reverse the output" | Designed as decision support; nurses must be able to add patients the score misses. **Gap:** training on automation bias and an override workflow |
| Accuracy, robustness (Art. 15) | Appropriate, declared accuracy; robustness | ROC-AUC 0.663; at the 20% flag rate 62% of readmitted patients are missed. Performance drops on first encounters (ROC-AUC 0.633). Membership-inference test: no measurable leak (LiRA AUC 0.505 [0.500, 0.509]; 0.5 = guessing) |
| Quality management, conformity assessment, registration (Arts. 17, 43, 49) | QMS; conformity assessment before market; registration in the EU database | Out of scope for a course project. **To check:** which conformity procedure applies to Annex III point 5 |
| Post-market monitoring (Art. 72) | Monitor performance after deployment | Recommended per-group monitoring (Section 4) |

### Deployer obligations (the hospital)

- **Art. 26:** use the system according to the instructions; "assign human oversight to natural persons who have the necessary competence, training and authority"; ensure input data are "relevant and sufficiently representative"; "monitor the operation" and suspend use if a risk appears; report serious incidents. **To check** (read only in summary): log retention of at least six months, and the duty to inform patients that a high-risk system supports decisions about them (Art. 26(11)).
- **Art. 27, fundamental rights impact assessment (FRIA):** required before first use for deployers "that are bodies governed by public law, or are private entities providing public services". A state hospital must therefore do one; Section 4 is our draft. The results must be notified to the market surveillance authority.
- **Art. 86, right to explanation:** a patient affected by a decision based on the score can ask for "clear and meaningful explanations of the role of the AI system in the decision-making procedure". Whether not being offered follow-up "similarly significantly affects" a patient is open; we recommend being able to explain every decision (SHAP explanations, report section 5).

## 4. Impact assessment (draft FRIA, structure of Art. 27(1)(a)–(f))

**(a) Process.** At every discharge of a diabetic inpatient, the score is computed from the hospital record. Each period, the riskiest 20% of patients are offered follow-up. A discharge nurse reviews the list and can add or remove patients with a written reason.

**(b) Period and frequency.** Continuous use at every eligible discharge; the threshold is fixed by the follow-up capacity and reviewed when capacity changes.

**(c) Affected persons and groups.** Diabetic inpatients at discharge and, indirectly, their families. Groups at particular risk in our audit: African American women; small race groups (Asian, Hispanic, Other) and patients with unknown race; patients aged 30–60 at their first admission; self-pay patients, whose records may reflect less contact with care.

**(d) Risks of harm.**

| Risk | Harm type | Evidence | Severity |
|---|---|---|---|
| High-risk patients of a group are flagged less often and miss follow-up | Allocative | Recall gap among women, African American − Caucasian: −0.082 [−0.164, −0.004] at top 20% (≈ 18 of 224 readmitted African American women). Direction holds in every setting; strength varies | High: a missed patient gets no call |
| Scores are less accurate for small groups | Quality-of-service | Pooled small race groups: recall 0.284 vs 0.395 (gap −0.110 [−0.227, 0.004]); separate groups too small to assess | Medium; cannot be measured reliably |
| Label measures contact with care, not only need | Social system | Readmissions outside the 130 hospitals are not recorded (cf. Obermeyer et al., 2019) | High if groups with less access are systematically under-flagged |
| Result depends on data choices | Robustness | With first encounters only, the age gap grows from 0.024 to 0.199 (patients aged 30–60 missed more) | Medium |
| Model transferred to another population | All of the above | US 1999–2008 data used in a Turkish hospital | High without local re-validation |
| Over-reliance on the score | Allocative | ROC-AUC 0.663; 62% of readmitted patients are not flagged | High if nurses stop using their own judgement |

**(e) Human oversight.** The score supports but does not replace the nurse's decision. Nurses see the score and its main reasons, are trained on automation bias, and can always add a patient. The score must never be used to deny care that a clinician considers necessary.

**(f) Measures if risks materialise.**
- Re-validate on local data before first use; do not deploy if per-group recall or calibration is clearly worse than in the audit.
- Monitor recall and calibration per group (race, gender, age band; and race × gender) every quarter, with confidence intervals; define in advance the gap that triggers review and the gap that triggers suspension.
- Keep logs of scores, flags and overrides; review overrides for patterns.
- Provide a complaint channel for patients and staff, and an internal owner (quality department) responsible for the system.
- Apply and evaluate the mitigations (report section 4) and document their trade-offs.

## 5. KVKK (owner: Ahmet)

**TODO (Ahmet):** special-category data (health, race) under KVKK Art. 6 and the legal basis for processing; data minimisation; transfer abroad if a foreign provider is used; data subjects' rights; link to the bias-detection conditions of AI Act Art. 4a.

## References

- Regulation (EU) 2024/1689 (Artificial Intelligence Act), as amended by the Digital Omnibus on AI (Regulation (EU) 2026/1744). Read at artificialintelligenceact.eu, 22 December 2026.
- Regulation (EU) 2017/745 (Medical Device Regulation). **To check.**
- Regulation (EU) 2016/679 (GDPR), Art. 4(4) (definition of profiling).
- Obermeyer, Z. et al. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. Science, 366(6464), 447–453.
