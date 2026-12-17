# AarogyaDrishti AI: where we are and what to decide

For discussion with the two reviewers (names to be added). Written in plain language. All numbers come from the
repo's reports; each one links to the file that holds it.

## 1. What the project is

A screening app for four conditions: **Diabetes, Hypertension, Chronic Kidney Disease (CKD) and Heart disease**.
A person enters a few checkup values and gets a risk percentage, the reasons behind it, and what to change.
Each condition has its own model (XGBoost). The four are combined into one overall score.

## 2. The problem we found

All four models were trained on **US data** (NHANES and Framingham). The app is for **India**. Diet, body size,
age of onset and disease rates differ, so US-trained numbers cannot be assumed to hold for Indian patients.

## 3. What is built and tested

| Item | Status |
|---|---|
| Four models on real data, no synthetic rows, calibrated probabilities | Done. Test AUC: Diabetes 0.861, CKD 0.805, Heart 0.695, Hypertension 0.801 |
| Recall check. Aim: catch at least 85% of real cases. A cut-off is chosen on training data, then tested once | Done (`reports/model_metrics.json`). On the test split the cut-offs caught 83% (Diabetes), 89% (CKD), 81% (Heart), 86% (Hypertension) |
| Eight algorithms compared against XGBoost (logistic regression, SVM, random forest, LightGBM, KNN, naive Bayes, MLP) | Done (`reports/algorithm_comparison.md`) |
| 120 automated tests pass | Done |

**Algorithm comparison in one line:** XGBoost is not clearly the best. LightGBM is better for Diabetes (0.875 against 0.861).
Logistic regression ties XGBoost for CKD and Heart, and is slightly better for Hypertension. SVM on Heart scored very
poorly (0.54), and I have not investigated why.

## 4. Indian data work

**Obtained and used: NFHS-5 (India 2019–21, DHS).** Real Indian survey with BP and glucose measured, 36 states,
707 districts. Used for Diabetes (98,066 fasted adults) and Hypertension (1.85 million adults).
Because the label comes from the measurement, these models cannot use glucose (Diabetes) or BP (Hypertension) as an input.
They answer "who should go for a test", not "who has it".

| | Result on held-out people |
|---|---|
| Diabetes | AUC 0.709. To catch 85% of cases, about 62% of people are flagged |
| Hypertension | AUC 0.767 (with glucose). To catch 85%, about 58% flagged |
| New states | Trained on about 29 states, scored on 7 unseen: AUC 0.69–0.72 (Diabetes), 0.73–0.75 (Hypertension) |
| State-wise cut-offs | Hypertension: states under 80% recall fall from 8 to 1. Diabetes: only helps where a state has enough cases; the four weakest states stay weak |

Full detail: `reports/india_nfhs5_results.md`. These are **not** comparable to the US AUCs, because the US models used a glucose or BP reading as an input.

**CKD and Heart: still US-only.**
* A check using Asian participants in the US data (not an Indian sample): CKD AUC 0.742 against 0.807 for random groups of the same size, and only 77% of cases caught against the 85% aim (`reports/ckd_asian_subgroup.json`). Heart cannot be checked this way.
* Two small public Indian files were rejected: the UCI CKD file (400 patients, no sex column, patients against a small healthy group) and a Mendeley heart file (1,000 rows) that looks artificially structured (age shows no link to heart disease; five simple inputs score AUC 0.95).

## 5. Data access status

| Source | What it would give | Status |
|---|---|---|
| NFHS-5 (DHS) | Diabetes, Hypertension | Approved and in use |
| CARRS (BioLINCC, NIH) | CKD (creatinine, albumin) and Heart events, Delhi/Chennai/Solan | **Blocked.** The NIH login asks for a US ID and Social Security number |
| LASI-DAD | CKD (cystatin C), older adults 60+ | Not requested yet |
| LASI Wave 1 | BP, self-reported heart disease, ages 45+ | Not requested yet |
| CARRS investigators (PHFI/Emory), direct email | Same as CARRS | Not contacted yet |
| A hospital partnership | CKD and Heart with follow-up | Not started |

## 6. Limits we should be honest about

1. CKD and Heart have no Indian validation at all.
2. The NFHS-5 models flag around 6 in 10 people to reach 85% recall. That is a lot of false alarms.
3. NFHS-5 has no cholesterol, pulse, uric acid or kidney markers, so those models cannot replace the full app models.
4. Survey weights were not used, so prevalence figures describe the people in the file, not India.
5. Diabetes uses only the 5% of people who fasted. They look similar to everyone else on age, sex and urban/rural, but not proven alike in other ways.
6. **Licence:** DHS terms normally forbid giving the data to third parties. The files were uploaded to the working environment. The data is git-ignored and only aggregate results are in the repo, but this should be checked against the DHS agreement.

## 7. Questions for the reviewers

1. **Should the app's Diabetes and Hypertension use the NFHS-5 models?** They are real Indian data at scale but flag more people and cannot use a glucose or BP reading. Or keep the US models and show the NFHS-5 ones alongside?
2. **How many people is it acceptable to flag?** Catching 85% costs about 6 in 10 flagged. Is a lower recall target (for example 75%) with fewer false alarms acceptable clinically?
3. **Fasting:** is training Diabetes on only the 5% who fasted a sound choice, or should non-fasting readings be used with a different glucose threshold?
4. **Hypertension label:** measured BP of 140/90 or higher, or on BP medicine, or told high BP twice. Right for India?
5. **How do we get CKD and Heart data from India?** Does either reviewer know the CARRS investigators, a hospital, or another dataset? The US ID requirement blocks BioLINCC.
6. **Until then:** how should the app label CKD and Heart? Proposal: "validated on US data only".
7. **State-wise cut-offs:** worth doing for each state (fairer recall, different false-alarm burden), or keep one national cut-off for simplicity?

## 8. What is not done

* Nothing from the NFHS-5 work is in the app yet.
* Small Diabetes states have not been grouped with neighbours for their cut-offs.
* Diet and district-level analysis, which were discussed, have not been started.
* The SVM-on-Heart result is unexplained.

## 9. Proposed next steps, if the reviewers agree

1. Email the CARRS investigators, and request LASI-DAD and LASI access (drafts can be prepared).
2. Ask one local hospital about a small validation study for CKD and Heart.
3. Put the NFHS-5 Diabetes and Hypertension models into the app only after the reviewers agree on the questions above.
4. Add a clear "validated on US data only" label to CKD and Heart in the meantime.
