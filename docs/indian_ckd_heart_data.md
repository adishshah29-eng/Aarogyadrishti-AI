# Indian data for the CKD and Heart models

Research summary (December 2026). NFHS-5 has no kidney tests and no heart-disease outcome, so these
two models need different sources. Items marked **unverified** could not be confirmed from public
pages (data dictionaries could not be opened from this environment); check them before relying on them.

## Summary

| Dataset | Kidney (CKD) | Heart | Location | Size | Access |
|---|---|---|---|---|---|
| **CARRS** (PHFI / CCDC / Emory) | creatinine and urine albumin **unverified** (check BioLINCC data dictionaries ra01–ra03) | **Incident CVD events** captured at follow-ups 1, 3 and 5 | Delhi and Chennai (urban), geocoded | ~12–16k adults, baseline 2010–11 and 2014–15 | Baseline + first follow-ups: **BioLINCC**, free registration, no commercial or research-area restriction listed. Later follow-ups / CARRS-2: application to the CARRS Publications and Ancillary Studies Committee or the PIs |
| **LASI-DAD** (dementia substudy of LASI) | Venous blood: **creatinine and cystatin C** (renal panel), plus lipids | Lipids, cardiac markers; 5-year mortality published, heart-specific events not confirmed | Nationally representative, older adults (60+) | ~4,000 (analysable n for creatinine **unverified**) | **Gateway to Global Aging Data**: free registration + Data Use Agreement. Non-US researchers via the AD Workbench |
| **ICMR-INDIAB-22** | eGFR (impaired kidney function 3.2%) | — | All 31 states/UTs | 25,000+ | Not shared publicly; collaboration with ICMR / MDRF |
| **APCAPS** (LSHTM / ICMR-NIN / PHFI) | Kidney biomarkers **unverified** | CVD risk factors at several waves 2003–2023; events unclear | 29 villages near Hyderabad (rural / peri-urban) | ~7,000 adults | Researchers encouraged to use the data: apply via LSHTM APCAPS page or corresponding author |
| **PURE (India arm)** | — | **11-year follow-up, CVD events and deaths** | Several Indian states | 33,583 South Asians (India, Bangladesh, Pakistan) | Not public; formal collaboration proposal only |
| **PROLIFE** (Kerala) | — | 5-year CVD mortality | Kerala | 161,942 | Access route not found |
| **ICKD** | Yes, but **only people who already have CKD** | — | Multicentre hospitals | 4,056 | On request. Cannot train a screening model (no healthy people) |
| UCI / IEEE CKD (Karaikudi, Tamil Nadu) | Creatinine, urea, BP, glucose | — | One hospital | 400 | Open, non-commercial. **Already in this repo** (`data/raw/kidney_disease.csv`); it was replaced because it is tiny and case-control |
| Mendeley heart dataset (one Indian hospital, 2021) | — | Cross-sectional heart disease label | One hospital | 1,000, 12 features | Open. Too small and not a 10-year outcome |

## Recommendation

**CKD**
1. Request **LASI-DAD** (Gateway, free DUA) and **CARRS** (BioLINCC, free registration) now.
2. Use them to **validate and recalibrate** the current CKD model on Indian adults. They are too small or too narrow (older adults; two cities) to retrain on safely.
3. If ICMR agrees to a collaboration, ICMR-INDIAB-22 is the only nationally representative Indian eGFR dataset and would be the best long-term source.

**Heart (10-year risk)**
1. **CARRS** is the only Indian cohort found with prospective CVD events that has a clear request route. Use it to check whether the Framingham-trained model ranks Indian patients correctly and how far off its percentages are, then recalibrate.
2. **PURE India** is the ideal source for a 10-year model, but it needs a formal collaboration proposal.
3. No openly available Indian 10-year heart dataset exists; keep Framingham for training for now.

## Confirmed from the BioLINCC data dictionaries (CARRS package "GHCoE New Delhi")

Read directly from the dictionary PDFs (RA01, RA02, RA03). Data files are SAS `.sas7bdat`; the data
itself has not been requested or seen yet.

| Part | Study | Use for us |
|---|---|---|
| **RA01** | CARRS **Surveillance Study**, Delhi and Chennai: general-population adults (target about 4,000 fully measured people per site; actual n **unverified**) | **Yes** — best match |
| RA02 | CARRS Translation **Trial**: 1,120 people who all have type 2 diabetes | No — only people with diabetes, cannot train or check a screening model |
| **RA03** | **Solan Surveillance Study**, rural Himachal Pradesh, same design as RA01 | **Yes** — adds a rural north-Indian population (n unverified) |

**RA01 variables relevant to the models** (dataset names in brackets):
- Kidney: serum creatinine, serum urea, urine microalbumin, urine creatinine, urine protein (`lab`); cystatin C (`cystatin`). Creatinine gives eGFR and microalbumin/creatinine gives ACR, the same two criteria the current CKD label uses.
- Other labs: fasting flag, total/HDL/LDL cholesterol, triglycerides, HbA1c, insulin (`lab`).
- Exam: three systolic/diastolic readings, pulse, waist, height, weight (`anthropometry`, `angina`), tobacco details (`tobaccodetails`).
- Heart events: at follow-ups 1–3 (`c1fup`, `c2fup`, `c3fup`) heart attack, stroke, kidney disease, hospital admissions, plus `heartdisease`, `stroke`, `angina`, `hf`, `inpatient` datasets.

**Limits**
- Follow-up is about **3–4 years**, not 10, so it can check the heart model's ranking and short-term calibration but not its 10-year percentages.
- Follow-up events look **self-reported** at interview (unverified whether hospital records confirm them).
- Delhi and Chennai (urban) and rural Solan only; data from 2010–14.
- Only the baseline and first follow-ups are on BioLINCC; later follow-ups need the CARRS committee.

**Request RA01 and RA03. Skip RA02.**

## To do (you)

- **CARRS:** register at biolincc.nhlbi.nih.gov, open the study "Global Health Centers of Excellence (GHCoE) New Delhi", check data dictionaries ra01–ra03 for creatinine / urine albumin / events, then submit a request.
- **LASI-DAD:** register at g2aging.org, sign the Data Use Agreement, request Harmonized LASI-DAD plus the venous blood (VBS) assay file.
- Optional emails: APCAPS team (LSHTM), ICMR-INDIAB investigators, PURE collaboration office.

## Sources

- CARRS cohort profile: https://academic.oup.com/ije/article/51/6/e358/6525009
- BioLINCC GHCoE New Delhi: https://biolincc.nhlbi.nih.gov/studies/ghcoe_new_delhi/
- MILAN protocol (CARRS follow-up): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12574355/
- LASI-DAD data descriptor: https://www.nature.com/articles/s41597-023-01941-6
- LASI-DAD Wave 2 venous blood methods: https://pmc.ncbi.nlm.nih.gov/articles/PMC12312927
- LASI-DAD mortality risk score (renal markers): https://pmc.ncbi.nlm.nih.gov/articles/PMC13370638/
- Gateway to Global Aging, get data: https://g2aging.org/harmonized-data/get-data
- ICMR-INDIAB-22 kidney function: https://pmc.ncbi.nlm.nih.gov/articles/PMC12624749/
- ICKD baseline: https://academic.oup.com/ckj/article/15/1/60/6352495
- CKD epidemiology in India review: https://pmc.ncbi.nlm.nih.gov/articles/PMC3848478/
- PURE South Asia substudy: https://dx.doi.org/10.1093/eurheartj/ehac249
- APCAPS: https://www.lshtm.ac.uk/research/centres-projects-groups/apcaps and https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4190511/
- IEEE DataPort CKD: https://ieee-dataport.org/documents/chronic-kidney-disease-data-set
- Mendeley heart dataset: https://data.mendeley.com/datasets/dzz48mvjht/1
