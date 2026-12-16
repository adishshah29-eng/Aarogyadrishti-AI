# NFHS-5 (India 2019–21) variable mapping — proposed

Source: Household Member Recode `IAPR7EFL` (Stata). Variable names and codes below are read from
the file's own `.MAP` listing. Counts are aggregate profile output. Nothing has been trained yet.
Raw files live in `data/raw/india/nfhs5/` (git-ignored; licence forbids redistribution).

## Inputs (our feature ← NFHS-5 variable)

| Model feature | Variable(s) | Notes |
|---|---|---|
| age | `HV105` (also `HA1` women, `HB1` men) | 15–94; 95 = 95+, 98/99 = unknown |
| sex | `HV104` | 1 male, 2 female, 3 transgender (drop 3 and 9) |
| height / weight → BMI | women `HA3`,`HA2`; men `HB3`,`HB2` | height cm×10, weight kg×10 (1 decimal); only ~808k people have both |
| systolic / diastolic BP | `SHB25S/D`, `SHB29S/D` (2nd and 3rd readings) | DHS convention: average the 2nd and 3rd; 1st reading `SHB18S/D` kept as fallback. Codes 994–999 = refused/problem/missing |
| glucose (mg/dL) | `SHB74` | valid 20–498; 995/996/998/999 = not measured |
| hours since last ate | `SHB53` | 0–48; 99 missing. Fasting = 8 h or more |
| waist (cm) | `SH305` | 30–240; ~807k valid |
| smoking | `SH25` "smokes or uses tobacco" | **includes smokeless tobacco**; not the same as the app's cigarette question |
| resting pulse, cholesterol, uric acid, BUN, triglycerides | — | **not in NFHS-5**: left blank for these models |
| state / urban-rural / district | `HV024` (36 states/UTs), `HV025`, `SHDIST` (707 districts) | |
| survey weight | `SHWEIGHT` (state-level household weight), `HV005` | check which one the biomarker analysis should use before estimating prevalence |

## Candidate outcomes

| Outcome | Proposed definition | Variables |
|---|---|---|
| Hypertension | mean BP ≥ 140/90, **or** on BP medicine, **or** told high BP twice | `SHB25/29`, `SHB21`, `SHB20` |
| Diabetes | **fasting** (≥ 8 h) glucose ≥ 126 mg/dL, **or** on glucose medicine, **or** told high glucose twice | `SHB74`, `SHB53`, `SHB57`, `SHB56` |

## What the profile showed (aggregate)

- 2.84 M household-member rows; 2.08 M aged 15–94.
- Valid glucose: 1.81 M people. Valid first systolic BP: 1.85 M.
- **Fasted 8 h or more (with glucose): only 98,143 (5.4%)**; 1.71 M are non-fasting.
- Glucose ≥ 126 mg/dL: 14.2% of fasted vs 26.7% of non-fasted, so non-fasting readings must not be treated as fasting.
- Told high BP twice: 182,585; on BP medicine: 111,909. Told high glucose: 68,729; on glucose medicine: 51,733.
- 36 states/UTs, 707 districts, 24% urban. Tobacco (`SH25`): 536k yes, 1.54 M no, rest not asked.

## Open decisions

1. **Diabetes training set:** fasting subset only (~98k) is the honest match to the app's "fasting glucose" input. Non-fasting people would be used for hypertension only.
2. **Hypertension label:** the US model uses "ever told by a doctor". Measured BP ≥ 140/90 or on medicine is the standard survey definition and catches undiagnosed cases. This changes what the app's percentage means.
3. **Smoking:** the survey variable includes smokeless tobacco; decide whether to accept the mismatch or use women's/men's cigarette variables from the IR/MR files.
4. **Weights:** confirm which weight applies to the biomarker sample before computing any prevalence or calibration.
