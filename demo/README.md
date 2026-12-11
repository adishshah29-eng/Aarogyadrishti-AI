# Demo samples

Sample patients to type into the live app, and real held-out people to show that the
risk levels mean what they say. Made by `scripts/demo_samples.py`; every number below was
computed by the shipped models, so the app shows the same values. Re-run the script after
any retrain (`python scripts/demo_samples.py --render`).

The seven demo patients are **made up for the demo** (no model was trained on them). The
held-out people are **real survey participants the evaluated models never saw**.

Files: `patients.csv` (inputs and results), `heldout_examples.csv`, `risk_bands.csv`,
`sample_lab_report.pdf`; slides `reports/slides/demo_patients.png` and
`reports/slides/risk_bands_check.png`.

## Which patient to use

| | Patient | Index on the gauge | Use it to show |
|---|---|---|---|
| A | Ananya, 26F: Healthy young woman | 3 (Low) | a healthy person gets a calm, one-line result |
| B | Rohan, 45M: Healthy man in his 40s | 5 (Low) | age and sex add 0 points; the Doctor view explains small differences |
| C | Farhan, 55M: Overweight, but normal sugar | 17 (Low) | the old false alarm is fixed: normal sugar, diabetes stays low |
| D | Vikram, 50M: Pre-diabetes, overweight | 20 (Low) | pre-diabetes: HbA1c test and the change that helps most |
| E | Sunita, 58F: Known high BP, on treatment | 36 (Medium) | a known diagnosis shows as 'known', not a guess |
| F | Kamala, 66F: Kidney warning signs | 62 (High) | kidney warning signs; pairs with the sample lab report |
| G | Rajesh, 62M: Smoker with high sugar and BP | 93 (Critical) | critical case: summary, Doctor view, what-if simulator |

Suggested order for a 5-minute demo: **A** (healthy, nothing scary), **G** (critical: walk
through the summary, then *Show all details*, then drag sugar to 95 in the what-if simulator),
**C** (the old false alarm, now fixed), **E** (known high BP).

The gauge level comes from the 0-100 index; the headline follows the highest single result,
so the two can differ (C and D: index Low, headline "raised" because high BP is Medium).

## A · Ananya, 26 (female): Healthy young woman

- **Step 1:** age 26, Female, height 160 cm, weight 54 kg
- **Step 2:** BP 112 / 72, fasting sugar 86, cholesterol 165; leave every *I don't know* box ticked
- **Step 3:** smoking Never; high BP diagnosed before: No; BP medicine: No

**You'll see:** All your results are low. Keep up your routine checkups.  
Kidney disease **5%**, High blood pressure **4%**, Heart disease (10 yrs) **3%**, Diabetes **<1%**; Comorbidity Risk Index **2.9** (Low)  
Why: Your values are in healthy ranges.  
What to do: (1) Keep your yearly checkup.

**Say:** Everything is low and the summary is one line. A healthy person is not scared.

## B · Rohan, 45 (male): Healthy man in his 40s

- **Step 1:** age 45, Male, height 175 cm, weight 70 kg
- **Step 2:** BP 118 / 76, fasting sugar 92, cholesterol 180; untick *I don't know* and enter waist 84 cm, pulse 68
- **Step 3:** smoking Never; high BP diagnosed before: No; BP medicine: No

**You'll see:** All your results are low. Keep up your routine checkups.  
High blood pressure **12%**, Heart disease (10 yrs) **5%**, Kidney disease **3%**, Diabetes **1%**; Comorbidity Risk Index **5.4** (Low)  
Why: Your values are in healthy ranges.  
What to do: (1) Keep your yearly checkup.

**Say:** Low everywhere. In the Doctor view, the only differences from a healthy man of 45 are tiny; age and sex add exactly 0 points.

## C · Farhan, 55 (male): Overweight, but normal sugar

- **Step 1:** age 55, Male, height 172 cm, weight 82 kg
- **Step 2:** BP 124 / 80, fasting sugar 95, cholesterol 200; leave every *I don't know* box ticked
- **Step 3:** smoking Never; high BP diagnosed before: No; BP medicine: No

**You'll see:** Some results are raised. A few changes now can bring them down.  
High blood pressure **34%**, Heart disease (10 yrs) **17%**, Kidney disease **9%**, Diabetes **4%**; Comorbidity Risk Index **16.7** (Low)  
Why: Blood pressure 124/80 (raised) · Weight: BMI 28 (overweight) · Cholesterol 200 (borderline)  
What to do: (1) Mention these results at your next checkup and ask for a cholesterol test. (2) Bring blood pressure from 124/80 to 118/78 — your biggest improvement. (3) Lose 8 kg (to about 74 kg).

**Say:** The old version told people like him they would get diabetes. Now diabetes stays low because his fasting sugar is normal; weight shows up as a reason, not a diagnosis.

## D · Vikram, 50 (male): Pre-diabetes, overweight

- **Step 1:** age 50, Male, height 170 cm, weight 82 kg
- **Step 2:** BP 132 / 84, fasting sugar 112, cholesterol 215; untick *I don't know* and enter waist 98 cm, triglycerides 180
- **Step 3:** smoking Never; high BP diagnosed before: No; BP medicine: No

**You'll see:** Some results are raised. A few changes now can bring them down.  
High blood pressure **43%**, Heart disease (10 yrs) **18%**, Kidney disease **10%**, Diabetes **6%**; Comorbidity Risk Index **20.3** (Low)  
Why: Blood pressure 132/84 (raised) · Weight: BMI 28 (overweight) · Blood sugar 112 (prediabetes range)  
What to do: (1) Mention these results at your next checkup and ask for an HbA1c test and a cholesterol test. (2) Bring blood pressure from 132/84 to 118/78 — your biggest improvement. (3) Bring fasting sugar from 112 to 95 mg/dL.

**Say:** Sugar 112 is in the pre-diabetes range: the app asks for an HbA1c test and shows which change helps most.

## E · Sunita, 58 (female): Known high BP, on treatment

- **Step 1:** age 58, Female, height 158 cm, weight 68 kg
- **Step 2:** BP 136 / 86, fasting sugar 104, cholesterol 210; leave every *I don't know* box ticked
- **Step 3:** smoking Never; high BP diagnosed before: Yes; BP medicine: Yes

**You'll see:** Your other results are low. Keep following your blood-pressure treatment.  
Heart disease (10 yrs) **16%**, Kidney disease **13%**, Diabetes **7%**, High blood pressure **known**; Comorbidity Risk Index **35.7** (Medium)  
Why: Blood pressure 136/86 (raised) · Blood sugar 104 (prediabetes range) · Weight: BMI 27 (overweight)  
What to do: (1) Keep your yearly checkup and ask for an HbA1c test and a cholesterol test. (2) Keep taking your blood-pressure treatment as your doctor advised. (3) Bring blood pressure from 136/86 to 118/78 — your biggest improvement.

**Say:** High BP shows as 'known' instead of a guess, and the index counts it as certain.

## F · Kamala, 66 (female): Kidney warning signs

- **Step 1:** age 66, Female, height 155 cm, weight 62 kg
- **Step 2:** BP 150 / 92, fasting sugar 118, cholesterol 220; untick *I don't know* and enter uric acid 7.4, BUN 28, triglycerides 170
- **Step 3:** smoking Never; high BP diagnosed before: No; BP medicine: No

**You'll see:** Your results need a doctor's attention soon.  
High blood pressure **86%**, Kidney disease **81%**, Heart disease (10 yrs) **34%**, Diabetes **32%**; Comorbidity Risk Index **61.6** (High)  
Why: BUN 28 (high) · Blood pressure 150/92 (high) · Blood sugar 118 (prediabetes range)  
What to do: (1) See a doctor this month and ask for an HbA1c test and a kidney function test. (2) Bring fasting sugar from 118 to 95 mg/dL — your biggest improvement. (3) Bring blood pressure from 150/92 to 118/78.

**Say:** High BUN and uric acid with raised BP: kidney risk goes up and the app asks for a kidney function test.

## G · Rajesh, 62 (male): Smoker with high sugar and BP

- **Step 1:** age 62, Male, height 168 cm, weight 92 kg
- **Step 2:** BP 158 / 96, fasting sugar 168, cholesterol 250; untick *I don't know* and enter waist 108 cm, pulse 86, uric acid 7.8, triglycerides 260
- **Step 3:** smoking Current, 10 a day (the slider's starting value); high BP diagnosed before: No; BP medicine: No

**You'll see:** Your results need a doctor's attention soon.  
Diabetes **98%**, High blood pressure **91%**, Kidney disease **57%**, Heart disease (10 yrs) **51%**; Comorbidity Risk Index **92.8** (Critical)  
Why: Blood sugar 168 (diabetes range) · Blood pressure 158/96 (high) · Smoking  
What to do: (1) See a doctor this month and ask for an HbA1c test and a kidney function test. (2) Bring fasting sugar from 168 to 95 mg/dL — your biggest improvement. (3) Bring blood pressure from 158/96 to 118/78.

**Say:** Critical: see a doctor this month. Bringing sugar from 168 to 95 is his biggest improvement; try it in the what-if simulator.

## Real people the models never saw

Each model's recipe was retrained on the locked 80% training split and scored on the
untouched 20% test split, exactly how the test AUCs in `reports/model_metrics.json` were
measured. The shipped models were refitted on all rows, so they are not used here.

### Does a risk level mean what it says?

Share of held-out people in each band who really had the condition (number of people in brackets):

| Model | Low (<25%) | Medium (25-50%) | High (50-75%) | Critical (75%+) |
|---|---|---|---|---|
| Diabetes | 8% (1332) | 37% (155) | 58% (43) | 98% (53) |
| Kidney disease | 10% (792) | 36% (147) | 59% (59) | 85% (33) |
| Heart disease (10 yrs) | 12% (712) | 30% (125) | 46% (11) | none |
| High blood pressure | 11% (675) | 38% (340) | 61% (525) | 78% (88) |

False alarms: people **without** the condition whom the model put in High or Critical:

- Diabetes: 19 of 1,338 (1.4%)
- Kidney disease: 29 of 837 (3.5%)
- Heart disease (10 yrs): 6 of 719 (0.8%)
- High blood pressure: 225 of 1,037 (21.7%)

High BP has the most, because its label is "ever told by a doctor": 50 of the 225 flagged people already had a measured BP of 140/90 or more at the survey exam, so
many of them are probably undiagnosed rather than false alarms.

Heart is the weakest model (test AUC 0.69): it never reaches Critical and its bands are
a few points off. Say so; it predicts a 10-year future event from a single visit.

### A random sample of held-out people

Four people with the condition and four without, per model, drawn at random (seed 2026),
not picked by hand, so misses are included. All four models are in `heldout_examples.csv`.

**Diabetes** (NHANES 2021-23)

| Age | Sex | BMI | BP | Sugar | Chol | Smoker | Really had it | App said |
|---|---|---|---|---|---|---|---|---|
| 72 | M | 28.8 | 148/80 | 141 | 235 | no | yes | 87% (Critical) |
| 35 | M | 35.7 | 142/94 | – | 244 | yes | yes | 26% (Medium) |
| 41 | F | 33 | 102/69 | 120 | 239 | no | yes | 6% (Low) |
| 41 | F | 27.3 | 109/65 | 100 | – | no | yes | 2% (Low) |
| 24 | F | – | –/– | – | – | no | no | 2% (Low) |
| 57 | F | 28.7 | 121/66 | 92 | 190 | no | no | 3% (Low) |
| 62 | F | 29 | 116/71 | – | – | yes | no | 18% (Low) |
| 33 | F | – | –/– | – | – | no | no | 2% (Low) |

**Kidney disease** (NHANES 2017-18)

| Age | Sex | BMI | BP | Sugar | Chol | Smoker | BUN | Uric acid | Really had it | App said |
|---|---|---|---|---|---|---|---|---|---|---|
| 48 | M | 29.4 | 109/53 | – | 167 | yes | 13 | 4.9 | yes | 6% (Low) |
| 75 | F | 25.9 | 131/12 | – | 158 | no | 12 | 5.8 | yes | 20% (Low) |
| 68 | M | 42.4 | 134/87 | – | 218 | no | 16 | 8.5 | yes | 41% (Medium) |
| 65 | F | 25.9 | 110/72 | 106 | 118 | no | 20 | 5.8 | yes | 17% (Low) |
| 29 | M | 25.5 | 133/79 | – | 233 | no | 16 | 7.2 | no | 16% (Low) |
| 19 | F | 20.6 | 109/58 | – | 198 | no | 7 | 3.9 | no | 5% (Low) |
| 19 | F | 20.8 | 105/61 | – | 165 | no | 10 | 5.1 | no | 6% (Low) |
| 39 | F | 17.7 | 91/60 | – | 175 | yes | 9 | 3.3 | no | 5% (Low) |

A dash means the survey did not measure that value; the model saw a blank.

## Sample lab report (for the upload demo)

`sample_lab_report.pdf` is a **fictional** report for patient F (Kamala), clearly marked as a
sample. It prints urea instead of BUN, so the app shows its unit conversion
(urea 60 mg/dL -> BUN 28). Reading it needs a Gemini API key in the sidebar and internet access.

1. On Step 1, tick the consent box, upload the PDF, press *Read report*.
2. Check the values, press *Use these values*; type height 155 and weight 62, then BP 150 / 92
   (a lab report has no BP), and finish the wizard.
3. The results match patient F above.
