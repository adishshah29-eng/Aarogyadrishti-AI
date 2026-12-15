# Getting Indian patient data: NFHS-5 and LASI

Both are free, individual-level datasets with location. They must be requested by a person
(account, ID, data-use terms). Nothing here has been submitted. Links and steps come from a
research pass that could not open some official pages, so confirm each on the official site.

| | NFHS-5 (2019–21) | LASI Wave 1 (2017–19) |
|---|---|---|
| Who | MoHFW / IIPS, distributed by the DHS Program | IIPS (with Harvard, USC) |
| Covers | ~700,000 adults 15+; measured BP, height/weight, waist, **random** glucose, smoking | Adults 45+; measured BP, anthropometry, HbA1c (dried blood spot), smoking; self-reported heart/kidney disease |
| Location | State, district, urban/rural | State, urban/rural |
| Missing | Cholesterol, lipids, kidney tests, heart disease | Ages under 45, cholesterol, kidney tests |
| Use here | Train/refit Diabetes and Hypertension | Test Diabetes and Hypertension on ages 45+ |

## To do (you)

1. **NFHS-5 / DHS Program**
   - Register at dhsprogram.com, then Data → Access instructions → request India 2019–21.
   - Download the individual women's, men's and household-member (PR) recodes. Ask for GPS data separately only if you need cluster locations.
2. **LASI**
   - On the IIPS website (iipsindia.ac.in, LASI data page) fill in the data request form, attach a government ID, and send it to the address the form gives (an older source said datacenter@iips.net; confirm on the site).
3. Put the downloaded files under `data/raw/india/nfhs5/` and `data/raw/india/lasi/` (do not commit them: licences usually forbid redistribution; add them to `.gitignore`).
4. Tell me when they are in place. I will then build the cleaning scripts from the data dictionaries that come with the files.

## Text to paste into the request forms

**Project title:** Screening risk models for diabetes and hypertension from routine checkup values in Indian adults

**Description:** We are building a non-commercial research tool that estimates the likelihood
of diabetes and hypertension from routine checkup values (age, sex, height, weight, blood
pressure, glucose, smoking). Current models were trained on US survey data (NHANES) and have
not been validated on Indian populations. We will use the data to train and externally
validate models on Indian adults, and to check how performance and calibration vary by state
and by urban/rural residence. Only de-identified individual records will be used. We will not
attempt to identify individuals or households, will not share the raw data, and will report
only aggregate results.

## Decisions waiting on the data

- **Glucose:** NFHS-5 glucose is mostly non-fasting, so the model needs a fasting/non-fasting flag or a separate target definition.
- **Missing inputs:** NFHS-5 has no cholesterol; the models must treat it as blank.
- **Location:** use state or region plus urban/rural; district is too sparse for biomarker outcomes.
- **Weights:** apply the surveys' sampling weights when estimating prevalence or calibration.
- **Kidney and heart:** keep the US-trained models; only validate and recalibrate them if CARRS or APCAPS access is obtained.
