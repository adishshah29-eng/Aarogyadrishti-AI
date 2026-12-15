# AarogyaDrishti AI 🫀

**AarogyaDrishti AI** is an AI-powered clinical screening tool designed to predict comorbidity risk using routine checkup data. It chains multiple independent machine learning models to synthesize a single **Comorbidity Risk Index (CRI)**, capturing the clinical reality that metabolic and cardiovascular diseases do not occur in isolation.

> **Target Venue Alignment**: This project is structured around the standards of the *Machine Learning for Health (ML4H)* conference, emphasizing robust evaluation (ablation of chaining gains), model calibration, and clinical transparency.

---

## 🔬 Core Innovation: Risk Chaining Architecture

Traditional medical AI predicts diseases in silos (e.g., a Diabetes model, a Heart Disease model). AarogyaDrishti uses a **chained architecture**:
1. **Upstream Models**: Independent XGBoost models predict *Diabetes* and *CKD* from patient vitals.
2. **Feature Propagation**: These upstream probabilities are added as genuine input features to the downstream *Heart Disease* and *Hypertension* models — the shipped `.pkl` models are trained with `diabetes_risk` and `ckd_risk` in their feature set, so the propagation happens at inference time, not merely as a post-hoc weighting.
3. **Synthesis**: The four predictions are combined into a weighted Comorbidity Risk Index (CRI) with clinical interaction terms.

### The Evidence for Chaining
We measure the chaining effect on the deployed models and report it as it is:
* **Deployed-model ablation** (5-fold CV on the 80% train split; upstream scores are cross-fitted, so no person is scored by an upstream model that was trained on them): Heart Disease chained AUC **0.733** vs isolated **0.730** (+0.0032), vs the plain Framingham feature set 0.726; Hypertension chained **0.810** vs isolated **0.809** (+0.0008).
* **Bottom line**: chaining is a *small* gain (well under one AUC point), not a blanket accuracy improvement. Its main value is that the downstream models and the CRI can say how much of a person's heart or blood-pressure risk comes through diabetes or kidney risk.
* The older cross-dataset ablation in `reports/chaining_results.md` is **not valid** (unit bugs in `src/chaining/chain_engine.py`, SMOTE still on) and is kept only until it is re-run.

---

## 🛠️ Tech Stack & Clinical Validation

- **Models**: 4 XGBoost classifiers trained on **real survey data only** — no SMOTE or other synthetic rows. Each model's output is **Platt-calibrated** on out-of-fold predictions, so 20% means about 20 in 100 people with those numbers have the condition (or, for heart, develop it within 10 years).
- **Clinically sensible by construction**: established risk factors (age, BMI, blood pressure, glucose, cholesterol, smoking, waist, triglycerides, uric acid, BUN, pulse) are **monotonic** — raising one can never lower a risk. Without this the models learned survey artifacts: people already diagnosed with diabetes are often on statins, so high cholesterol looked protective.
- **Missing values stay missing**: a value the patient does not know (or a survey did not measure) is passed to XGBoost as a blank, which it learned to handle from the survey data. Nothing is filled with a made-up "typical" value, except inputs that are missing in under 2% of training rows.
- **Explainability**: each result is compared with **a healthy person of the same age and sex** (fasting sugar 90, BP 115/75, BMI 22, cholesterol 180, non-smoker), using baseline Shapley values (TreeSHAP with that one reference row), so age and sex contribute exactly zero and the points add up to the gap between the two. Factors are grouped into **what you can change**, **your other results** (diabetes / kidney likelihood feeding heart and BP) and **what you can't change**. Values are in **percentage points** of the calibrated risk shown on the card, folded back into the inputs the patient entered (no "lipid interaction" or "pulse pressure" jargon), each with its guideline range (ADA, ACC/AHA 2017, WHO, NCEP, IDF South Asian waist). Skipped fields are never blamed, and an unhealthy value is never shown as "keeping risk down". A separate **"What would lower your risk most"** panel re-scores the person with each realistic change (weight, sugar, BP, cholesterol, triglycerides, smoking).
- **Frontend**: Streamlit with custom "Clinical Light" design system using Plotly.
- **Evaluation**: one **locked stratified 80/20 split** (seed 42) per dataset. Hyperparameters are tuned with 5-fold CV on the 80% split only (objective: log loss); the 20% test split is scored once. Every metric is in `reports/model_metrics.json`, written by `scripts/retrain_all.py`. CKD and Heart are also tested on **NHANES 2021–23**, a cohort neither was trained on (`reports/external_validation.md`).
- **Lab-report reading**: An optional upload on wizard Step 1. A PDF, photo, or Word file is read in memory and used to pre-fill the form. The file is not saved. The consent line does not name the reading service.

### Features
* **Simple view first**: the results open on a short patient summary: one headline, the four results as coloured chips, the top three reasons ("Blood sugar 168 (diabetes range) · Blood pressure 158/96 (high) · Smoking") and at most three steps (when to see a doctor, which test to ask for, the single change that helps most). It is written by fixed rules from the model outputs (`src/explainability/summary.py`), not by a language model. **Doctor view** adds the per-condition explanations, the values used, model evidence and the what-if simulator; advice is given once, in the summary, not repeated on every card.
* **Checkup-Safe Inference**: The required inputs are a routine checkup: age, sex, height and weight, blood pressure, fasting glucose, total cholesterol and smoking. Waist, resting pulse, triglycerides, uric acid and BUN are optional and start as "I don't know"; adding them makes the estimate more specific.
* **What-If Simulator**: Clinicians can adjust modifiable factors (e.g., BMI, Glucose) and observe real-time impacts on the Comorbidity Risk Index.
* **Clinical Guardrails**: Built-in input validation prevents physiologically impossible data points (e.g., Systolic BP < Diastolic BP).
* **Research Transparency**: The dashboard includes a dedicated "Model Evidence & Research Validation" panel detailing accuracy, chaining deltas, and ethical limitations.
* **Lab-report pre-fill**: On Step 1, a patient can upload a blood-test PDF, image (PNG/JPG/WEBP), TXT, or DOCX. Accepted files are at most 10 MB. Values are shown for review before they fill the wizard.

---

## 🚀 Setup & Execution

1. **Clone the repository**
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   Paper figures also need Matplotlib, which is not in that file: `pip install matplotlib`.
3. **Lab-report key** (only if you want upload reading). From the repo root, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put the key in quotes:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
   `.streamlit/secrets.toml` is git-ignored. Streamlit reads it only when the app is started from this folder. On Streamlit Community Cloud, paste the same two lines into **Settings → Secrets** — the local file is not uploaded with the repo. Without a key, the sidebar accepts one for that browser session only, and the rest of the wizard still works.
4. **Run the Dashboard** from the repo root:
   ```bash
   python -m streamlit run src/dashboard/app.py
   ```

The reader uses `gemini-3.5-flash` with thinking kept minimal. `gemini-2.5-flash` is no longer available to new keys, and `gemini-3.8-flash` was returning 503s. If `gemini-3.5-flash` is overloaded, the app tries `gemini-3.5-flash-lite` once. Override the model with `GEMINI_MODEL` in `secrets.toml`.

---

## 📊 Results

| Model | Training data | CV AUC (80% train split) | Held-out test AUC | Test Brier (baseline) | Mean predicted vs actual (test) | Test n |
|---|---|---|---|---|---|---|
| Diabetes (have it now) | NHANES 2021–23, 7,912 adults | 0.864 | 0.861 | 0.088 (0.131) | 14.6% vs 15.5% | 1,583 |
| CKD markers (now) | NHANES 2017–18, 5,154 adults | 0.801 | 0.805 | 0.115 (0.153) | 19.2% vs 18.8% | 1,031 |
| Heart disease (10-year) | Framingham, 4,240 adults | 0.733 | 0.695 | 0.121 (0.129) | 14.9% vs 15.2% | 848 |
| High blood pressure (now) | NHANES 2021–23, 8,139 adults | 0.810 | 0.801 | 0.173 (0.231) | 36.2% vs 36.3% | 1,628 |

Brier baseline = always predicting the average rate; every model beats it. Mean predicted vs actual checks calibration (no SMOTE inflation).

**Screening cut-off for 85% recall (chosen on training CV, scored on the held-out test):**

| Model | Cut-off | Test recall | Test specificity | Flagged | Recall at app's 25% line |
|---|---|---|---|---|---|
| Diabetes | 11.7% | 83.3% | 71.5% | 37.0% | 54.7% |
| CKD markers | 9.7% | 88.7% | 48.9% | 58.2% | 59.8% |
| Heart disease (10-year) | 10.3% | 81.4% | 47.6% | 56.8% | 32.6% |
| High blood pressure | 28.3% | 86.0% | 61.1% | 56.0% | 87.5% |

The cut-off is the highest probability that catches at least 85% of cases in training cross-validation; test recall can land a little above or below 85%. The app's Low/Medium/High bands are unchanged, and the 50%-cut-off sensitivity quoted in the Limitations section below is not the screening operating point.


**Algorithm comparison** (`reports/algorithm_comparison.md`): eight algorithms (logistic regression, SVM, random forest, LightGBM, KNN, naive Bayes, MLP, XGBoost) on identical data, split, blank handling and calibration. Best held-out test AUC per disease (XGBoost in brackets): Diabetes 0.875 LightGBM (0.861), CKD 0.807 logistic regression (0.806), Heart 0.701 logistic regression (0.695), High blood pressure 0.813 MLP (0.801). Most differences from XGBoost are within bootstrap noise; see the report for the confidence intervals. Regenerate with `python -m scripts.compare_algorithms`.

**External validation (NHANES 2021–23, people neither model was trained on):** CKD AUC **0.805** (n = 5,658, mean predicted 17.0% vs actual 17.2%); Heart AUC **0.788** (n = 7,772). Heart is a 10-year model scored here against current self-reported heart disease, so only its AUC is comparable. Diabetes and Hypertension train on this cohort, so their honest estimate is the held-out test above.

**Demo samples**: `demo/README.md` has seven fictional patients to type into the app (with the exact results it shows), real held-out examples, a risk-band check and a sample lab report; regenerate with `python scripts/demo_samples.py --render`.

**Architecture diagrams**: `docs/architecture/high_level.html` and `docs/architecture/low_level.html` (open in a browser), with 16:9 slide images in `reports/slides/architecture_*.png`. Regenerate with `python scripts/architecture_diagrams.py --png`.

**Do the models reason like the guidelines?** `reports/slides/` has two slide figures (`python -m scripts.cutoff_figures`): the diabetes model's sugar effect is flat below 100, starts rising at 100 and climbs steepest through 126 (ADA); the high-BP model's effect turns positive at about 120–125 mmHg and rises fastest through stage 1 (ACC/AHA 2017). No cut-off is programmed in.

CKD with serum creatinine added (a routine kidney blood test) reaches CV AUC **0.828**; the shipped model does not require it.

## 📄 IEEE paper figures

`scripts/paper_artifacts.py` reuses the locked held-out split from `scripts/generate_eval_cache.py` (stratified 20%, `random_state=42`, no resampling, shipped features and chaining). It writes `reports/paper/`:

| File | Contents |
|---|---|
| `roc_curves.png` / `.pdf` | All four ROC curves, single-column IEEE size (3.4 × 2.8 in, 300 dpi) |
| `calibration_curves.png` / `.pdf` | Reliability curves, 10 quantile bins, Brier score in the legend |
| `diabetes_thresholds.csv` | Default 0.5, Youden's J, and the highest threshold with sensitivity ≥ 85% |
| `test_set_summary.csv` | Held-out size and prevalence |
| `environment_info.txt` | Library versions, hardware, `model.get_params()`, and the CRI formula |

Retrain everything and regenerate these files with:
```bash
python -m scripts.retrain_all && python -m scripts.generate_eval_cache \
  && python -m scripts.run_external_validation && python -m scripts.paper_artifacts
# optional: eight-algorithm comparison (about 10 minutes)
python -m scripts.compare_algorithms
```

---

## ⚠️ Limitations & Ethics
AarogyaDrishti AI is a **screening tool, not a diagnostic instrument**. It is intended to triage patients and highlight unseen risk vectors, but **results must be reviewed by a qualified clinician**.
* **What the numbers mean**: Diabetes, CKD and Hypertension estimate the likelihood of having the condition **now** (diagnosed or detectable by a lab test). Heart estimates the risk of coronary heart disease **within 10 years**. The cards say which.
* **Diabetes data**: NHANES 2021–2023 (7,912 adults). The label is HbA1c ≥ 6.5% or a doctor diagnosis. Held-out AUC 0.861, CV AUC 0.864. At a 50% cut-off sensitivity is only 31.4%, which is why the app shows a calibrated likelihood instead of a yes/no.
* **Heart data**: Framingham Heart Study (4,240 records, 10-year CHD). Predicting future CHD from routine features is hard: CV AUC 0.733, held-out AUC 0.695 on only 848 people (wide confidence interval).
* **CKD data**: NHANES 2017–2018 (5,154 adults). CKD is eGFR < 60 (race-free CKD-EPI 2021) or urine ACR ≥ 30. Held-out AUC 0.805, CV AUC 0.801.
* **Not yet validated on Indian patients.** All training data is from the USA. South Asians develop diabetes and heart disease at lower BMI and younger ages, so absolute numbers may be underestimated; validating on Indian data (e.g. LASI, NFHS-5) is the next step.
* **Cross-dataset chaining caveat**: the upstream Diabetes/CKD scores used to train Heart and Hypertension are computed on datasets that lack some of their inputs (those are left blank), so they carry less signal at training time than at live inference.
* **General bias**: The models are trained on public datasets (NHANES, Framingham) which carry demographic biases. Hypertension uses a doctor-diagnosed label, which is narrower than a measured-BP definition and is partly self-reported at the exam.
