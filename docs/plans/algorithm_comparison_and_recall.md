# Implementation plan: 8-algorithm comparison + 85% recall screening cut-offs

**For:** a coding agent (Sonnet, medium effort) working in this repository.
**Read this whole file before writing code.** Follow the phases in order and run each
phase's checks before moving on. If a check fails and the fix is not obvious, stop and
report to the user instead of improvising.

---

## 1. Goal

1. **Recall reporting for the four shipped models.** For each model, pick a *screening
   cut-off*: the highest probability threshold that catches at least **85%** of people
   with the condition (recall / sensitivity ≥ 0.85). Report recall, specificity, PPV, NPV
   and % of people flagged at that cut-off, plus at the app's existing 25% and 50% lines.
   Show this in `reports/model_metrics.json`, the README and the dashboard evidence panel.
2. **Compare eight algorithms** on exactly the same data, features, split, missing-value
   handling, calibration and recall target, for all four diseases:
   Logistic Regression, SVM, Random Forest, LightGBM, KNN, Gaussian Naive Bayes,
   MLP (neural network), XGBoost (the shipped recipe).
   Output a report for the paper: `reports/algorithm_comparison.md`,
   `reports/algorithm_comparison.json`, `reports/paper/algorithm_comparison.csv`.

## 2. Out of scope — do NOT do these

- Do not change the shipped model type (XGBoost), its features, hyperparameters,
  monotonic constraints, or `configs/tuned_hyperparams.json`.
- Do not change the app's risk bands (25 / 50 / 75 → Low / Medium / High / Critical),
  the summary wording (`src/explainability/summary.py`) or the disease cards. The
  screening cut-off is **reported only**; whether the app should use it is a later
  product decision for the user.
- Do not use SMOTE, any oversampling, or `class_weight='balanced'` / `scale_pos_weight`.
  Recall is reached by choosing a threshold, not by re-weighting (re-weighting breaks the
  calibration the app relies on).
- Do not choose any threshold or hyperparameter using the 20% test split.
- Do not delete or refactor legacy code (`src/chaining/chain_engine.py`,
  `src/data_pipeline.py`, `src/explainability/shap_engine.py`) — separate task.
- Do not edit `scripts/paper_artifacts.py`. (Note for the report: its
  `diabetes_thresholds.csv` picks thresholds on the test split; the new screening
  cut-offs replace that approach. Mention this in the comparison report, don't fix it.)
- Do not push to `main` and do not open a pull request unless the user asks.

## 3. What you need to know about the repo (read these files first)

- `src/models/common.py` — shared training/eval. Key pieces:
  - `locked_split(y)` → the one stratified 80/20 split (seed 42). Everything uses it.
  - `cross_validate(df, target, fit_fn, predict_fn)` → `(metrics, oof_probs)`; pooled
    5-fold CV. It `reset_index`es `df`, so `oof_probs` is in the row order of `df`.
  - `holdout(df, target, fit_fn, predict_fn)` → `(metrics, y_test, test_probs, model_data)`.
  - `fit_platt(margins, y)` / `apply_platt(cal, margins)` → Platt calibration on
    out-of-fold scores (logit-scale input).
  - `fill_values_for(train_df, raw_features)` → medians only for features blank in < 2%
    of rows. Every other blank stays NaN.
  - `evaluate(y, p, threshold=0.5)` → current metric dict (has `sensitivity` = recall at 0.5).
- `src/models/diabetes_model.py`, `ckd_model.py` (upstream) and `heart_model.py`,
  `hypertension_model.py` (chained, via `src/models/chained.py::ChainedRecipe`).
  Each module exposes: `NAME`, `TARGET`, `FEATURES`, `load_training_frame()`,
  `design_matrix(df, fill_values, features=None)`, `fit(train_df)`,
  `predict_frame(model_data, df)`, `train_and_evaluate()`.
  - Raw features for fills: diabetes `RAW_FEATURES`; CKD `RAW_CHECKUP_FEATURES`;
    chained models `module.RECIPE._raw_needed(module.FEATURES)`.
  - Chained `load_training_frame()` already contains cross-fitted `diabetes_risk` /
    `ckd_risk` columns (it prints "cross-fitted ..." lines; that is normal and slow the
    first time).
- `scripts/retrain_all.py` → retrains all four and writes `reports/model_metrics.json`.
- `src/dashboard/app.py` → "🔬 For Doctors & Researchers: Technical Details" expander
  (search for `Model performance on unseen people`) reads `reports/model_metrics.json`
  through `metrics_for(name)`.
- Tests: `python -m pytest -q --ignore=tests/test_wizard_e2e.py` (105 pass today, ~20 s).

**Reference numbers you must reproduce** (held-out 20% test split, shipped XGBoost):

| Model | Test AUC | Recall @ 0.50 | Recall @ 0.25 | Flagged @ 0.25 |
|---|---|---|---|---|
| Diabetes | 0.861 | 0.31 | 0.55 | 16% |
| CKD | 0.805 | 0.32 | 0.60 | 23% |
| Heart | 0.695 | 0.04 | 0.33 | 16% |
| Hypertension | 0.801 | 0.66 | 0.87 | 59% |

## 4. Setup

```bash
pip install -r requirements.txt -r requirements-dev.txt
pip install lightgbm==4.7.0
```
Add `lightgbm==4.7.0` to `requirements.txt` under a new comment
`# Research only: scripts/compare_algorithms.py (not used by the app).`

Before changing anything, run the tests and confirm 105 pass.

---

## Phase 1 — Screening cut-off helpers (`src/models/common.py`)

Add three functions (pure numpy, no new imports beyond what's there):

```python
TARGET_RECALL = 0.85
APP_BANDS = (0.25, 0.50)


def screening_threshold(y, p, target_recall: float = TARGET_RECALL) -> float:
    """Highest threshold t with recall(p >= t) >= target_recall on (y, p).
    Pass OUT-OF-FOLD training predictions here, never test predictions."""
    y = np.asarray(y).astype(int)
    pos = np.sort(np.asarray(p, dtype=float)[y == 1])[::-1]
    if len(pos) == 0:
        raise ValueError("no positive cases")
    k = int(np.ceil(target_recall * len(pos)))
    return float(pos[k - 1])


def operating_point(y, p, threshold: float) -> dict:
    """Metrics when everyone with p >= threshold is flagged."""
    y = np.asarray(y).astype(int)
    flag = np.asarray(p, dtype=float) >= threshold
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum())
    div = lambda a, b: float(a / b) if b else 0.0
    rec, prec = div(tp, tp + fn), div(tp, tp + fp)
    return {
        "threshold": float(threshold),
        "recall": rec,
        "specificity": div(tn, tn + fp),
        "ppv": prec,
        "npv": div(tn, tn + fn),
        "flagged": div(tp + fp, len(y)),
        "f1": div(2 * prec * rec, prec + rec),
        "confusion": [tn, fp, fn, tp],
    }


def screening_report(y_cv, p_cv, y_test, p_test, target_recall: float = TARGET_RECALL) -> dict:
    """Cut-off chosen on CV (out-of-fold) predictions, then applied unchanged to test."""
    t = screening_threshold(y_cv, p_cv, target_recall)
    return {
        "target_recall": target_recall,
        "threshold": t,
        "cv": operating_point(y_cv, p_cv, t),
        "test": operating_point(y_test, p_test, t),
        "bands_test": {f"{b:.2f}": operating_point(y_test, p_test, b) for b in APP_BANDS},
    }
```

**Check:** CV recall at the chosen threshold is always ≥ 0.85 by construction. Test recall
can be a little above or below 0.85 — that is expected and honest; do not "fix" it.

## Phase 2 — Add screening results to the four models

Change each `train_and_evaluate()` to keep the probabilities it currently throws away
(`_`) and add a `"screening"` key. Do not change anything else they return or save.

- `diabetes_model.py` and `ckd_model.py`:
  ```python
  train_df = df.iloc[train_idx]
  cv, cv_probs = common.cross_validate(train_df, TARGET, fit, predict_frame)
  test, y_test, test_probs, _ = common.holdout(df, TARGET, fit, predict_frame)
  screening = common.screening_report(train_df[TARGET].to_numpy(), cv_probs, y_test, test_probs)
  ```
  Return `{'checkup_safe': {'cv': cv, 'test': test, 'screening': screening}, ...}`
  (CKD keeps its `with_creatinine` entry). Print one line:
  `Screening cut-off {t:.3f}: CV recall … | test recall … specificity … flagged …`.
- `src/models/chained.py::ChainedRecipe.train_and_evaluate`: in the variants loop, keep
  the OOF probs of the `'chained'` variant; capture `y_test, test_probs` from `holdout`;
  set `results['chained']['screening'] = common.screening_report(...)`. Isolated and
  baseline variants get no screening entry.

### Retrain safely

Retraining rewrites `models/*.pkl`. It is seeded and should reproduce the same models,
but verify:

1. **Before** retraining, save reference predictions of the shipped models:
   write a scratch script (outside the repo, e.g. `/tmp/ref_preds.py`) that loads each of
   the four training frames, calls `module.predict_frame(module._load_model_data(), df)`
   and saves the arrays with `np.save`.
2. Run `python -m scripts.retrain_all` (slow — run it in the background and wait).
3. Re-run the scratch script against the new `.pkl`s and compare:
   `max |old - new| < 1e-6` for all four. **If any model differs more, stop: restore the
   old models with `git checkout -- models/`, keep the code changes, and tell the user.**
4. `git diff reports/model_metrics.json`: every existing number must be unchanged
   (only `_generated` and the new `screening` blocks may differ). The `bands_test` recall
   values must match the reference table in §3 (±0.01).

## Phase 3 — Show it (dashboard + README)

- **Dashboard** (`src/dashboard/app.py`, inside the Technical Details expander, right after
  the "Model performance on unseen people" table and caption): add a sub-heading
  **"Screening cut-offs (catch at least 85% of cases)"** and a table, one row per model,
  from `metrics_for(name).get('screening')`:
  `Model | Cut-off | Recall (test) | Specificity | People flagged | Recall at the app's 25% line`.
  Format probabilities as percentages (`f"{t:.1%}"`). Skip a model whose entry is missing.
  Caption: *"Each cut-off is chosen on the training split's cross-validation so that at
  least 85% of people with the condition are flagged, then checked once on the held-out
  test split. The app's Low/Medium/High bands are unchanged."*
  Use the same `st.dataframe(..., use_container_width=True, hide_index=True)` style as the
  table above it. Do not touch the cards, gauges, summary or bands.
- **README.md**, "📊 Results": add a second table *"Screening cut-off for 85% recall
  (chosen on training CV, scored on the held-out test)"* with columns
  `Model | Cut-off | Test recall | Test specificity | Flagged | Recall at app's 25% line`,
  filled from the new JSON. Add one sentence: the 0.5-cut-off sensitivity quoted in the
  Limitations section is not the screening operating point.

## Phase 4 — Algorithm registry (`src/models/algorithms.py`, new file)

One registry entry per algorithm. Every estimator is wrapped in a `Pipeline` whose last
step is named `"model"`, so grid keys are always `model__<param>`.

| key | Estimator (random_state=42 where accepted) | Blanks | Score used for calibration | Grid (`model__…`) |
|---|---|---|---|---|
| `logistic_regression` | `LogisticRegression(max_iter=5000)` | impute | `predict_proba` | `C`: 0.01, 0.1, 1, 10 |
| `svm` | `SVC(kernel="rbf")` (probability=False) | impute | `decision_function` | `C`: 0.1, 1, 10; `gamma`: "scale", 0.01 |
| `random_forest` | `RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=1)` | native NaN | `predict_proba` | `max_depth`: None, 8, 12; `min_samples_leaf`: 5, 20 |
| `lightgbm` | `LGBMClassifier(learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=20, n_jobs=1, verbose=-1)` | native NaN | `predict_proba` | `n_estimators`: 200, 400; `num_leaves`: 7, 15, 31 |
| `knn` | `KNeighborsClassifier()` | impute | `predict_proba` | `n_neighbors`: 15, 31, 51, 101; `weights`: "uniform", "distance" |
| `naive_bayes` | `GaussianNB()` | impute | `predict_proba` | `var_smoothing`: 1e-9, 1e-7, 1e-5 |
| `mlp` | `MLPClassifier(early_stopping=True, max_iter=500)` | impute | `predict_proba` | `hidden_layer_sizes`: (32,), (64, 32); `alpha`: 1e-4, 1e-2 |
| `xgboost` | **the shipped recipe** — use `module.fit` / `module.predict_frame` unchanged | native NaN | (already calibrated) | none (already Optuna-tuned) |

- "impute" pipeline: `SimpleImputer(strategy="median", add_indicator=True)` →
  `StandardScaler()` → model. (The indicator columns tell the model a value was blank.)
- "native NaN" pipeline: just the model.
- Do not set `penalty` on LogisticRegression (default L2); only tune `C`.
- Suppress `ConvergenceWarning` for MLP/LR inside the script, not globally.

Shared helpers in the same file:

```python
def raw_score(spec, est, X) -> np.ndarray:
    """Logit-scale score for Platt calibration."""
    if spec.score == "decision":
        return est.decision_function(X)
    p = np.clip(est.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibrated_generic(build, X, y):
    """Same protocol as common.fit_calibrated: Platt fitted on 5-fold out-of-fold scores
    (StratifiedKFold, shuffle, seed 42), then the final estimator refitted on all rows."""


def fill_values(module, train_df) -> dict:
    if hasattr(module, "RECIPE"):
        return common.fill_values_for(train_df, module.RECIPE._raw_needed(module.FEATURES))
    return common.fill_values_for(train_df, getattr(module, "RAW_CHECKUP_FEATURES", module.RAW_FEATURES))


def make_fit_predict(module, spec, params):
    """fit_fn(train_df) / predict_fn(model_data, df) pair compatible with
    common.cross_validate and common.holdout. Fills are recomputed from train_df,
    X = module.design_matrix(df, fills, module.FEATURES).astype(float),
    y = train_df[module.TARGET].astype(int)."""
```

Index safety: `design_matrix` keeps the input index; use positional `.iloc` for folds and
pass `y` as a Series built from the same frame so rows stay aligned.

## Phase 5 — Comparison script (`scripts/compare_algorithms.py`, new file)

CLI: `python -m scripts.compare_algorithms [--diseases diabetes ckd heart hypertension]
[--algorithms <keys>] [--quick] [--force]`.

For each disease module × algorithm:

1. `df = module.load_training_frame().reset_index(drop=True)`;
   `train_idx, test_idx = common.locked_split(df[module.TARGET])`; `train_df = df.iloc[train_idx]`.
2. **Tune** (skip for xgboost): build X_train with fills from `train_df`;
   `GridSearchCV(pipeline, grid, cv=StratifiedKFold(5, shuffle=True, random_state=42),
   scoring="roc_auc", n_jobs=-1, refit=False)`. Tuning objective is AUC (ranking) because
   every model is Platt-calibrated afterwards; log loss would unfairly punish models that
   are only uncalibrated before that step. Record `best_params_`.
3. **CV metrics:** `cv, cv_probs = common.cross_validate(train_df, TARGET, fit_fn, predict_fn)`
   with `make_fit_predict(module, spec, best_params)`; for xgboost use `module.fit` /
   `module.predict_frame`.
4. **Test metrics:** `test, y_test, test_probs, _ = common.holdout(df, TARGET, fit_fn, predict_fn)`.
5. **Screening:** `common.screening_report(train_df[TARGET], cv_probs, y_test, test_probs)`.
6. **Bootstrap** (1,000 resamples of the test set, `np.random.default_rng(42)`, same
   resample indices for every algorithm of a disease): 95% CI for test AUC and for test
   recall at that algorithm's screening cut-off, plus the paired difference in AUC vs
   xgboost with its 95% CI. Skip a resample that has only one class.
   (Store `test_probs` per algorithm in memory so the paired bootstrap can run after all
   algorithms of a disease finish; xgboost must run first or be loaded from cache.)
7. Record seconds taken.

**Caching / resumability:** after each (disease, algorithm) write the result into
`reports/algorithm_comparison.json` (and the test probabilities into
`reports/algorithm_comparison_probs.npz` for the bootstrap). Skip pairs already present
unless `--force`. A full run can take 30–60 min (SVM and MLP are slowest) — run it in the
background and log progress lines.

`--quick`: subsample `train_df` to 1,500 rows (stratified), 2-fold everything, first grid
value only, 100 bootstrap resamples, and write to `/tmp/algorithm_comparison_quick.json`
instead of `reports/`. Use it as a smoke test before the full run.

**Outputs after a full run:**

- `reports/algorithm_comparison.json` — per disease × algorithm: `best_params`, `cv`,
  `test`, `screening`, `bootstrap`, `seconds`, plus `_protocol` and `_generated`.
- `reports/paper/algorithm_comparison.csv` — one row per disease × algorithm:
  `disease, algorithm, cv_auc, test_auc, test_auc_ci_low, test_auc_ci_high,
  delta_auc_vs_xgb, delta_ci_low, delta_ci_high, test_brier, brier_baseline,
  screening_threshold, test_recall, test_recall_ci_low, test_recall_ci_high,
  test_specificity, test_flagged`.
- `reports/algorithm_comparison.md` — generated by the script (not hand-written):
  1. Protocol (same split, features, blanks, calibration, 85% recall chosen on CV, test
     scored once, no oversampling).
  2. One table per disease, sorted by test AUC, columns as the CSV (rounded, CIs as
     "0.861 (0.84–0.88)").
  3. A capabilities table (static text):
     `Algorithm | Handles blanks itself | Can force risk factors to only raise risk | Exact fast SHAP`
     — XGBoost yes/yes/yes; LightGBM yes/yes (not used here)/yes; Random Forest yes/no/yes;
     LR, SVM, KNN, NB, MLP no/no/no (LR: coefficients are interpretable).
  4. A short "Reading this" paragraph generated from the numbers: which algorithms'
     AUC CI vs XGBoost overlaps zero (i.e. no clear difference), and the note that the
     earlier `reports/paper/diabetes_thresholds.csv` chose thresholds on the test split.
  Do not write conclusions the numbers don't support.

## Phase 6 — Tests (`tests/test_screening_and_comparison.py`, new file)

Keep every test fast (< 10 s total, no full training):

1. `screening_threshold` on synthetic data reaches ≥ 0.85 recall and is the highest such
   threshold (one step higher drops below 0.85); raises on no positives.
2. `operating_point` on a hand-made 8-row example returns the exact confusion/recall/
   specificity/flagged values.
3. `reports/model_metrics.json`: all four models have `screening` with
   `cv.recall >= 0.85` and `0 < threshold < 1`; `bands_test["0.25"]` recall matches the §3
   table within 0.01.
4. Registry: each of the 7 non-XGB specs fits via `make_fit_predict` on a small synthetic
   frame **with NaNs** shaped like the diabetes design matrix (use
   `diabetes_model.load_training_frame().sample(400, random_state=0)`), and returns
   probabilities in [0, 1] of the right length.
5. If `reports/algorithm_comparison.json` exists: its xgboost `test.auc` equals the
   matching `reports/model_metrics.json` test AUC within 1e-3 for all four diseases, and
   all 8 algorithms are present for all 4 diseases.

## Phase 7 — Docs

- `README.md`: new subsection "Algorithm comparison" under Results — 2–3 sentences, the
  per-disease best test AUC and XGBoost's, link to `reports/algorithm_comparison.md`, and
  the regenerate command `python -m scripts.compare_algorithms`. Add the new script to
  the retrain command block as an optional last step.
- `docs/HOW_IT_WORKS.md`: in "10. Testing"/"11. Validation" add a short paragraph on
  screening cut-offs and the comparison; add `src/models/algorithms.py` and
  `scripts/compare_algorithms.py` to "13. Repository map".

---

## 5. Final verification checklist (all must be true before committing)

- [ ] `python -m pytest -q --ignore=tests/test_wizard_e2e.py` — all pass (105 old + new).
- [ ] Shipped-model predictions unchanged after retrain (max diff < 1e-6), or models restored.
- [ ] Existing numbers in `reports/model_metrics.json` unchanged; `screening` added for all 4.
- [ ] XGBoost rows in the comparison reproduce the shipped test AUCs (0.861 / 0.805 / 0.695 / 0.801).
- [ ] Every algorithm's CV recall at its cut-off ≥ 0.85.
- [ ] No threshold or hyperparameter was chosen using test data (grep the new code for
      `test_idx` / `y_test` usage: only scoring and bootstrap may use them).
- [ ] Dashboard: start it (`python -m streamlit run src/dashboard/app.py`), go through the
      wizard to the Doctor view, open Technical Details, and confirm the new table renders
      with no error. Cards, bands and summary look the same as before.
- [ ] `git status` shows only intended files: `src/models/common.py`,
      `src/models/diabetes_model.py`, `src/models/ckd_model.py`, `src/models/chained.py`,
      `src/models/algorithms.py`, `scripts/compare_algorithms.py`, `src/dashboard/app.py`,
      `requirements.txt`, `README.md`, `docs/HOW_IT_WORKS.md`,
      `tests/test_screening_and_comparison.py`, `reports/model_metrics.json`,
      `reports/algorithm_comparison.{json,md}`, `reports/algorithm_comparison_probs.npz`,
      `reports/paper/algorithm_comparison.csv`, and `models/*.pkl` only if retrain
      reproduced them exactly. No scratch files in the repo.

## 6. Commits

Three commits on your working branch:
1. `Add 85%-recall screening cut-offs to model metrics and dashboard` (Phases 1–3 + their tests).
2. `Add eight-algorithm comparison script and report` (Phases 4–5 + tests + generated reports).
3. `Document screening cut-offs and algorithm comparison` (Phase 7).

## 7. Report back to the user

A short summary: the four screening cut-offs with test recall / specificity / % flagged;
per disease, the top-3 algorithms by test AUC with CIs and whether any beats XGBoost with a
CI that excludes zero; total run time; anything that deviated from this plan and why.
