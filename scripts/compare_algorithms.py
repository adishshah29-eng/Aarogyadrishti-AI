"""
Eight-algorithm comparison on the four disease datasets.

Every algorithm gets the same data, features, locked 80/20 split, blank handling,
Platt calibration and recall target. Hyperparameters are tuned on the 80% train split
only (grid search, 5-fold CV, AUC). The 85%-recall screening cut-off is chosen on the
train split's out-of-fold predictions; the 20% test split is scored once and is also
used for the bootstrap confidence intervals.

Usage:
  python -m scripts.compare_algorithms                      # full run (30-60 min)
  python -m scripts.compare_algorithms --quick              # smoke test, writes to /tmp
  python -m scripts.compare_algorithms --diseases diabetes --algorithms xgboost knn --force

Results are cached after every (disease, algorithm); finished pairs are skipped
unless --force, so an interrupted run can be resumed.
"""
import argparse
import csv
import json
import os
import sys
import time
import warnings
from datetime import date

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.models import algorithms, ckd_model, common, diabetes_model, heart_model, hypertension_model  # noqa: E402

MODULES = {"diabetes": diabetes_model, "ckd": ckd_model,
           "heart": heart_model, "hypertension": hypertension_model}
DISEASE_TITLES = {"diabetes": "Diabetes", "ckd": "CKD",
                  "heart": "Heart disease (10-year)", "hypertension": "High blood pressure"}

REPORTS = os.path.join(ROOT, "reports")
FULL_PATHS = {
    "json": os.path.join(REPORTS, "algorithm_comparison.json"),
    "npz": os.path.join(REPORTS, "algorithm_comparison_probs.npz"),
    "md": os.path.join(REPORTS, "algorithm_comparison.md"),
    "csv": os.path.join(REPORTS, "paper", "algorithm_comparison.csv"),
}
QUICK_PATHS = {"json": "/tmp/algorithm_comparison_quick.json",
               "npz": "/tmp/algorithm_comparison_quick_probs.npz",
               "md": "/tmp/algorithm_comparison_quick.md",
               "csv": "/tmp/algorithm_comparison_quick.csv"}

PROTOCOL = ("Same data, features, locked stratified 80/20 split (seed 42), blank handling and Platt "
            "calibration for every algorithm; real data only, no oversampling or class re-weighting. "
            "Hyperparameters tuned on the 80% train split only (grid search, 5-fold CV, AUC). "
            "The 85%-recall screening cut-off is chosen on the train split's out-of-fold predictions "
            "and applied unchanged to the held-out 20% test split, which is scored once. "
            "Confidence intervals: 1,000 bootstrap resamples of the test split (same resamples for "
            "every algorithm, so differences are paired).")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(_jsonable(data), f, indent=2)


def load_npz(path):
    if os.path.exists(path):
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    return {}


def save_npz(path, arrays):
    np.savez_compressed(path, **arrays)


# ── one (disease, algorithm) ────────────────────────────────────────────────────
def tune(module, spec, train_df, quick):
    fills = algorithms.fill_values(module, train_df)
    X = algorithms.design(module, train_df, fills)
    y = train_df[module.TARGET].astype(int).reset_index(drop=True)
    grid = {k: v[:1] for k, v in spec.grid.items()} if quick else spec.grid
    n_splits = 2 if quick else common.N_SPLITS
    search = GridSearchCV(algorithms.build_pipeline(spec), grid,
                          cv=StratifiedKFold(n_splits, shuffle=True, random_state=common.SEED),
                          scoring="roc_auc", n_jobs=-1, refit=False)
    search.fit(X, y)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in search.best_params_.items()}, \
        float(search.best_score_)


def run_pair(disease, key, df, quick):
    module = MODULES[disease]
    train_idx, _ = common.locked_split(df[module.TARGET])
    train_df = df.iloc[train_idx]
    t0 = time.time()
    n_splits = 2 if quick else common.N_SPLITS
    best_params, tune_auc = {}, None
    if key == "xgboost":
        fit_fn, predict_fn = module.fit, module.predict_frame
    else:
        spec = algorithms.SPECS[key]
        best_params, tune_auc = tune(module, spec, train_df, quick)
        usable = {k: (tuple(v) if k.endswith("hidden_layer_sizes") else v) for k, v in best_params.items()}
        fit_fn, predict_fn = algorithms.make_fit_predict(module, spec, usable, n_splits)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        cv, cv_probs = common.cross_validate(train_df, module.TARGET, fit_fn, predict_fn,
                                             n_splits=n_splits)
        test, y_test, test_probs, _ = common.holdout(df, module.TARGET, fit_fn, predict_fn)
    screening = common.screening_report(train_df[module.TARGET].to_numpy(), cv_probs, y_test, test_probs)
    result = {"best_params": best_params, "tuning_cv_auc": tune_auc, "cv": cv, "test": test,
              "screening": screening, "seconds": round(time.time() - t0, 1)}
    return result, y_test, test_probs


# ── bootstrap (paired across algorithms) ────────────────────────────────────────
def bootstrap_disease(y, probs_by_algo, thresholds, n_boot):
    rng = np.random.default_rng(common.SEED)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    ok = [i for i in range(n_boot) if 0 < y[idx[i]].sum() < n]    # both classes present
    ys = {i: y[idx[i]] for i in ok}
    out = {}
    aucs = {}
    for algo, p in probs_by_algo.items():
        aucs[algo] = np.array([roc_auc_score(ys[i], p[idx[i]]) for i in ok])
    for algo, p in probs_by_algo.items():
        t = thresholds[algo]
        rec = np.array([((p[idx[i]] >= t) & (ys[i] == 1)).sum() / ys[i].sum() for i in ok])
        entry = {"n_resamples": len(ok),
                 "auc_ci": [float(np.percentile(aucs[algo], 2.5)), float(np.percentile(aucs[algo], 97.5))],
                 "recall_ci": [float(np.percentile(rec, 2.5)), float(np.percentile(rec, 97.5))]}
        if "xgboost" in aucs and algo != "xgboost":
            d = aucs[algo] - aucs["xgboost"]
            entry["delta_auc_vs_xgb"] = float(p_auc(y, p) - p_auc(y, probs_by_algo["xgboost"]))
            entry["delta_ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        out[algo] = entry
    return out


def p_auc(y, p):
    return roc_auc_score(y, p)


# ── reports ─────────────────────────────────────────────────────────────────────
def rows_for(results):
    rows = []
    for disease in MODULES:
        for algo in algorithms.ALGORITHM_KEYS:
            r = results.get(disease, {}).get(algo)
            if not r or "bootstrap" not in r:
                continue
            b, t, s = r["bootstrap"], r["test"], r["screening"]
            rows.append({
                "disease": disease, "algorithm": algo, "cv_auc": r["cv"]["auc"],
                "test_auc": t["auc"], "test_auc_ci_low": b["auc_ci"][0], "test_auc_ci_high": b["auc_ci"][1],
                "delta_auc_vs_xgb": b.get("delta_auc_vs_xgb"),
                "delta_ci_low": b["delta_ci"][0] if "delta_ci" in b else None,
                "delta_ci_high": b["delta_ci"][1] if "delta_ci" in b else None,
                "test_brier": t["brier"], "brier_baseline": t["brier_baseline"],
                "screening_threshold": s["threshold"], "test_recall": s["test"]["recall"],
                "test_recall_ci_low": b["recall_ci"][0], "test_recall_ci_high": b["recall_ci"][1],
                "test_specificity": s["test"]["specificity"], "test_flagged": s["test"]["flagged"],
            })
    return rows


def _f(v, d=3):
    return "—" if v is None else f"{v:.{d}f}"


def _ci(v, lo, hi, d=3):
    return f"{v:.{d}f} ({lo:.{d}f}–{hi:.{d}f})"


CAPABILITIES = [
    ("XGBoost (shipped)", "yes", "yes", "yes"),
    ("LightGBM", "yes", "yes (not used here)", "yes"),
    ("Random Forest", "yes", "no", "yes"),
    ("Logistic Regression", "no", "no", "no (coefficients are directly interpretable)"),
    ("SVM (RBF)", "no", "no", "no"),
    ("KNN", "no", "no", "no"),
    ("Gaussian Naive Bayes", "no", "no", "no"),
    ("MLP (neural network)", "no", "no", "no"),
]


def reading_paragraph(rows):
    lines = []
    for disease in MODULES:
        rs = [r for r in rows if r["disease"] == disease and r["delta_auc_vs_xgb"] is not None]
        if not rs:
            continue
        better = [algorithms.LABELS[r["algorithm"]] for r in rs if r["delta_ci_low"] > 0]
        worse = [algorithms.LABELS[r["algorithm"]] for r in rs if r["delta_ci_high"] < 0]
        same = [algorithms.LABELS[r["algorithm"]] for r in rs if r["delta_ci_low"] <= 0 <= r["delta_ci_high"]]
        parts = []
        if better:
            parts.append("clearly better than XGBoost: " + ", ".join(better))
        if same:
            parts.append("no clear difference from XGBoost: " + ", ".join(same))
        if worse:
            parts.append("clearly worse than XGBoost: " + ", ".join(worse))
        lines.append(f"- **{DISEASE_TITLES[disease]}**: " + "; ".join(parts) + ".")
    return "\n".join(lines)


def write_reports(results, paths):
    rows = rows_for(results)
    os.makedirs(os.path.dirname(paths["csv"]), exist_ok=True)
    cols = list(rows[0]) if rows else []
    with open(paths["csv"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})

    md = ["# Algorithm comparison", "",
          f"Generated {date.today().isoformat()} by `python -m scripts.compare_algorithms`.", "",
          "## Protocol", "", PROTOCOL, ""]
    for disease in MODULES:
        rs = sorted([r for r in rows if r["disease"] == disease], key=lambda r: -r["test_auc"])
        if not rs:
            continue
        md += [f"## {DISEASE_TITLES[disease]}", "",
               "| Algorithm | CV AUC | Test AUC (95% CI) | Δ AUC vs XGBoost (95% CI) | Brier (no-skill) | "
               "85%-recall cut-off | Test recall (95% CI) | Test specificity | Flagged |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            delta = ("—" if r["delta_auc_vs_xgb"] is None else
                     _ci(r["delta_auc_vs_xgb"], r["delta_ci_low"], r["delta_ci_high"]))
            md.append(f"| {algorithms.LABELS[r['algorithm']]} | {_f(r['cv_auc'])} | "
                      f"{_ci(r['test_auc'], r['test_auc_ci_low'], r['test_auc_ci_high'])} | {delta} | "
                      f"{_f(r['test_brier'])} ({_f(r['brier_baseline'])}) | {r['screening_threshold']:.1%} | "
                      f"{_ci(r['test_recall'], r['test_recall_ci_low'], r['test_recall_ci_high'])} | "
                      f"{r['test_specificity']:.1%} | {r['test_flagged']:.1%} |")
        md.append("")
    md += ["## What each algorithm can do inside this app", "",
           "| Algorithm | Handles blanks itself | Can force risk factors to only raise risk | Exact, fast SHAP |",
           "|---|---|---|---|"]
    md += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in CAPABILITIES]
    md += ["", "## Reading this", "",
           "Differences are judged by the paired bootstrap interval of the AUC difference against "
           "XGBoost: if the interval includes 0, the data do not show a clear difference.", "",
           reading_paragraph(rows), "",
           "The earlier `reports/paper/diabetes_thresholds.csv` chose its thresholds on the test split; "
           "the screening cut-offs here are chosen on the training split only and replace that approach.", ""]
    with open(paths["md"], "w") as f:
        f.write("\n".join(md))


# ── main ────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diseases", nargs="+", default=list(MODULES), choices=list(MODULES))
    ap.add_argument("--algorithms", nargs="+", default=algorithms.ALGORITHM_KEYS,
                    choices=algorithms.ALGORITHM_KEYS)
    ap.add_argument("--quick", action="store_true", help="smoke test on a subsample; writes to /tmp")
    ap.add_argument("--force", action="store_true", help="recompute pairs already cached")
    args = ap.parse_args()

    paths = QUICK_PATHS if args.quick else FULL_PATHS
    n_boot = 100 if args.quick else 1000
    results = {} if args.quick else load_json(paths["json"])
    arrays = {} if args.quick else load_npz(paths["npz"])
    results["_protocol"], results["_generated"] = PROTOCOL, date.today().isoformat()

    for disease in args.diseases:
        module = MODULES[disease]
        df = module.load_training_frame().reset_index(drop=True)
        if args.quick:
            df, _ = train_test_split(df, train_size=1900, stratify=df[module.TARGET],
                                     random_state=common.SEED)
            df = df.reset_index(drop=True)
        results.setdefault(disease, {})
        for key in args.algorithms:
            if key in results[disease] and "test" in results[disease][key] and not args.force:
                print(f"[{disease}] {key}: cached, skipping", flush=True)
                continue
            print(f"[{disease}] {key}: running...", flush=True)
            result, y_test, test_probs = run_pair(disease, key, df, args.quick)
            results[disease][key] = result
            arrays[f"{disease}__{key}"] = np.asarray(test_probs, dtype=float)
            arrays[f"{disease}__y"] = np.asarray(y_test, dtype=int)
            save_json(paths["json"], results)
            save_npz(paths["npz"], arrays)
            s = result["screening"]
            print(f"[{disease}] {key}: test AUC {result['test']['auc']:.3f} | cut-off {s['threshold']:.3f} "
                  f"CV recall {s['cv']['recall']:.3f} test recall {s['test']['recall']:.3f} | "
                  f"{result['seconds']:.0f}s", flush=True)

        have = [k for k in algorithms.ALGORITHM_KEYS if f"{disease}__{k}" in arrays and k in results[disease]]
        if have:
            y = arrays[f"{disease}__y"]
            boot = bootstrap_disease(
                y, {k: arrays[f"{disease}__{k}"] for k in have},
                {k: results[disease][k]["screening"]["threshold"] for k in have}, n_boot)
            for k in have:
                results[disease][k]["bootstrap"] = boot[k]
            save_json(paths["json"], results)

    write_reports(results, paths)
    print(f"Wrote {paths['json']}, {paths['csv']}, {paths['md']}", flush=True)


if __name__ == "__main__":
    main()
