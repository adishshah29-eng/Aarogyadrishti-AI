"""
Train and evaluate Diabetes and Hypertension models on real NFHS-5 (India 2019-21) data.

Run `python scripts/build_nfhs5.py` first.  Usage:  python scripts/train_india_models.py [--quick]

Protocol (mirrors the US models, adapted for survey clusters):
* Real people only, no resampling, no synthetic rows.  Blanks stay blank for the tree models.
* ONE locked 20% test split, drawn by survey cluster (PSU) so household members never straddle it.
* A further cluster-grouped 20% of the train part is the validation set: early stopping, Platt
  calibration and the 85%-recall cut-off are all fitted there.  The test split is only scored.
* Geography: per-state accuracy/calibration on the test split, and leave-states-out CV (train on some
  states, score states the model never saw).

The label leaks its own input in each task, so those inputs are excluded:
  Diabetes (fasted glucose >= 126 / medicine / told)  -> glucose is NOT a feature.
  Hypertension (measured BP >= 140/90 / medicine / told) -> blood pressure is NOT a feature.
"""
import json
import os
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import common  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = common.PROJECT_ROOT
DATA = os.path.join(ROOT, "data", "raw", "india", "nfhs5", "derived", "nfhs5_adults.csv.gz")
STATE_NAMES = {}  # filled from the data's own state codes; names are in the DHS codebook
MIN_STATE_N = 200  # smaller states are not reported (small-cell suppression and unstable estimates)

TASKS = {
    "diabetes": {
        "label": "diabetes_fasted", "filter": lambda d: d.diabetes_fasted.notna(),
        "sets": {"S1 body+BP": ["age", "sex", "bmi", "waist_circumference", "systolic_bp", "diastolic_bp", "tobacco"],
                 "S2 +geography": ["age", "sex", "bmi", "waist_circumference", "systolic_bp", "diastolic_bp", "tobacco",
                                   "urban", "state"]},
        "increasing": {"age", "bmi", "waist_circumference", "systolic_bp", "diastolic_bp"},
    },
    "hypertension": {
        "label": "hypertension", "filter": lambda d: d.hypertension.notna(),
        "sets": {"S1 body": ["age", "sex", "bmi", "waist_circumference", "tobacco"],
                 "S2 +geography": ["age", "sex", "bmi", "waist_circumference", "tobacco", "urban", "state"],
                 "S3 +glucose": ["age", "sex", "bmi", "waist_circumference", "tobacco", "urban", "state", "glucose"]},
        "increasing": {"age", "bmi", "waist_circumference", "glucose"},
    },
}


def expand(df, feats):
    """Numeric design matrix; `state` becomes one-hot columns."""
    cols = [f for f in feats if f != "state"]
    X = df[cols].astype(float).copy()
    if "state" in feats:
        for s in sorted(df.state.dropna().unique()):
            X[f"state_{int(s)}"] = (df.state == s).astype(float)
    return X


def make_models(X_cols, increasing, quick):
    mono = tuple(1 if c in increasing else 0 for c in X_cols)
    n_est = 300 if quick else 2000
    return {
        "logistic_regression": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                             LogisticRegression(max_iter=500, C=1.0)),
        "xgboost": XGBClassifier(n_estimators=n_est, learning_rate=0.05, max_depth=4, min_child_weight=20,
                                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                                 monotone_constraints=mono, early_stopping_rounds=50, eval_metric="logloss",
                                 random_state=common.SEED, n_jobs=4, verbosity=0),
        "lightgbm": lgb.LGBMClassifier(n_estimators=n_est, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, monotone_constraints=list(mono),
                                       random_state=common.SEED, n_jobs=4, verbose=-1),
    }


def fit_predict(name, model, Xtr, ytr, Xva, yva, Xte):
    """Fit, calibrate on validation margins, return (val_probs, test_probs)."""
    if name == "xgboost":
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        mv, mt = model.predict(Xva, output_margin=True), model.predict(Xte, output_margin=True)
    elif name == "lightgbm":
        model.set_params(n_estimators=model.n_estimators)
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
        mv, mt = model.predict(Xva, raw_score=True), model.predict(Xte, raw_score=True)
    else:
        model.fit(Xtr, ytr)
        mv, mt = model.decision_function(Xva), model.decision_function(Xte)
    cal = common.fit_platt(mv, yva)
    return common.apply_platt(cal, mv), common.apply_platt(cal, mt)


def cluster_bootstrap_auc(y, p, groups, n=200, seed=0):
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(groups)
    order = np.argsort(codes, kind="stable")
    y, p, codes = y[order], p[order], codes[order]
    bounds = np.searchsorted(codes, np.arange(len(uniq) + 1))
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([np.arange(bounds[g], bounds[g + 1]) for g in pick])
        if y[idx].min() != y[idx].max():
            out.append(roc_auc_score(y[idx], p[idx]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def summarize(y, p, thr, groups, boot=True):
    sl, ic = common.calibration_slope_intercept(y, p)
    r = {"n": int(len(y)), "prevalence": float(y.mean()), "auc": float(roc_auc_score(y, p)),
         "brier": float(brier_score_loss(y, p)), "brier_baseline": float(y.mean() * (1 - y.mean())),
         "mean_predicted": float(p.mean()), "calibration_slope": sl, "calibration_intercept": ic,
         "screening": {"threshold": float(thr), **common.operating_point(y, p, thr)}}
    if boot:
        r["auc_ci95"] = cluster_bootstrap_auc(y, p, groups)
    return r


def run(task, spec, df, quick):
    d = df[spec["filter"](df)].reset_index(drop=True)
    y_all = d[spec["label"]].astype(int).to_numpy()
    print(f"\n=== {task}: n={len(d):,}  prevalence={y_all.mean():.3f}  clusters={d.cluster.nunique():,}")
    grp = (d.state.astype(int) * 100000 + d.cluster).to_numpy()  # cluster ids repeat across states
    tr_i, te_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=common.SEED).split(d, y_all, grp))
    tr2, va2 = next(GroupShuffleSplit(1, test_size=0.2, random_state=common.SEED).split(d.iloc[tr_i], y_all[tr_i], grp[tr_i]))
    fit_i, val_i = tr_i[tr2], tr_i[va2]
    res = {"n": len(d), "prevalence": float(y_all.mean()), "n_train": len(fit_i), "n_valid": len(val_i), "n_test": len(te_i),
           "feature_sets": {}}
    keep = {}
    for sname, feats in spec["sets"].items():
        X = expand(d, feats)
        res["feature_sets"][sname] = {"features": feats, "models": {}}
        for mname, model in make_models(list(X.columns), spec["increasing"], quick).items():
            t0 = time.time()
            pv, pt = fit_predict(mname, model, X.iloc[fit_i], y_all[fit_i], X.iloc[val_i], y_all[val_i], X.iloc[te_i])
            thr = common.screening_threshold(y_all[val_i], pv)
            m = summarize(y_all[te_i], pt, thr, grp[te_i], boot=(mname != "lightgbm"))
            res["feature_sets"][sname]["models"][mname] = m
            keep[(sname, mname)] = pt
            s = m["screening"]
            print(f"  {sname:15s} {mname:20s} AUC {m['auc']:.3f} {m.get('auc_ci95', '')}  Brier {m['brier']:.4f} "
                  f"(base {m['brier_baseline']:.4f})  slope {m['calibration_slope']:.2f}  recall {s['recall']:.3f} "
                  f"spec {s['specificity']:.3f} flagged {s['flagged']:.3f}  [{time.time() - t0:.0f}s]")
    # ── Geography, on the best XGBoost set that contains geography ──
    geo_set = [s for s in spec["sets"] if "geography" in s][0]
    pt = keep[(geo_set, "xgboost")]
    thr = res["feature_sets"][geo_set]["models"]["xgboost"]["screening"]["threshold"]
    t = d.iloc[te_i].assign(y=y_all[te_i], p=pt)
    rows = []
    for s, g in t.groupby("state"):
        if len(g) < MIN_STATE_N or g.y.nunique() < 2:
            continue
        rows.append({"state_code": int(s), "n_test": int(len(g)), "prevalence": float(g.y.mean()),
                     "mean_predicted": float(g.p.mean()), "auc": float(roc_auc_score(g.y, g.p)),
                     "recall_at_cutoff": float(((g.p >= thr) & (g.y == 1)).sum() / g.y.sum())})
    res["per_state_test"] = rows
    res["urban_rural_test"] = {k: {"n": int(len(g)), "auc": float(roc_auc_score(g.y, g.p)), "prevalence": float(g.y.mean()),
                                   "mean_predicted": float(g.p.mean())}
                               for k, g in {"urban": t[t.urban == 1], "rural": t[t.urban == 0]}.items()}
    res["sex_test"] = {k: {"n": int(len(g)), "auc": float(roc_auc_score(g.y, g.p)), "prevalence": float(g.y.mean())}
                       for k, g in {"male": t[t.sex == 1], "female": t[t.sex == 0]}.items()}
    # ── Leave-states-out: the first (geography-free) set, XGBoost, 5 folds of whole states ──
    first = list(spec["sets"])[0]
    X = expand(d, spec["sets"][first])
    folds = []
    for k, (a, b) in enumerate(GroupKFold(5).split(X, y_all, d.state.astype(int))):
        a2, v2 = next(GroupShuffleSplit(1, test_size=0.15, random_state=common.SEED).split(X.iloc[a], y_all[a], grp[a]))
        mdl = make_models(list(X.columns), spec["increasing"], quick)["xgboost"]
        _, pb = fit_predict("xgboost", mdl, X.iloc[a[a2]], y_all[a[a2]], X.iloc[a[v2]], y_all[a[v2]], X.iloc[b])
        folds.append({"fold": k, "n_states_held_out": int(d.state.iloc[b].nunique()), "n": int(len(b)),
                      "auc": float(roc_auc_score(y_all[b], pb)), "prevalence": float(y_all[b].mean()),
                      "mean_predicted": float(pb.mean())})
        print(f"  leave-states-out fold {k}: {folds[-1]}")
    res["leave_states_out"] = {"feature_set": first, "folds": folds}
    return res


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    df = pd.read_csv(DATA)
    if quick:
        df = df.sample(150000, random_state=1)
    out = {"source": "NFHS-5 India 2019-21, DHS Household Member Recode (aggregate results only)",
           "split": "cluster-grouped locked 20% test (seed 42); validation = 20% of train (cluster-grouped)",
           "tasks": {t: run(t, s, df, quick) for t, s in TASKS.items()}}
    path = os.path.join(ROOT, "reports", "india_nfhs5_results" + ("_quick" if quick else "") + ".json")
    if quick:
        path = "/tmp/claude-0/s/653215485636/scratchpad/india_quick.json"
    json.dump(out, open(path, "w"), indent=2)
    print("wrote", path)
