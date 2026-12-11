"""
Optuna hyperparameter search for all four models.

Leak-free protocol:
  * Only the locked 80% train split is used (src/models/common.locked_split);
    the 20% test split is never seen while choosing settings.
  * No SMOTE — models train on real people at the real disease rate.
  * Objective: 5-fold CV **log loss** (lower is better). Log loss rewards both
    ranking patients correctly and giving honest probabilities, which AUC
    alone does not.
  * Chained models use cross-fitted upstream risks (src/models/upstream.py).
  * Monotonic constraints are never tuned — they are a clinical requirement.

Usage:
    python scripts/tune_hyperparameters.py                       # all 4, 60 trials each
    python scripts/tune_hyperparameters.py --model diabetes --trials 100

Writes configs/tuned_hyperparams.json; run scripts/retrain_all.py afterwards.
Tune diabetes and ckd first and retrain them before tuning heart/hypertension,
since those two consume the upstream models' scores.
"""
import argparse
import json
import os
import sys

import numpy as np
import optuna
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.models import ckd_model, common, diabetes_model, heart_model, hypertension_model  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)
CONFIG_PATH = os.path.join(ROOT, "configs", "tuned_hyperparams.json")

TUNABLE_SPACE = {
    "n_estimators":      lambda t: t.suggest_int("n_estimators", 80, 500),
    "max_depth":         lambda t: t.suggest_int("max_depth", 2, 6),
    "learning_rate":     lambda t: t.suggest_float("learning_rate", 0.01, 0.2, log=True),
    "min_child_weight":  lambda t: t.suggest_int("min_child_weight", 1, 20),
    "subsample":         lambda t: t.suggest_float("subsample", 0.6, 1.0),
    "colsample_bytree":  lambda t: t.suggest_float("colsample_bytree", 0.6, 1.0),
    "reg_alpha":         lambda t: t.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
    "reg_lambda":        lambda t: t.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
}


def _train_split(df, target):
    train_idx, _ = common.locked_split(df[target])
    return df.iloc[train_idx].reset_index(drop=True)


def _load_upstream(module, monotone):
    df = _train_split(module.load_training_frame(), module.TARGET)
    fills = common.fill_values_for(df, module.RAW_FEATURES)
    return module.design_matrix(df, fills), df[module.TARGET].astype(int), monotone


def _load_chained(module):
    recipe = module.RECIPE
    df = _train_split(recipe.load_training_frame(), recipe.target)
    fills = common.fill_values_for(df, recipe._raw_needed(recipe.features))
    X = recipe.design_matrix(df, fills, recipe.features)
    return X, df[recipe.target].astype(int), recipe.monotone


LOADERS = {
    "diabetes": lambda: _load_upstream(diabetes_model, diabetes_model.MONOTONIC_CONSTRAINTS),
    "ckd": lambda: _load_upstream(ckd_model, ckd_model.SAFE_MONOTONIC),
    "heart": lambda: _load_chained(heart_model),
    "hypertension": lambda: _load_chained(hypertension_model),
}


def _cv_scores(X, y, params, monotone):
    probs = np.zeros(len(y))
    for tr, va in StratifiedKFold(common.N_SPLITS, shuffle=True, random_state=common.SEED).split(X, y):
        model = XGBClassifier(**params, monotone_constraints=monotone,
                              random_state=common.SEED, eval_metric="logloss")
        model.fit(X.iloc[tr], y.iloc[tr])
        probs[va] = model.predict_proba(X.iloc[va])[:, 1]
    return log_loss(y, probs), roc_auc_score(y, probs)


def tune_one(name, n_trials):
    print(f"\n{'=' * 60}\nTuning {name} ({n_trials} trials, train split only)\n{'=' * 60}")
    X, y, monotone = LOADERS[name]()

    def objective(trial):
        params = {k: fn(trial) for k, fn in TUNABLE_SPACE.items()}
        ll, auc = _cv_scores(X, y, params, monotone)
        trial.set_user_attr("auc", auc)
        return ll

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=common.SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_trial
    print(f"  Best CV log loss: {best.value:.4f}  (AUC {best.user_attrs['auc']:.4f})")
    print(f"  Best params: {best.params}")
    return best.params, best.value, best.user_attrs["auc"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(LOADERS), action="append",
                        help="Model(s) to tune; omit to tune all four.")
    parser.add_argument("--trials", type=int, default=60)
    args = parser.parse_args()

    existing = {}
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            existing = json.load(f)

    for name in args.model or list(LOADERS):
        params, ll, auc = tune_one(name, args.trials)
        existing[name] = {**params, "_cv_log_loss": round(ll, 4), "_cv_auc": round(auc, 4),
                          "_protocol": "train split only, no SMOTE, objective=log loss"}
        os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
        with open(CONFIG_PATH, "w") as f:
            json.dump(existing, f, indent=2)
    print(f"\nSaved tuned hyperparameters to {CONFIG_PATH}")


if __name__ == "__main__":
    main()
