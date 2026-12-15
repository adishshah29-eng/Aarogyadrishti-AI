"""
Algorithm registry for the model comparison (scripts/compare_algorithms.py).

Every algorithm is trained with the same protocol the shipped XGBoost models use:
same features and design matrix, same locked 80/20 split, blanks handled per algorithm
(see below), and Platt calibration fitted on 5-fold out-of-fold scores. No oversampling and no
class re-weighting, so every algorithm's output is a calibrated probability and the
screening cut-off is chosen purely by threshold.

Blanks:
  * "impute" algorithms (LR, SVM, KNN, Naive Bayes, MLP) cannot take NaN: they get a
    median imputer (fitted inside each training fold) plus "was blank" indicator columns,
    then standard scaling.
  * "native" algorithms (Random Forest, LightGBM, XGBoost) take NaN as is.

XGBoost is not built here: the comparison calls the shipped recipe
(``module.fit`` / ``module.predict_frame``) unchanged.
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.models import common


@dataclass(frozen=True)
class AlgoSpec:
    key: str
    label: str
    estimator: Callable            # () -> unfitted estimator
    grid: dict                     # {"model__param": [values]}
    score: str = "proba"           # "proba" or "decision" (what Platt calibration reads)
    native_nan: bool = False       # takes NaN directly (no imputer)
    notes: dict = field(default_factory=dict)


def _impute_front():
    return [("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler())]


SPECS = {
    "logistic_regression": AlgoSpec(
        "logistic_regression", "Logistic Regression",
        lambda: LogisticRegression(max_iter=5000, random_state=common.SEED),
        {"model__C": [0.01, 0.1, 1, 10]}),
    "svm": AlgoSpec(
        "svm", "SVM (RBF)",
        lambda: SVC(kernel="rbf", probability=False, random_state=common.SEED),
        {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]},
        score="decision"),
    "random_forest": AlgoSpec(
        "random_forest", "Random Forest",
        lambda: RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=1,
                                       random_state=common.SEED),
        {"model__max_depth": [None, 8, 12], "model__min_samples_leaf": [5, 20]},
        native_nan=True),
    "lightgbm": AlgoSpec(
        "lightgbm", "LightGBM",
        lambda: LGBMClassifier(learning_rate=0.03, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, min_child_samples=20, n_jobs=1,
                               verbose=-1, random_state=common.SEED),
        {"model__n_estimators": [200, 400], "model__num_leaves": [7, 15, 31]},
        native_nan=True),
    "knn": AlgoSpec(
        "knn", "KNN",
        lambda: KNeighborsClassifier(),
        {"model__n_neighbors": [15, 31, 51, 101], "model__weights": ["uniform", "distance"]}),
    "naive_bayes": AlgoSpec(
        "naive_bayes", "Gaussian Naive Bayes",
        lambda: GaussianNB(),
        {"model__var_smoothing": [1e-9, 1e-7, 1e-5]}),
    "mlp": AlgoSpec(
        "mlp", "MLP (neural network)",
        lambda: MLPClassifier(early_stopping=True, max_iter=500, random_state=common.SEED),
        {"model__hidden_layer_sizes": [(32,), (64, 32)], "model__alpha": [1e-4, 1e-2]}),
}

# Order used in reports; the shipped recipe comes last.
ALGORITHM_KEYS = list(SPECS) + ["xgboost"]
LABELS = {**{k: s.label for k, s in SPECS.items()}, "xgboost": "XGBoost (shipped)"}


def build_pipeline(spec: AlgoSpec, params: dict = None) -> Pipeline:
    steps = ([] if spec.native_nan else _impute_front()) + [("model", spec.estimator())]
    pipe = Pipeline(steps)
    if params:
        pipe.set_params(**params)
    return pipe


def raw_score(spec: AlgoSpec, est, X) -> np.ndarray:
    """Logit-scale score for Platt calibration."""
    if spec.score == "decision":
        return np.asarray(est.decision_function(X), dtype=float)
    p = np.clip(est.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibrated_generic(spec: AlgoSpec, params: dict, X: pd.DataFrame, y: pd.Series,
                           n_splits: int = common.N_SPLITS):
    """Same protocol as common.fit_calibrated: Platt fitted on out-of-fold scores
    (StratifiedKFold, shuffle, seed 42), then the final estimator refitted on all rows."""
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y).astype(int))
    margins = np.zeros(len(y))
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=common.SEED)
    for tr, va in folds.split(X, y):
        est = build_pipeline(spec, params).fit(X.iloc[tr], y.iloc[tr])
        margins[va] = raw_score(spec, est, X.iloc[va])
    calibrator = common.fit_platt(margins, y)
    final = build_pipeline(spec, params).fit(X, y)
    return final, calibrator


def fill_values(module, train_df: pd.DataFrame) -> dict:
    """Median fills for near-never-blank raw features (same rule the shipped models use)."""
    if hasattr(module, "RECIPE"):
        raw = module.RECIPE._raw_needed(module.FEATURES)
    else:
        raw = getattr(module, "RAW_CHECKUP_FEATURES", None) or module.RAW_FEATURES
    return common.fill_values_for(train_df, raw)


def design(module, df: pd.DataFrame, fills: dict) -> pd.DataFrame:
    return module.design_matrix(df, fills, module.FEATURES).astype(float).reset_index(drop=True)


def make_fit_predict(module, spec: AlgoSpec, params: dict = None, n_splits: int = common.N_SPLITS):
    """(fit_fn, predict_fn) pair compatible with common.cross_validate / common.holdout."""
    def fit_fn(train_df: pd.DataFrame) -> dict:
        fills = fill_values(module, train_df)
        X = design(module, train_df, fills)
        y = train_df[module.TARGET].astype(int).reset_index(drop=True)
        est, calibrator = fit_calibrated_generic(spec, params, X, y, n_splits)
        return {"estimator": est, "calibrator": calibrator, "fill_values": fills}

    def predict_fn(model_data: dict, df: pd.DataFrame) -> np.ndarray:
        X = design(module, df, model_data["fill_values"])
        margins = raw_score(spec, model_data["estimator"], X)
        return common.apply_platt(model_data["calibrator"], margins)

    return fit_fn, predict_fn
