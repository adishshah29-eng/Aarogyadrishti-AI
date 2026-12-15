"""
Shared training, evaluation and prediction helpers for the four risk models.

Design choices (and why):

* **No SMOTE.** Every model trains on real people only, at the real disease
  rate. SMOTE invented synthetic patients (with impossible values such as
  sex = 0.37) and pushed every predicted probability far above the real rate,
  so healthy people were shown worrying numbers.
* **Missing values stay blank.** XGBoost learns where a blank should go, so the
  builders no longer fill gaps with a median (which put ~60% of the diabetes
  rows on glucose = 101 mg/dL and created a step in risk there). The one
  exception is a feature that is almost never blank in training (< 2% of
  rows): its "blank" branch is learned from too few people to trust, so a
  blank there is filled with the training median instead.
* **Calibration.** Each model's raw score is passed through a two-parameter
  logistic (Platt) map fitted on out-of-fold scores, i.e. on people the model
  had not seen. The map is increasing, so monotonic constraints still hold.
* **One locked test split.** 20% of each dataset (stratified, seed 42) is set
  aside before anything else and only used to report final numbers.
  Hyperparameters are tuned on the other 80% only.
"""
import functools
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

SEED = 42
N_SPLITS = 5
TEST_SIZE = 0.2
MIN_MISSING_FRACTION = 0.02


# ── Calibration ────────────────────────────────────────────────────────────────
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def fit_platt(margins, y) -> dict:
    """Fit p = sigmoid(a * margin + b) on out-of-fold margins."""
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(np.asarray(margins, dtype=float).reshape(-1, 1), np.asarray(y).astype(int))
    a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])
    if not np.isfinite(a) or a <= 0:   # never let calibration flip the ranking
        a, b = 1.0, 0.0
    return {"a": a, "b": b}


def apply_platt(calibrator: dict, margins):
    return _sigmoid(calibrator["a"] * np.asarray(margins, dtype=float) + calibrator["b"])


# ── Missing-value policy ───────────────────────────────────────────────────────
def fill_values_for(df: pd.DataFrame, raw_features) -> dict:
    """Training medians for raw features that are (almost) never blank in
    training. Every other feature keeps its blanks for XGBoost to route."""
    fills = {}
    for col in raw_features:
        if col not in df.columns:
            continue
        if df[col].isna().mean() < MIN_MISSING_FRACTION:
            med = df[col].median()
            fills[col] = float(med) if pd.notna(med) else 0.0
    return fills


def prepare_raw(df: pd.DataFrame, raw_features, fill_values: dict) -> pd.DataFrame:
    """Add any absent raw column as blank, then fill only the near-never-blank ones."""
    df = df.copy()
    for col in raw_features:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col, value in fill_values.items():
        if col in df.columns:
            df[col] = df[col].fillna(value)
    return df


# ── Fitting ────────────────────────────────────────────────────────────────────
def oof_margins(X: pd.DataFrame, y: pd.Series, params: dict, n_splits=N_SPLITS, seed=SEED):
    margins = np.zeros(len(y))
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        model = XGBClassifier(**params).fit(X.iloc[tr], y.iloc[tr])
        margins[va] = model.predict(X.iloc[va], output_margin=True)
    return margins


def fit_calibrated(X: pd.DataFrame, y: pd.Series, params: dict):
    """Calibrator from out-of-fold margins, then the final model on all rows."""
    calibrator = fit_platt(oof_margins(X, y, params), y)
    model = XGBClassifier(**params).fit(X, y)
    return model, calibrator


def predict_calibrated(model, calibrator: dict, X: pd.DataFrame):
    return apply_platt(calibrator, model.predict(X, output_margin=True))


# ── Evaluation ─────────────────────────────────────────────────────────────────
def calibration_slope_intercept(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit, np.asarray(y).astype(int))
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def evaluate(y, p, threshold: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    slope, intercept = calibration_slope_intercept(y, p)
    return {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "brier_baseline": float(y.mean() * (1 - y.mean())),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "confusion": [int(tn), int(fp), int(fn), int(tp)],
    }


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


def print_screening(name: str, s: dict) -> None:
    print(f"{name} screening cut-off {s['threshold']:.3f}: CV recall {s['cv']['recall']:.3f} | "
          f"test recall {s['test']['recall']:.3f} specificity {s['test']['specificity']:.3f} "
          f"flagged {s['test']['flagged']:.1%}")


def locked_split(y: pd.Series):
    """The one train/test split every script uses (stratified 20%, seed 42)."""
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=TEST_SIZE, stratify=np.asarray(y),
                                           random_state=SEED)
    return np.sort(train_idx), np.sort(test_idx)


def cross_validate(df: pd.DataFrame, target: str, fit_fn, predict_fn,
                   n_splits=N_SPLITS, seed=SEED):
    """Pooled out-of-fold metrics. `fit_fn(train_df)` returns model data and
    `predict_fn(model_data, df)` returns calibrated probabilities, so the
    calibrator and fill values are refitted inside every fold."""
    df = df.reset_index(drop=True)
    y = df[target].astype(int)
    probs = np.zeros(len(df))
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(df, y):
        model_data = fit_fn(df.iloc[tr])
        probs[va] = predict_fn(model_data, df.iloc[va])
    return evaluate(y, probs), probs


def holdout(df: pd.DataFrame, target: str, fit_fn, predict_fn):
    """Fit on the locked 80% train split, score the untouched 20%."""
    df = df.reset_index(drop=True)
    y = df[target].astype(int)
    train_idx, test_idx = locked_split(y)
    model_data = fit_fn(df.iloc[train_idx])
    probs = predict_fn(model_data, df.iloc[test_idx])
    return evaluate(y.iloc[test_idx], probs), y.iloc[test_idx].to_numpy(), probs, model_data


# ── Model files ────────────────────────────────────────────────────────────────
def model_path(name: str) -> str:
    return os.path.join(MODELS_DIR, f"{name}_model.pkl")


@functools.lru_cache(maxsize=16)
def _load_cached(path: str, mtime: float):
    return joblib.load(path)


def load_model(name: str) -> dict:
    """Load a shipped model once per process (reloaded if the file changes)."""
    path = model_path(name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Trained {name} model not found at {path}. Run scripts/retrain_all.py.")
    return _load_cached(path, os.path.getmtime(path))


def save_model(name: str, model_data: dict) -> str:
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = model_path(name)
    joblib.dump(model_data, path)
    return path


def to_frame(patient) -> pd.DataFrame:
    if isinstance(patient, dict):
        return pd.DataFrame([patient])
    if isinstance(patient, pd.Series):
        return pd.DataFrame([patient])
    return patient.copy()


def single_risk(probs) -> float:
    probs = np.asarray(probs, dtype=float)
    if probs.shape[0] != 1:
        raise ValueError(f"predict_risk() scores one patient; got {probs.shape[0]} rows. "
                         "Use predict_risk_batch() for several.")
    return float(probs[0])
