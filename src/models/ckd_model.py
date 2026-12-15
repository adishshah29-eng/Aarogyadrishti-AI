"""
Chronic Kidney Disease model (upstream).

What it predicts: the likelihood that a person **currently has CKD markers**
(eGFR < 60 by race-free CKD-EPI 2021, or urine albumin/creatinine >= 30 mg/g)
— cross-sectional, from a single NHANES visit.

Training cohort: NHANES 2017-2018 (5,154 real adults, ~18.8% positive), built
by ``scripts/build_ckd_nhanes.py``. No synthetic rows; calibrated output.

Checkup feature set (16): age, sex, bmi, systolic_bp, diastolic_bp, glucose,
cholesterol, smoking, waist_circumference, resting_pulse, uric_acid, bun,
triglycerides, plus engineered pulse_pressure, bmi_age_interaction and
uric_acid_sex_norm. Serum creatinine is deliberately excluded: the label is
computed from it. A "with creatinine" variant is cross-validated for
comparison only.
"""
import os

import pandas as pd

from src.models import common
from src.models.feature_engineering import (add_bmi_age_interaction, add_pulse_pressure,
                                            add_uric_acid_sex_normalized)
from src.models.tuned_params import load_tuned

NAME = "ckd"
DATA_CSV = os.path.join(common.DATA_PROCESSED, "ckd_nhanes_clean.csv")
TARGET = "classification"

RAW_CHECKUP_FEATURES = ['age', 'sex', 'bmi', 'systolic_bp', 'diastolic_bp', 'glucose', 'cholesterol', 'smoking',
                        'waist_circumference', 'resting_pulse', 'uric_acid', 'bun', 'triglycerides']
RAW_FEATURES = RAW_CHECKUP_FEATURES
ENGINEERED_FEATURES = ['pulse_pressure', 'bmi_age_interaction', 'uric_acid_sex_norm']
FEATURES = RAW_CHECKUP_FEATURES + ENGINEERED_FEATURES

# age↑ sex(any) bmi↑ sysBP↑ diaBP↑ glucose↑ chol↑ smoking↑
# waist↑ pulse↑ uric_acid↑ bun↑ triglycerides↑ pulse_pressure↑ bmi_age↑ uric_acid_sex_norm↑
# Established risk factors are non-decreasing so treatment effects in the survey data (statins, BP
# drugs, quitting after diagnosis) cannot make high cholesterol, BP or smoking look protective.
SAFE_MONOTONIC = (1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)

DEFAULT_PARAMS = {
    'n_estimators': 300, 'max_depth': 3, 'learning_rate': 0.05, 'min_child_weight': 5,
    'subsample': 0.8, 'colsample_bytree': 0.8,
}
_BASE_PARAMS = {**load_tuned(NAME, DEFAULT_PARAMS), 'random_state': common.SEED, 'eval_metric': 'logloss'}
XGB_PARAMS = {**_BASE_PARAMS, 'monotone_constraints': SAFE_MONOTONIC}


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = add_pulse_pressure(df)
    df = add_bmi_age_interaction(df)
    df = add_uric_acid_sex_normalized(df)
    return df


def load_training_frame() -> pd.DataFrame:
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(f"{DATA_CSV} not found. Run scripts/build_ckd_nhanes.py first.")
    return pd.read_csv(DATA_CSV)


def design_matrix(df: pd.DataFrame, fill_values: dict, features=None) -> pd.DataFrame:
    raw = RAW_CHECKUP_FEATURES + [f for f in (features or []) if f not in FEATURES]
    df = common.prepare_raw(df, raw, fill_values)
    return _engineer(df)[features or FEATURES]


def fit(train_df: pd.DataFrame, params: dict = None, features=None) -> dict:
    features = features or FEATURES
    fills = common.fill_values_for(train_df, RAW_CHECKUP_FEATURES)
    X = design_matrix(train_df, fills, features)
    y = train_df[TARGET].astype(int)
    model, calibrator = common.fit_calibrated(X, y, params or XGB_PARAMS)
    return {'model': model, 'calibrator': calibrator, 'features': features,
            'raw_features': RAW_CHECKUP_FEATURES, 'fill_values': fills,
            'prevalence': float(y.mean()), 'n_train': int(len(y))}


def predict_frame(model_data: dict, df: pd.DataFrame):
    X = design_matrix(df, model_data['fill_values'], model_data['features'])
    return common.predict_calibrated(model_data['model'], model_data['calibrator'], X)


def train_and_evaluate() -> dict:
    df = load_training_frame()
    train_idx, _ = common.locked_split(df[TARGET])
    train_df = df.iloc[train_idx]

    print("CKD — 5-fold CV on the 80% train split (checkup features)...")
    cv, cv_probs = common.cross_validate(train_df, TARGET, fit, predict_frame)
    print("CKD — locked 20% test split...")
    test, y_test, test_probs, _ = common.holdout(df, TARGET, fit, predict_frame)
    screening = common.screening_report(train_df[TARGET].to_numpy(), cv_probs, y_test, test_probs)
    common.print_screening("CKD", screening)

    # Comparison only: adding serum creatinine (leaky — the label is derived from it).
    with_creat = FEATURES + ['serum_creatinine']
    creat_params = {**_BASE_PARAMS, 'monotone_constraints': SAFE_MONOTONIC + (1,)}
    creat_cv, _ = common.cross_validate(
        train_df, TARGET,
        lambda d: fit(d, params=creat_params, features=with_creat), predict_frame)

    for label, m in (("CV (train split)", cv), ("Held-out test", test), ("CV + creatinine", creat_cv)):
        print(f"  {label:17s} AUC={m['auc']:.4f}  Brier={m['brier']:.4f} (baseline {m['brier_baseline']:.4f})  "
              f"mean predicted={m['mean_predicted']:.3f} vs actual {m['prevalence']:.3f}")

    path = common.save_model(NAME, fit(df))
    print(f"Saved {path}")
    return {'checkup_safe': {'cv': cv, 'test': test, 'screening': screening},
            'with_creatinine': {'cv': creat_cv}}


# ── Prediction interface ───────────────────────────────────────────────────────
def _load_model_data() -> dict:
    return common.load_model(NAME)


def predict_risk(patient) -> float:
    return common.single_risk(predict_frame(_load_model_data(), common.to_frame(patient)))


def predict_risk_batch(patient_df: pd.DataFrame) -> pd.DataFrame:
    df = patient_df.copy()
    probs = predict_frame(_load_model_data(), df)
    ids = df['patient_id'].to_numpy() if 'patient_id' in df.columns else range(len(df))
    return pd.DataFrame({'patient_id': ids, 'ckd_risk': probs})


if __name__ == "__main__":
    train_and_evaluate()
