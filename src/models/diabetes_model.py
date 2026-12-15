"""
Diabetes model (upstream).

What it predicts: the likelihood that a person **currently has diabetes**
(HbA1c >= 6.5% or a doctor diagnosis) — a cross-sectional label, not a
future-onset forecast.

Training cohort: NHANES 2021-2023 (7,912 real adults, both sexes, ~15.5%
positive), built by ``scripts/build_diabetes_nhanes.py``. No synthetic rows:
the model trains at the real disease rate and is then calibrated, so a
predicted 20% means roughly 20 in 100 similar people have diabetes.

Checkup feature set (16): age, sex, bmi, systolic_bp, diastolic_bp, glucose,
cholesterol, smoking, waist_circumference, resting_pulse, uric_acid,
cigs_per_day, triglycerides, plus engineered pulse_pressure,
age_glucose_interaction and lipid_interaction (see feature_engineering.py).

Monotonic constraints keep clinically required directions: age, bmi,
systolic_bp, glucose, waist, pulse, uric acid, cigarettes/day, triglycerides
and the engineered terms can only raise risk; sex, diastolic_bp, cholesterol
and smoking are left free.
"""
import os

import pandas as pd

from src.models import common
from src.models.feature_engineering import (add_age_glucose_interaction, add_lipid_interaction,
                                            add_pulse_pressure)
from src.models.tuned_params import load_tuned

NAME = "diabetes"
DATA_CSV = os.path.join(common.DATA_PROCESSED, "diabetes_nhanes_clean.csv")
TARGET = "Outcome"

RAW_FEATURES = [
    'age', 'sex', 'bmi', 'systolic_bp', 'diastolic_bp',
    'glucose', 'cholesterol', 'smoking',
    'waist_circumference', 'resting_pulse', 'uric_acid', 'cigs_per_day', 'triglycerides',
]
ENGINEERED_FEATURES = ['pulse_pressure', 'age_glucose_interaction', 'lipid_interaction']
CHECKUP_SAFE_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES
FEATURES = CHECKUP_SAFE_FEATURES

# age↑ sex(any) bmi↑ sysBP↑ diaBP↑ glucose↑ chol↑ smoking↑
# waist↑ pulse↑ uric_acid↑ cigs↑ triglycerides↑ pulse_pressure↑ age_glucose↑ lipid_interaction↑
# Every established risk factor is constrained to be non-decreasing. Left free, the model learns survey
# artifacts: people already diagnosed with diabetes are often on statins and BP drugs (lower cholesterol
# and BP) or have quit smoking, so high cholesterol or smoking would look protective.
MONOTONIC_CONSTRAINTS = (1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)

DEFAULT_PARAMS = {
    'n_estimators': 300, 'max_depth': 3, 'learning_rate': 0.05, 'min_child_weight': 5,
    'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_alpha': 0.1, 'reg_lambda': 1.0,
}
XGB_PARAMS = {
    **load_tuned(NAME, DEFAULT_PARAMS),
    'random_state': common.SEED,
    'eval_metric': 'logloss',
    'monotone_constraints': MONOTONIC_CONSTRAINTS,
}


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = add_pulse_pressure(df)
    df = add_age_glucose_interaction(df)
    df = add_lipid_interaction(df)
    return df


def load_training_frame() -> pd.DataFrame:
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(f"{DATA_CSV} not found. Run scripts/build_diabetes_nhanes.py first.")
    return pd.read_csv(DATA_CSV)


def design_matrix(df: pd.DataFrame, fill_values: dict, features=None) -> pd.DataFrame:
    df = common.prepare_raw(df, RAW_FEATURES, fill_values)
    return _engineer(df)[features or FEATURES]


def fit(train_df: pd.DataFrame, params: dict = None) -> dict:
    fills = common.fill_values_for(train_df, RAW_FEATURES)
    X = design_matrix(train_df, fills)
    y = train_df[TARGET].astype(int)
    model, calibrator = common.fit_calibrated(X, y, params or XGB_PARAMS)
    return {'model': model, 'calibrator': calibrator, 'features': FEATURES,
            'raw_features': RAW_FEATURES, 'fill_values': fills,
            'prevalence': float(y.mean()), 'n_train': int(len(y))}


def predict_frame(model_data: dict, df: pd.DataFrame):
    X = design_matrix(df, model_data['fill_values'], model_data['features'])
    return common.predict_calibrated(model_data['model'], model_data['calibrator'], X)


def train_and_evaluate() -> dict:
    df = load_training_frame()
    print("Diabetes — 5-fold CV on the 80% train split...")
    train_idx, _ = common.locked_split(df[TARGET])
    train_df = df.iloc[train_idx]
    cv, cv_probs = common.cross_validate(train_df, TARGET, fit, predict_frame)
    print("Diabetes — locked 20% test split...")
    test, y_test, test_probs, _ = common.holdout(df, TARGET, fit, predict_frame)
    screening = common.screening_report(train_df[TARGET].to_numpy(), cv_probs, y_test, test_probs)
    common.print_screening("Diabetes", screening)
    for label, m in (("CV (train split)", cv), ("Held-out test", test)):
        print(f"  {label:17s} AUC={m['auc']:.4f}  Brier={m['brier']:.4f} (baseline {m['brier_baseline']:.4f})  "
              f"mean predicted={m['mean_predicted']:.3f} vs actual {m['prevalence']:.3f}")

    path = common.save_model(NAME, fit(df))
    print(f"Saved {path}")
    return {'checkup_safe': {'cv': cv, 'test': test, 'screening': screening}}


# ── Prediction interface ───────────────────────────────────────────────────────
def _load_model_data() -> dict:
    return common.load_model(NAME)


def predict_risk(patient) -> float:
    """Calibrated probability (0-1) for exactly one patient."""
    return common.single_risk(predict_frame(_load_model_data(), common.to_frame(patient)))


def predict_risk_batch(patient_df: pd.DataFrame) -> pd.DataFrame:
    df = patient_df.copy()
    probs = predict_frame(_load_model_data(), df)
    ids = df['patient_id'].to_numpy() if 'patient_id' in df.columns else range(len(df))
    return pd.DataFrame({'patient_id': ids, 'diabetes_risk': probs})


if __name__ == "__main__":
    train_and_evaluate()
