"""
Heart Disease model (downstream / chained).

What it predicts: **10-year risk** of coronary heart disease (Framingham
``TenYearCHD``) — unlike the other three models, this is a future-onset label.

Training cohort: Framingham Heart Study teaching dataset (4,240 real adults,
both sexes, ~15.2% positive). No synthetic rows; calibrated output.

It consumes the upstream ``diabetes_risk`` and ``ckd_risk`` scores as extra
features. Framingham has no waist, uric acid, BUN or triglycerides, so the
upstream models see those as blank (missing) when scoring these rows — they
route blanks the same way they do for a patient who skips those fields.

Feature sets compared during training (5-fold CV on the train split):
  * baseline — full Framingham panel incl. prior diabetes/stroke (comparison)
  * isolated — routine checkup features only (same params & constraints)
  * chained  — checkup features + upstream risks + their interaction (SHIPS)
"""
import os

import pandas as pd

from src.models import common
from src.models.chained import ChainedRecipe
from src.models.feature_engineering import (add_comorbidity_risk_interaction,
                                            add_mean_arterial_pressure, add_pulse_pressure)
from src.models.tuned_params import load_tuned
from src.models.upstream import UPSTREAM_FEATURES

NAME = "heart"
DATA_CSV = os.path.join(common.DATA_PROCESSED, "heart_clean.csv")
TARGET = "target"

RAW_ISOLATED_FEATURES = ['age', 'sex', 'bmi', 'systolic_bp', 'diastolic_bp', 'glucose', 'cholesterol', 'smoking',
                         'heartRate', 'cigsPerDay', 'prevalentHyp', 'BPMeds']
ENGINEERED_FEATURES = ['pulse_pressure', 'mean_arterial_pressure']
CHAINED_ENGINEERED_FEATURES = ['comorbidity_risk_interaction']
BASELINE_FEATURES = ['age', 'sex', 'bmi', 'systolic_bp', 'diastolic_bp', 'glucose', 'cholesterol', 'smoking',
                     'heartRate', 'cigsPerDay', 'BPMeds', 'prevalentHyp', 'diabetes', 'prevalentStroke']

# age↑ sex(any) bmi↑ sysBP↑ diaBP↑ glucose↑ chol↑ smoking↑
# heartRate↑ cigsPerDay↑ prevalentHyp↑ BPMeds↑ pulse_pressure↑ MAP↑ dia_risk↑ ckd_risk↑ comorbidity_interaction↑
CHAINED_MONOTONIC = (1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)

DEFAULT_PARAMS = {'n_estimators': 300, 'max_depth': 3, 'learning_rate': 0.03, 'min_child_weight': 5,
                  'subsample': 0.8, 'colsample_bytree': 0.8}
XGB_PARAMS = {**load_tuned(NAME, DEFAULT_PARAMS), 'random_state': common.SEED, 'eval_metric': 'logloss'}


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = add_pulse_pressure(df)
    return add_mean_arterial_pressure(df)


def _engineer_chained(df: pd.DataFrame) -> pd.DataFrame:
    return add_comorbidity_risk_interaction(df)


RECIPE = ChainedRecipe(NAME, DATA_CSV, TARGET, RAW_ISOLATED_FEATURES, ENGINEERED_FEATURES,
                       CHAINED_ENGINEERED_FEATURES, CHAINED_MONOTONIC, XGB_PARAMS,
                       _engineer, _engineer_chained)
FEATURES = RECIPE.features
assert FEATURES[len(RAW_ISOLATED_FEATURES) + len(ENGINEERED_FEATURES):][:2] == UPSTREAM_FEATURES

load_training_frame = RECIPE.load_training_frame
fit = RECIPE.fit
predict_frame = RECIPE.predict_frame


def design_matrix(df: pd.DataFrame, fill_values: dict, features=None) -> pd.DataFrame:
    return RECIPE.design_matrix(df, fill_values, features or FEATURES)


def train_and_evaluate() -> dict:
    return RECIPE.train_and_evaluate(extra_variants={'baseline': BASELINE_FEATURES})


def _load_model_data() -> dict:
    return RECIPE.load()


def predict_risk(patient) -> float:
    """Calibrated 10-year CHD probability for one patient. If diabetes_risk /
    ckd_risk are absent they are computed from the shipped upstream models."""
    return RECIPE.predict_risk(patient)


def predict_risk_batch(patient_df: pd.DataFrame) -> pd.DataFrame:
    return RECIPE.predict_risk_batch(patient_df, 'heart_risk')


if __name__ == "__main__":
    train_and_evaluate()
