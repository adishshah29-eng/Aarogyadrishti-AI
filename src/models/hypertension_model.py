"""
Hypertension model (downstream / chained).

What it predicts: the likelihood that a person **has been diagnosed with high
blood pressure** (NHANES BPQ020, "ever told by a doctor") — cross-sectional.
Measured BP is an input, so this partly re-learns the BP thresholds; people
with high BP who were never told are labelled negative. Both are documented
limitations.

Training cohort: NHANES 2021-2023 (8,139 real adults, ~36.3% positive), built
by ``scripts/build_hypertension_nhanes.py``. No synthetic rows; calibrated.

It consumes ``diabetes_risk`` and ``ckd_risk``. 97% of this cohort is also in
the Diabetes model's training set, so the training data uses cross-fitted
diabetes scores (see src/models/upstream.py) — each person's score comes from
a Diabetes model that never saw them.
"""
import os

import pandas as pd

from src.models import common
from src.models.chained import ChainedRecipe
from src.models.feature_engineering import (add_comorbidity_risk_interaction,
                                            add_mean_arterial_pressure, add_pulse_pressure)
from src.models.tuned_params import load_tuned
from src.models.upstream import UPSTREAM_FEATURES

NAME = "hypertension"
DATA_CSV = os.path.join(common.DATA_PROCESSED, "hypertension_nhanes_clean.csv")
TARGET = "Outcome"

RAW_ISOLATED_FEATURES = ['age', 'sex', 'bmi', 'systolic_bp', 'diastolic_bp', 'cholesterol', 'glucose', 'smoking',
                         'waist_circumference', 'resting_pulse', 'uric_acid', 'bun', 'triglycerides', 'cigs_per_day']
ENGINEERED_FEATURES = ['pulse_pressure', 'mean_arterial_pressure']
CHAINED_ENGINEERED_FEATURES = ['comorbidity_risk_interaction']

# age↑ sex(any) bmi↑ sysBP↑ diaBP↑ chol↑ glucose↑ smoking↑
# waist↑ pulse↑ uric_acid↑ bun↑ triglycerides↑ cigs↑ pulse_pressure↑ MAP↑ dia_risk↑ ckd_risk↑ comorbidity_interaction↑
CHAINED_MONOTONIC = (1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)

DEFAULT_PARAMS = {'n_estimators': 300, 'max_depth': 3, 'learning_rate': 0.05, 'min_child_weight': 5,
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
    return RECIPE.train_and_evaluate()


def _load_model_data() -> dict:
    return RECIPE.load()


def predict_risk(patient) -> float:
    return RECIPE.predict_risk(patient)


def predict_risk_batch(patient_df: pd.DataFrame) -> pd.DataFrame:
    return RECIPE.predict_risk_batch(patient_df, 'hypertension_risk')


if __name__ == "__main__":
    train_and_evaluate()
