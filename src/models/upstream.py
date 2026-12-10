"""
Upstream risk features for the chained (Heart, Hypertension) models.

``add_upstream_risks(df)`` appends ``diabetes_risk`` and ``ckd_risk`` from the
shipped Diabetes and CKD models.

``crossfit=True`` is for building *training* data. If a row's person (NHANES
``seqn``) was in an upstream model's own training set, the shipped model has
already seen them, so its score for them is over-confident (the Diabetes
model scores AUC ~0.90 on its own training rows vs ~0.88 on new people).
Feeding those scores to the Hypertension model — whose cohort is 97% the same
people — leaked label information into its training and its evaluation.
With cross-fitting, each overlapping person gets a score from an upstream
model trained *without* them, which is what a real new patient gets.
"""
import numpy as np
import pandas as pd

from src.models import common

UPSTREAM_FEATURES = ["diabetes_risk", "ckd_risk"]


def _upstream_modules():
    # Local import avoids a circular import at module load time.
    from src.models import ckd_model, diabetes_model
    return (("diabetes_risk", diabetes_model), ("ckd_risk", ckd_model))


def add_upstream_risks(df: pd.DataFrame, crossfit: bool = False,
                       n_splits: int = common.N_SPLITS) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    for col, module in _upstream_modules():
        probs = np.asarray(module.predict_frame(module._load_model_data(), df), dtype=float)
        if crossfit and "seqn" in df.columns:
            train = module.load_training_frame()
            if "seqn" in train.columns:
                overlap = df["seqn"].isin(train["seqn"]).to_numpy()
                if overlap.any():
                    ids = df.loc[overlap, "seqn"].unique()
                    rng = np.random.default_rng(common.SEED)
                    rng.shuffle(ids)
                    for fold_ids in np.array_split(ids, n_splits):
                        fold_model = module.fit(train[~train["seqn"].isin(fold_ids)])
                        rows = df["seqn"].isin(fold_ids).to_numpy()
                        probs[rows] = module.predict_frame(fold_model, df.loc[rows])
                    print(f"  cross-fitted {col} for {int(overlap.sum())} rows that were in "
                          f"the {module.NAME} training set")
        df[col] = probs
    return df


def ensure_upstream(df: pd.DataFrame) -> pd.DataFrame:
    """Fill in diabetes_risk / ckd_risk from the shipped models where absent."""
    if all(c in df.columns and df[c].notna().all() for c in UPSTREAM_FEATURES):
        return df
    computed = add_upstream_risks(df)
    df = df.copy().reset_index(drop=True)
    for c in UPSTREAM_FEATURES:
        if c not in df.columns:
            df[c] = computed[c].to_numpy()
        else:
            df[c] = df[c].fillna(pd.Series(computed[c].to_numpy(), index=df.index))
    return df
