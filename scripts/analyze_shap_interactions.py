"""
SHAP interaction analysis: find which feature *pairs* actually interact in
each shipped model, rather than guessing engineered interaction terms by
clinical intuition (which is how pulse_pressure/age_glucose_interaction/
bmi_age_interaction were originally picked).

Uses XGBoost's TreeExplainer.shap_interaction_values, which decomposes each
prediction into per-feature main effects plus pairwise interaction effects.
Ranks feature pairs by mean |interaction SHAP value| across a sample of the
training data — the pairs at the top are where the model's prediction for
one feature genuinely depends on the value of another, not just two features
that are each independently predictive.

Usage:
    python scripts/analyze_shap_interactions.py                # all 4 models
    python scripts/analyze_shap_interactions.py --model diabetes
    python scripts/analyze_shap_interactions.py --top 15 --sample 2000
"""
import argparse
import os
import sys

import numpy as np
import shap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.models import ckd_model, common, diabetes_model, heart_model, hypertension_model  # noqa: E402

MODULES = {"diabetes": diabetes_model, "ckd": ckd_model, "heart": heart_model,
           "hypertension": hypertension_model}
LOADERS = MODULES  # kept for the --model choices


def _data(module):
    """Design matrix exactly as the shipped model sees it (real rows only, no
    SMOTE; chained models get cross-fitted upstream risks)."""
    df = module.load_training_frame()
    raw = module.RECIPE._raw_needed(module.FEATURES) if hasattr(module, "RECIPE") else module.RAW_FEATURES
    fills = common.fill_values_for(df, raw)
    X = module.design_matrix(df, fills, module.FEATURES)
    params = module.RECIPE.params if hasattr(module, "RECIPE") else module.XGB_PARAMS
    return X, df[module.TARGET].astype(int), params


def analyze_one(name, top_n, sample_size, seed=common.SEED):
    from xgboost import XGBClassifier

    X, y, params = _data(MODULES[name])
    model = XGBClassifier(**params).fit(X, y)

    sample = X.sample(n=min(sample_size, len(X)), random_state=seed)
    explainer = shap.TreeExplainer(model)
    interactions = explainer.shap_interaction_values(sample)  # (n, f, f)

    mean_abs = np.abs(interactions).mean(axis=0)
    feats = list(X.columns)
    pairs = []
    for i in range(len(feats)):
        for j in range(i + 1, len(feats)):
            pairs.append((feats[i], feats[j], mean_abs[i, j]))
    pairs.sort(key=lambda p: p[2], reverse=True)

    print(f"\n{'='*60}\n{name} — top {top_n} feature-pair interactions\n{'='*60}")
    for f1, f2, score in pairs[:top_n]:
        print(f"  {f1:26s} x {f2:26s}  {score:.5f}")

    print("\n  Main-effect magnitudes (diagonal), for context:")
    main = sorted(zip(feats, np.diag(mean_abs)), key=lambda p: p[1], reverse=True)
    for f, score in main[:8]:
        print(f"    {f:26s}  {score:.5f}")

    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(LOADERS.keys()), default=None)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--sample", type=int, default=1500)
    args = parser.parse_args()

    models = [args.model] if args.model else list(LOADERS.keys())
    for name in models:
        analyze_one(name, args.top, args.sample)


if __name__ == "__main__":
    main()
