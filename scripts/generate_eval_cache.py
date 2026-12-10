"""
ROC and calibration data for all four models on the locked held-out split,
cached to models/eval_cache.pkl for the dashboard (and reused by
scripts/paper_artifacts.py).

Each model's shipped recipe (same features, params, calibration, monotonic
constraints) is trained on the locked 80% train split and scored on the
untouched 20% test split (src/models/common.locked_split). Hyperparameters
were tuned on the 80% split only, and the chained models' upstream risks are
cross-fitted, so nothing about the test rows leaks into the model.
"""
import os
import sys

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, brier_score_loss, roc_curve

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.models import ckd_model, common, diabetes_model, heart_model, hypertension_model  # noqa: E402

OUT = os.path.join(common.MODELS_DIR, "eval_cache.pkl")

MODELS = {
    "Diabetes": diabetes_model,
    "CKD": ckd_model,
    "Heart Disease": heart_model,
    "Hypertension": hypertension_model,
}


def evaluate_held_out():
    """Returns {name: {y_test, probs, model, n_test, pos_rate}}."""
    results = {}
    for name, module in MODELS.items():
        print(f"\n── {name} ──")
        df = module.load_training_frame()
        _, y_test, probs, model_data = common.holdout(df, module.TARGET, module.fit, module.predict_frame)
        y_test = np.asarray(y_test).astype(int)
        print(f"  Held-out n_test={len(y_test)}  pos_rate={y_test.mean():.4f}")
        results[name] = {
            "y_test": y_test,
            "probs": np.asarray(probs, dtype=float),
            "model": model_data["model"],
            "n_test": int(len(y_test)),
            "pos_rate": float(y_test.mean()),
        }
    return results


def main():
    cache = {}
    for name, row in evaluate_held_out().items():
        y_test, probs = row["y_test"], row["probs"]
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = auc(fpr, tpr)
        prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
        print(f"  {name} held-out ROC AUC = {roc_auc:.4f}  Brier = {brier_score_loss(y_test, probs):.4f}")
        cache[name] = {
            "fpr": fpr.tolist(), "tpr": tpr.tolist(), "roc_auc": float(roc_auc),
            "prob_true": prob_true.tolist(), "prob_pred": prob_pred.tolist(),
            "brier": float(brier_score_loss(y_test, probs)),
            "n_test": row["n_test"], "pos_rate": row["pos_rate"],
        }
    joblib.dump(cache, OUT)
    print(f"\n✓ eval_cache.pkl saved to {OUT}")


if __name__ == "__main__":
    main()
