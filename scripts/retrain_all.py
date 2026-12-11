"""
Retrain every model in dependency order and write reports/model_metrics.json.

Order matters: Heart and Hypertension consume the Diabetes and CKD scores, so
the upstream models are trained (and saved) first.

For each model the JSON holds:
  * ``cv``   — pooled 5-fold CV on the locked 80% train split
  * ``test`` — the recipe trained on the 80% split, scored on the untouched 20%
plus ablations (isolated vs chained, CKD with creatinine, Heart full panel).
The dashboard and README read their numbers from this file.
"""
import json
import os
import sys
from datetime import date

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.models import ckd_model, diabetes_model, heart_model, hypertension_model  # noqa: E402

OUT = os.path.join(ROOT, "reports", "model_metrics.json")


def _round(obj):
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 4)
    return obj


def main():
    summary = {
        "_protocol": ("Real data only (no SMOTE); blanks kept for XGBoost; Platt calibration on "
                      "out-of-fold scores; hyperparameters tuned on the 80% train split only; "
                      "cross-fitted upstream risks; 'test' = untouched stratified 20% split."),
        "_generated": date.today().isoformat(),
    }
    print("\n########## 1/4  DIABETES (upstream) ##########")
    summary["diabetes"] = diabetes_model.train_and_evaluate()
    print("\n########## 2/4  CKD (upstream) ##########")
    summary["ckd"] = ckd_model.train_and_evaluate()
    print("\n########## 3/4  HEART DISEASE (chained) ##########")
    summary["heart"] = heart_model.train_and_evaluate()
    print("\n########## 4/4  HYPERTENSION (chained) ##########")
    summary["hypertension"] = hypertension_model.train_and_evaluate()

    with open(OUT, "w") as f:
        json.dump(_round(summary), f, indent=2)
    print(f"\nMetrics written to {OUT}")


if __name__ == "__main__":
    main()
