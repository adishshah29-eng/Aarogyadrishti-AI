"""
Transfer check: how well does the CKD model do on NHANES participants coded "Non-Hispanic Asian"?

The model is trained WITHOUT any of those participants (RIDRETH3 == 6) and then scored on them, so the result
is a genuine out-of-group test.  The NHANES Asian group is US residents of many origins (Chinese, Filipino,
Indian, ...); it is NOT an Indian sample and says nothing about India directly.  Same-size random groups of
non-Asian participants, run through the identical protocol, show how much AUC varies by chance.

Usage: python scripts/check_ckd_asian_subgroup.py        -> reports/ckd_asian_subgroup.json
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import ckd_model as m, common  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = common.PROJECT_ROOT


def main():
    demo = pd.read_sas(os.path.join(ROOT, "data/raw/nhanes/2017-2018/DEMO_J.xpt"), format="xport")[["SEQN", "RIDRETH3"]]
    df = m.load_training_frame().merge(demo, left_on="seqn", right_on="SEQN", how="left")
    asian = df.RIDRETH3 == 6
    drop = ["RIDRETH3", "SEQN"]
    thr = json.load(open(os.path.join(ROOT, "reports/model_metrics.json")))["ckd"]["checkup_safe"]["screening"]["threshold"]

    model = m.fit(df[~asian].drop(columns=drop))
    p = m.predict_frame(model, df[asian])
    y = df[asian].classification.to_numpy()
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            boots.append(roc_auc_score(y[i], p[i]))
    slope, icpt = common.calibration_slope_intercept(y, p)
    flag = p >= thr
    asian_res = {"n": int(asian.sum()), "ckd_prevalence": float(y.mean()),
                 "auc": float(roc_auc_score(y, p)), "auc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                 "brier": float(brier_score_loss(y, p)), "brier_baseline": float(y.mean() * (1 - y.mean())),
                 "mean_predicted": float(p.mean()), "calibration_slope": slope, "calibration_intercept": icpt,
                 "cutoff_from_shipped_model": thr,
                 "recall_at_cutoff": float((flag & (y == 1)).sum() / y.sum()),
                 "specificity_at_cutoff": float((~flag & (y == 0)).sum() / (y == 0).sum()), "flagged": float(flag.mean())}

    others = df[~asian].reset_index(drop=True)
    aucs = []
    for s in range(10):
        idx = np.random.default_rng(s).choice(len(others), int(asian.sum()), replace=False)
        te, tr = others.iloc[idx], others.drop(index=idx)
        mm = m.fit(tr.drop(columns=drop))
        aucs.append(float(roc_auc_score(te.classification, m.predict_frame(mm, te))))
    out = {"note": "Model trained without any NHANES 'Non-Hispanic Asian' participants, scored on them.",
           "asian": asian_res, "comparison_random_non_asian_groups_same_size": {
               "aucs": aucs, "mean": float(np.mean(aucs)), "min": min(aucs), "max": max(aucs)}}
    path = os.path.join(ROOT, "reports", "ckd_asian_subgroup.json")
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
