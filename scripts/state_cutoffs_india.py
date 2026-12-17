"""
State-wise screening cut-offs for the NFHS-5 Diabetes and Hypertension models.

Same data, splits and XGBoost (inputs incl. urban/rural + state) as scripts/train_india_models.py. For each state:
  * the cut-off is the score that catches 85% of that state's cases in the VALIDATION split;
  * if the state has fewer than MIN_VAL_POS validation cases the estimate is too noisy, so it falls back to
    the national cut-off;
  * the test split is only scored, once.
Compared with the single national cut-off. Writes reports/india_state_cutoffs.json (aggregates only).
Usage: python scripts/state_cutoffs_india.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import train_india_models as T  # noqa: E402
from src.models import common  # noqa: E402

MIN_VAL_POS = 100
MIN_TEST_N = 200
STATES = {1: "Jammu & Kashmir", 2: "Himachal Pradesh", 3: "Punjab", 4: "Chandigarh", 5: "Uttarakhand", 6: "Haryana",
          7: "Delhi", 8: "Rajasthan", 9: "Uttar Pradesh", 10: "Bihar", 11: "Sikkim", 12: "Arunachal Pradesh",
          13: "Nagaland", 14: "Manipur", 15: "Mizoram", 16: "Tripura", 17: "Meghalaya", 18: "Assam",
          19: "West Bengal", 20: "Jharkhand", 21: "Odisha", 22: "Chhattisgarh", 23: "Madhya Pradesh", 24: "Gujarat",
          25: "Dadra & Nagar Haveli and Daman & Diu", 27: "Maharashtra", 28: "Andhra Pradesh", 29: "Karnataka",
          30: "Goa", 31: "Lakshadweep", 32: "Kerala", 33: "Tamil Nadu", 34: "Puducherry",
          35: "Andaman & Nicobar Islands", 36: "Telangana", 37: "Ladakh"}


def rates(y, p, thr):
    f = p >= thr
    pos, neg = y == 1, y == 0
    return {"recall": float((f & pos).sum() / pos.sum()), "specificity": float((~f & neg).sum() / neg.sum()),
            "flagged": float(f.mean())}


def run(task, spec, df):
    d = df[spec["filter"](df)].reset_index(drop=True)
    y = d[spec["label"]].astype(int).to_numpy()
    grp = (d.state.astype(int) * 100000 + d.cluster).to_numpy()
    tr_i, te_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=common.SEED).split(d, y, grp))
    tr2, va2 = next(GroupShuffleSplit(1, test_size=0.2, random_state=common.SEED).split(d.iloc[tr_i], y[tr_i], grp[tr_i]))
    fit_i, val_i = tr_i[tr2], tr_i[va2]
    geo = [s for s in spec["sets"] if "geography" in s][0]
    X = expand = T.expand(d, spec["sets"][geo])
    model = T.make_models(list(X.columns), spec["increasing"], False)["xgboost"]
    pv, pt = T.fit_predict("xgboost", model, X.iloc[fit_i], y[fit_i], X.iloc[val_i], y[val_i], X.iloc[te_i])
    yv, yt = y[val_i], y[te_i]
    sv, st = d.state.iloc[val_i].astype(int).to_numpy(), d.state.iloc[te_i].astype(int).to_numpy()
    national = common.screening_threshold(yv, pv)
    cut = {}
    for s in np.unique(sv):
        m = sv == s
        cut[int(s)] = (common.screening_threshold(yv[m], pv[m]), "own") if yv[m].sum() >= MIN_VAL_POS else (national, "national")
    thr_te = np.array([cut.get(int(s), (national, "national"))[0] for s in st])
    flagged_state = pt >= thr_te
    pos, neg = yt == 1, yt == 0
    overall = {"national_cutoff": {"threshold": float(national), **rates(yt, pt, national)},
               "state_cutoffs": {"recall": float((flagged_state & pos).sum() / pos.sum()),
                                 "specificity": float((~flagged_state & neg).sum() / neg.sum()),
                                 "flagged": float(flagged_state.mean())}}
    rows = []
    for s in sorted(np.unique(st)):
        m = st == s
        if m.sum() < MIN_TEST_N or yt[m].sum() < 10:
            continue
        nat = rates(yt[m], pt[m], national)
        sc = rates(yt[m], pt[m], cut.get(int(s), (national, "national"))[0])
        rows.append({"state": STATES.get(int(s), str(s)), "n_test": int(m.sum()), "test_cases": int(yt[m].sum()),
                     "cutoff_source": cut.get(int(s), (national, "national"))[1],
                     "state_threshold": float(cut.get(int(s), (national,))[0]),
                     "national": nat, "state_wise": sc})
    own = [r for r in rows if r["cutoff_source"] == "own"]
    summ = {"states_reported": len(rows), "states_with_own_cutoff": len(own), "states_on_national_fallback": len(rows) - len(own),
            "national_recall_range": [min(r["national"]["recall"] for r in rows), max(r["national"]["recall"] for r in rows)],
            "state_wise_recall_range_own_cutoff_states": [min(r["state_wise"]["recall"] for r in own), max(r["state_wise"]["recall"] for r in own)] if own else None,
            "states_below_80pct_recall_national": sum(r["national"]["recall"] < 0.80 for r in rows),
            "states_below_80pct_recall_state_wise": sum(r["state_wise"]["recall"] < 0.80 for r in rows)}
    print(task, json.dumps({"overall": overall, "summary": summ}, indent=1))
    return {"feature_set": geo, "min_validation_cases_for_own_cutoff": MIN_VAL_POS, "overall_test": overall,
            "summary": summ, "per_state_test": rows}


if __name__ == "__main__":
    df = pd.read_csv(T.DATA)
    out = {"note": "XGBoost + geography inputs; cut-offs fitted on validation split, scored once on test split.",
           "tasks": {t: run(t, s, df) for t, s in T.TASKS.items()}}
    path = os.path.join(common.PROJECT_ROOT, "reports", "india_state_cutoffs.json")
    json.dump(out, open(path, "w"), indent=2)
    print("wrote", path)
