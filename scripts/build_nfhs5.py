"""
Build the NFHS-5 (India 2019-21) adult biomarker table used by the India models.

Input : data/raw/india/nfhs5/PR/IAPR7EFL.DTA   (DHS Household Member Recode; licensed, git-ignored)
Output: data/raw/india/nfhs5/derived/nfhs5_adults.csv.gz   (also git-ignored; row-level, never commit)

Usage : python scripts/build_nfhs5.py [path/to/IAPR7EFL.DTA]

Rules (all from the file's own .MAP codebook, see docs/nfhs5_variable_mapping.md):
* Keep adults 15-94 of sex male/female who were measured for blood pressure (any valid reading).
* BP = mean of 2nd and 3rd readings (DHS convention); falls back to the 1st reading if neither is valid.
* Glucose 20-498 mg/dL (499 = "499+", kept as 499); codes 995-999 = not measured.
* BMI from measured height/weight (women HA2/HA3, men HB2/HB3; both stored x10).
* Labels:
    hypertension = mean BP >= 140/90  OR on BP medicine (SHB21)  OR told high BP twice (SHB20)
    diabetes     = FASTED (>= 8 h, SHB53) glucose >= 126 OR on glucose medicine (SHB57) OR told high glucose twice (SHB56)
  Diabetes is only defined for people who fasted; everyone else is left blank, never treated as negative.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_IN = os.path.join(ROOT, "data", "raw", "india", "nfhs5", "PR", "IAPR7EFL.DTA")
OUT_DIR = os.path.join(ROOT, "data", "raw", "india", "nfhs5", "derived")
OUT = os.path.join(OUT_DIR, "nfhs5_adults.csv.gz")

COLS = ["hv001", "hv002", "hv005", "hv024", "hv025", "shdist", "hv104", "hv105", "shweight", "shbsel",
        "shb18s", "shb18d", "shb25s", "shb25d", "shb29s", "shb29d", "shb20", "shb21",
        "shb53", "shb56", "shb57", "shb74", "sh25", "sh305", "ha2", "ha3", "hb2", "hb3"]


def _valid(s, lo, hi):
    return s.where(s.between(lo, hi))


def build(path=DEFAULT_IN) -> pd.DataFrame:
    df = pd.read_stata(path, columns=COLS, convert_categoricals=False)
    df = df[df.hv105.between(15, 94) & df.hv104.isin([1, 2])].copy()

    sbp = pd.concat([_valid(df[c], 60, 300) for c in ("shb25s", "shb29s")], axis=1).mean(axis=1)
    dbp = pd.concat([_valid(df[c], 30, 200) for c in ("shb25d", "shb29d")], axis=1).mean(axis=1)
    sbp = sbp.fillna(_valid(df.shb18s, 60, 300))
    dbp = dbp.fillna(_valid(df.shb18d, 30, 200))

    wt = np.where(df.hv104 == 2, df.ha2, df.hb2) / 10.0
    ht = np.where(df.hv104 == 2, df.ha3, df.hb3) / 10.0
    wt = pd.Series(wt, index=df.index).where(lambda s: s.between(10, 250))
    ht = pd.Series(ht, index=df.index).where(lambda s: s.between(100, 250))

    out = pd.DataFrame({
        "cluster": df.hv001, "household": df.hv002, "state": df.hv024.astype("Int64"),
        "urban": (df.hv025 == 1).astype(int), "district": df.shdist,
        "age": df.hv105, "sex": (df.hv104 == 1).astype(int),            # 1 = male, 0 = female
        "systolic_bp": sbp, "diastolic_bp": dbp,
        "glucose": _valid(df.shb74.replace(499, 499), 20, 499),
        "hours_since_ate": _valid(df.shb53, 0, 48),
        "bmi": wt / (ht / 100.0) ** 2,
        "waist_circumference": _valid(df.sh305, 30, 240),
        "tobacco": df.sh25.where(df.sh25.isin([0, 1])),
        "weight": df.shweight / 1e6,
    })
    out["bmi"] = out.bmi.where(out.bmi.between(10, 70))

    told_bp = df.shb20.where(df.shb20.isin([0, 1]))
    bp_med = df.shb21.where(df.shb21.isin([0, 1]))
    measured_bp = sbp.notna() & dbp.notna()
    high_bp = ((sbp >= 140) | (dbp >= 90)).astype(float)
    ht_label = ((high_bp == 1) | (bp_med == 1) | (told_bp == 1)).astype(float)
    known = measured_bp | (bp_med == 1) | (told_bp == 1)
    out["hypertension"] = ht_label.where(known)

    told_g = df.shb56.where(df.shb56.isin([0, 1]))
    g_med = df.shb57.where(df.shb57.isin([0, 1]))
    fasted = out.hours_since_ate >= 8
    glu_hi = (out.glucose >= 126).astype(float)
    dm_label = ((glu_hi == 1) | (g_med == 1) | (told_g == 1)).astype(float)
    out["diabetes_fasted"] = dm_label.where(fasted & out.glucose.notna())

    keep = out.systolic_bp.notna() | out.glucose.notna()
    out = out[keep].reset_index(drop=True)
    return out


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IN
    table = build(src)
    os.makedirs(OUT_DIR, exist_ok=True)
    table.to_csv(OUT, index=False, compression="gzip")
    print(f"wrote {OUT}: {len(table):,} rows")
    print(table[["hypertension", "diabetes_fasted"]].agg(["count", "mean"]).round(3))
