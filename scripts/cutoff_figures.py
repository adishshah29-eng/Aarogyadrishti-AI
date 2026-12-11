"""
Slide figures: what the models learned about fasting sugar and blood pressure,
with the clinical guideline cut-offs drawn on top. No cut-off is programmed
into any model, so where the learned curves bend is evidence of how the
models reason.

Writes reports/slides/glucose_cutoffs.png and reports/slides/bp_cutoffs.png
(16:9, 2000 x 1125 px) and prints the numbers quoted in reports/slides/README.md.

Run:  python -m scripts.cutoff_figures      (needs matplotlib)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.chaining.cri import get_full_risk_profile  # noqa: E402
from src.models import diabetes_model, hypertension_model  # noqa: E402

OUT = os.path.join(ROOT, "reports", "slides")

# reference palette (dataviz skill): categorical slots 1-2, text inks, recessive greys
SERIES = ["#257de0", "#f47230"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#d9d9d9"
BANDS = ["#ffffff", "#f4f4f4", "#e9e9e9", "#dedede"]

# two example people (same encoding as the dashboard)
HEALTHY_45 = {"age": 45.0, "sex": 1.0, "bmi": 70 / 1.75 ** 2, "systolic_bp": 118.0, "diastolic_bp": 76.0,
              "glucose": 92.0, "cholesterol": 180.0, "smoking": 0.0, "cigs_per_day": 0.0, "cigsPerDay": 0.0,
              "waist_circumference": 84.0, "prevalentHyp": 0.0, "BPMeds": 0.0}
OVERWEIGHT_50 = {"age": 50.0, "sex": 1.0, "bmi": 82 / 1.70 ** 2, "systolic_bp": 132.0, "diastolic_bp": 84.0,
                 "glucose": 112.0, "cholesterol": 215.0, "smoking": 0.0, "cigs_per_day": 0.0, "cigsPerDay": 0.0,
                 "waist_circumference": 98.0, "triglycerides": 180.0, "prevalentHyp": 0.0, "BPMeds": 0.0}
GLUCOSE_ZONES = ["Normal\n<100", "Prediabetes\n100–125", "Diabetes\n≥126"]
PEOPLE = [("Healthy man, 45 (BMI 23, waist 84 cm)", HEALTHY_45),
          ("Overweight man, 50 (BMI 28, waist 98 cm)", OVERWEIGHT_50)]


def _style():
    plt.rcParams.update({
        "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
        "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 15, "axes.titlecolor": TEXT, "axes.titleweight": "bold", "axes.titlelocation": "left",
    })


def _bands(ax, edges, names):
    """Shade guideline zones in neutral greys; label each zone at the top (narrow zones staggered)."""
    lo, hi = ax.get_xlim()
    bounds = [lo] + list(edges) + [hi]
    for i, name in enumerate(names):
        a, b = max(bounds[i], lo), min(bounds[i + 1], hi)
        ax.axvspan(a, b, color=BANDS[i], zorder=0, lw=0)
        y = 0.98 if i % 2 == 0 else 0.88
        ax.text((a + b) / 2, y, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=10, color=TEXT_2, linespacing=1.1, zorder=5,
                bbox=dict(facecolor=BANDS[i], edgecolor="none", pad=1.5))
    for e in edges:
        ax.axvline(e, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)


def _binned(x, y, edges, min_n=20):
    b = pd.cut(x, edges, right=False)
    g = pd.DataFrame({"x": x, "y": y}).groupby(b, observed=True).agg(x=("x", "mean"), y=("y", "mean"),
                                                                        n=("y", "size"))
    return g[g["n"] >= min_n]


def _dependence(ax, x, s, edges, xlim, ylabel):
    ax.set_xlim(*xlim)
    ax.scatter(np.clip(x, *xlim), s, s=9, color=SERIES[0], alpha=0.18, lw=0, zorder=2, rasterized=True)
    m = _binned(x, s, edges)
    ax.plot(m["x"], m["y"], color=TEXT, lw=2, zorder=3, label="Average for people at that value")
    ax.axhline(0, color=TEXT_2, lw=0.8, zorder=1)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="lower right", frameon=False, fontsize=11)
    return m


def _curves(ax, xs, risk_fn, xlim, label_at):
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 112)          # headroom so the zone labels sit above the curves
    ax.set_yticks(range(0, 101, 20))
    for (name, person), color in zip(PEOPLE, SERIES):
        ys = [risk_fn(person, x) * 100 for x in xs]
        ax.plot(xs, ys, color=color, lw=2, zorder=3, label=name)
        i = int(np.argmin(np.abs(np.asarray(xs) - label_at)))
        ax.plot([xs[i]], [ys[i]], "o", ms=8, color=color, mec="white", mew=2, zorder=4)
        ax.annotate(f"{ys[i]:.0f}%", (xs[i], ys[i]), xytext=(-10, 8), textcoords="offset points",
                    ha="right", fontsize=11, color=TEXT, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=11)


def _frame(title, subtitle, footer):
    fig = plt.figure(figsize=(13.333, 7.5), dpi=150)
    fig.text(0.04, 0.96, title, fontsize=22, fontweight="bold", color=TEXT, va="top")
    fig.text(0.04, 0.905, subtitle, fontsize=14, color=TEXT_2, va="top")
    fig.text(0.04, 0.02, footer, fontsize=10.5, color=TEXT_2, va="bottom", linespacing=1.4)
    axes = fig.subplots(1, 2, gridspec_kw={"left": 0.075, "right": 0.98, "top": 0.78, "bottom": 0.215,
                                           "wspace": 0.2})
    return fig, axes


def glucose_figure():
    df = diabetes_model.load_training_frame()
    md = diabetes_model._load_model_data()
    X = diabetes_model.design_matrix(df, md["fill_values"], md["features"])
    X = X[X["glucose"].notna()]
    sv = shap.TreeExplainer(md["model"]).shap_values(X)
    cols = list(X.columns)
    s = sv[:, cols.index("glucose")] + sv[:, cols.index("age_glucose_interaction")]
    x = X["glucose"].to_numpy()

    fig, (a1, a2) = _frame(
        "Diabetes model: effect of fasting sugar, with the ADA cut-offs marked",
        "Left: how each person's sugar moved their diabetes score.  Right: likelihood for two people as only their sugar changes.",
        f"Each dot is one NHANES 2021–23 adult with a measured fasting glucose (n = {len(x):,}); values above 250 are drawn at 250.\n"
        "Sugar effect = SHAP value of fasting glucose plus its age × glucose term, in log-odds. No cut-off is programmed into the model.\n"
        "ADA: fasting glucose 100–125 mg/dL = prediabetes, 126 or higher = diabetes.")
    m = _dependence(a1, x, s, np.arange(60, 405, 5), (60, 250),
                    "Effect on diabetes score (SHAP)\n← lowers risk      raises risk →")
    a1.set_title("Every adult in the survey", pad=10)
    _bands(a1, [100, 126], GLUCOSE_ZONES)
    a1.set_xlabel("Fasting blood sugar (mg/dL)")

    xs = list(range(70, 201, 1))
    _curves(a2, xs, lambda p, g: get_full_risk_profile(dict(p, glucose=float(g)))["diabetes_risk"], (70, 200), 135)
    a2.set_title("Two example people", pad=10)
    a2.set_ylabel("Likelihood of having diabetes now (%)")
    _bands(a2, [100, 126], GLUCOSE_ZONES)
    a2.set_xlabel("Fasting blood sugar (mg/dL)")
    path = os.path.join(OUT, "glucose_cutoffs.png")
    fig.savefig(path)
    plt.close(fig)
    return path, m


def bp_figure():
    df = hypertension_model.load_training_frame()
    md = hypertension_model._load_model_data()
    X = hypertension_model.design_matrix(df, md["fill_values"], md["features"])
    X = X[X["systolic_bp"].notna()]
    sv = shap.TreeExplainer(md["model"]).shap_values(X)
    cols = list(X.columns)
    s = sum(sv[:, cols.index(c)] for c in ("systolic_bp", "diastolic_bp", "pulse_pressure", "mean_arterial_pressure"))
    x = X["systolic_bp"].to_numpy()
    zones = ["Normal\n<120", "Elevated\n120–129", "Stage 1\n130–139", "Stage 2\n≥140"]

    fig, (a1, a2) = _frame(
        "Blood-pressure model: effect of the reading, with ACC/AHA 2017 zones marked",
        "Left: how each person's reading moved their score.  Right: likelihood for two people as only their reading changes.",
        f"Each dot is one NHANES 2021–23 adult with a measured BP (n = {len(x):,}). BP effect = SHAP of systolic, diastolic, pulse pressure "
        "and mean arterial pressure together, in log-odds.\nNo cut-off is programmed into the model. The label is a doctor's diagnosis; "
        "treated people often have normal readings, which smooths the curve.\nZones use the systolic number. Right panel: diastolic set "
        "to 0.6 × systolic + 2 (e.g. 130/80).")
    m = _dependence(a1, x, s, np.arange(80, 265, 5), (85, 200),
                    "Effect on high-BP score (SHAP)\n← lowers risk      raises risk →")
    a1.set_title("Every adult in the survey", pad=10)
    _bands(a1, [120, 130, 140], zones)
    a1.set_xlabel("Systolic blood pressure (mmHg)")

    xs = list(range(95, 186, 1))
    _curves(a2, xs, lambda p, v: get_full_risk_profile(
        dict(p, systolic_bp=float(v), diastolic_bp=0.6 * v + 2))["hypertension_risk"], (95, 185), 150)
    a2.set_title("Two example people", pad=10)
    a2.set_ylabel("Likelihood of having high blood pressure (%)")
    _bands(a2, [120, 130, 140], zones)
    a2.set_xlabel("Systolic blood pressure (mmHg)")
    path = os.path.join(OUT, "bp_cutoffs.png")
    fig.savefig(path)
    plt.close(fig)
    return path, m


def _describe(name, m):
    m = m.reset_index(drop=True)
    cross = m[m["y"] > 0]["x"].iloc[0] if (m["y"] > 0).any() else float("nan")
    rise = (m["y"].diff() / m["x"].diff()).fillna(0)
    i = int(rise.idxmax())
    print(f"{name}: first average above zero at ~{cross:.0f}; steepest rise between ~{m['x'][i-1]:.0f} and "
          f"~{m['x'][i]:.0f}; average effect by value:")
    print("   " + "  ".join(f"{a:.0f}:{b:+.2f}" for a, b in zip(m["x"], m["y"])))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    _style()
    for fn, name in ((glucose_figure, "glucose"), (bp_figure, "systolic BP")):
        path, m = fn()
        print("Wrote", path)
        _describe(name, m)
