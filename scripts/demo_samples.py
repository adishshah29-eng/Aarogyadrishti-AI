"""
Sample patients and real held-out examples for the presentation and live demo.

Writes, in demo/:
  patients.csv            seven fictional demo patients: what to type in, and
                          what the app shows (computed here by the real models)
  heldout_examples.csv    real NHANES / Framingham people from the locked 20%
                          test split, picked at random, with the true answer
  risk_bands.csv          for each model and risk band: how many held-out people
                          in that band really had the condition
  README.md               the demo script: what to type, what you'll see, what to say
With --render (needs Playwright), also:
  reports/slides/demo_patients.png   16:9 slide of the seven patients
  demo/sample_lab_report.pdf         a fictional lab report for the upload demo

The demo patients are made up for the demo; no model was trained on them. The
held-out people are real survey participants the evaluated models never saw.
Run from the repo root:  python scripts/demo_samples.py --render
"""
import argparse
import html
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.chaining.cri import compute_cri, get_full_risk_profile  # noqa: E402
from src.explainability.factors import explain  # noqa: E402
from src.explainability.levers import biggest_levers  # noqa: E402
from src.explainability.reference import healthy_reference  # noqa: E402
from src.explainability.summary import build_summary, level  # noqa: E402
from src.models import ckd_model, common, diabetes_model, heart_model, hypertension_model  # noqa: E402
from src.schema import encode_inputs  # noqa: E402

DEMO_DIR = os.path.join(ROOT, "demo")
SLIDES_DIR = os.path.join(ROOT, "reports", "slides")

# Card names and model modules, as on the results page.
MODELS = {"Diabetes": diabetes_model, "CKD": ckd_model, "Heart Disease": heart_model,
          "Hypertension": hypertension_model}
KEYS = {"Diabetes": "diabetes_risk", "CKD": "ckd_risk", "Heart Disease": "heart_risk",
        "Hypertension": "hypertension_risk"}

# ── Demo patients (fictional) ─────────────────────────────────────────────────
# Field names follow the wizard. None = the "I don't know" box stays ticked.
OPTIONAL = ("waist", "pulse", "uric_acid", "bun", "triglycerides")
PATIENTS = [
    dict(id="A", name="Ananya", story="Healthy young woman",
         use="a healthy person gets a calm, one-line result",
         age=26, sex="Female", height=160, weight=54, sbp=112, dbp=72, glucose=86, chol=165,
         smoking="Never", cigs=0, bp_before="No", bp_meds="No",
         point="Everything is low and the summary is one line. A healthy person is not scared."),
    dict(id="B", name="Rohan", story="Healthy man in his 40s",
         use="age and sex add 0 points; the Doctor view explains small differences",
         age=45, sex="Male", height=175, weight=70, sbp=118, dbp=76, glucose=92, chol=180,
         waist=84, pulse=68, smoking="Never", cigs=0, bp_before="No", bp_meds="No",
         point="Low everywhere. In the Doctor view, the only differences from a healthy man of 45 "
               "are tiny; age and sex add exactly 0 points."),
    dict(id="C", name="Farhan", story="Overweight, but normal sugar",
         use="the old false alarm is fixed: normal sugar, diabetes stays low",
         age=55, sex="Male", height=172, weight=82, sbp=124, dbp=80, glucose=95, chol=200,
         smoking="Never", cigs=0, bp_before="No", bp_meds="No",
         point="The old version told people like him they would get diabetes. Now diabetes stays low "
               "because his fasting sugar is normal; weight shows up as a reason, not a diagnosis."),
    dict(id="D", name="Vikram", story="Pre-diabetes, overweight",
         use="pre-diabetes: HbA1c test and the change that helps most",
         age=50, sex="Male", height=170, weight=82, sbp=132, dbp=84, glucose=112, chol=215,
         waist=98, triglycerides=180, smoking="Never", cigs=0, bp_before="No", bp_meds="No",
         point="Sugar 112 is in the pre-diabetes range: the app asks for an HbA1c test and shows "
               "which change helps most."),
    dict(id="E", name="Sunita", story="Known high BP, on treatment",
         use="a known diagnosis shows as 'known', not a guess",
         age=58, sex="Female", height=158, weight=68, sbp=136, dbp=86, glucose=104, chol=210,
         smoking="Never", cigs=0, bp_before="Yes", bp_meds="Yes",
         point="High BP shows as 'known' instead of a guess, and the index counts it as certain."),
    dict(id="F", name="Kamala", story="Kidney warning signs",
         use="kidney warning signs; pairs with the sample lab report",
         age=66, sex="Female", height=155, weight=62, sbp=150, dbp=92, glucose=118, chol=220,
         uric_acid=7.4, bun=28, triglycerides=170, smoking="Never", cigs=0, bp_before="No", bp_meds="No",
         point="High BUN and uric acid with raised BP: kidney risk goes up and the app asks for a "
               "kidney function test."),
    dict(id="G", name="Rajesh", story="Smoker with high sugar and BP",
         use="critical case: summary, Doctor view, what-if simulator",
         age=62, sex="Male", height=168, weight=92, sbp=158, dbp=96, glucose=168, chol=250,
         waist=108, pulse=86, uric_acid=7.8, triglycerides=260, smoking="Current", cigs=10,
         bp_before="No", bp_meds="No",
         point="Critical: see a doctor this month. Bringing sugar from 168 to 95 is his biggest "
               "improvement; try it in the what-if simulator."),
]


def patient_dict(p: dict) -> dict:
    """The same encoding the dashboard does for these wizard answers."""
    bmi = p["weight"] / (p["height"] / 100) ** 2
    return encode_inputs(
        p["age"], p["sex"], bmi, p["sbp"], p["dbp"], p["glucose"], p["chol"], p["smoking"],
        height=p["height"], waist_circumference=p.get("waist"), resting_pulse=p.get("pulse"),
        uric_acid=p.get("uric_acid"), bun=p.get("bun"), triglycerides=p.get("triglycerides"),
        cigs_per_day=p["cigs"] if p["smoking"] == "Current" else 0.0,
        prevalent_hyp={"Yes": 1.0, "No": 0.0}.get(p["bp_before"]),
        bp_meds={"Yes": 1.0, "No": 0.0}[p["bp_meds"]])


def analyse(patient: dict) -> dict:
    """Risks, index, explanations, levers and summary, as the results page computes them."""
    known = patient.get("prevalentHyp") == 1.0

    def adjust(prof):
        return dict(prof, cri=compute_cri(prof["diabetes_risk"], prof["ckd_risk"], prof["heart_risk"], 1.0)) \
            if known else prof

    prof = adjust(get_full_risk_profile(patient))
    ref = healthy_reference(patient)
    rprof = get_full_risk_profile(ref)
    pc = dict(patient, diabetes_risk=prof["diabetes_risk"], ckd_risk=prof["ckd_risk"])
    rc = dict(ref, diabetes_risk=rprof["diabetes_risk"], ckd_risk=rprof["ckd_risk"])
    explanations = {}
    for card, module in MODELS.items():
        md = module._load_model_data()
        X = module.design_matrix(pd.DataFrame([pc]), md["fill_values"], md["features"])
        R = module.design_matrix(pd.DataFrame([rc]), md["fill_values"], md["features"])
        explanations[card] = explain(md, X, pc, X_ref=R, reference=rc)
    levers = biggest_levers(patient, adjust=adjust)
    pcts = {card: round(prof[key] * 100, 1) for card, key in KEYS.items()}
    summary = build_summary(pcts, patient, explanations, levers, known_hypertension=known)
    return dict(pcts=pcts, cri=round(prof["cri"] * 100, 1), summary=summary, levers=levers,
                explanations=explanations, known=known)


# ── Real held-out people ──────────────────────────────────────────────────────
BANDS = ["Low", "Medium", "High", "Critical"]
SOURCE = {"Diabetes": "NHANES 2021-23", "CKD": "NHANES 2017-18", "Heart Disease": "Framingham",
          "Hypertension": "NHANES 2021-23"}
PLAIN = {"Diabetes": "Diabetes", "CKD": "Kidney disease", "Heart Disease": "Heart disease (10 yrs)",
         "Hypertension": "High blood pressure"}


def heldout_predictions() -> dict:
    """Each model's recipe retrained on the locked 80% split and scored on the untouched 20%:
    the same numbers as the test AUCs in reports/model_metrics.json. (The shipped models were
    refitted on all rows, so scoring the test rows with them would be in-sample.)"""
    out = {}
    for card, module in MODELS.items():
        df = module.load_training_frame().reset_index(drop=True)
        y = df[module.TARGET].astype(int)
        _, test_idx = common.locked_split(y)
        _, y_test, probs, _ = common.holdout(df, module.TARGET, module.fit, module.predict_frame)
        out[card] = df.iloc[test_idx].assign(actual=np.asarray(y_test), predicted=np.asarray(probs) * 100)
    return out


def band_of(pct):
    return BANDS[min(int(pct // 25), 3)]


def risk_bands(held: dict) -> pd.DataFrame:
    rows = []
    for card, test in held.items():
        bands = test.predicted.map(band_of)
        for b in BANDS:
            sel = test[bands == b]
            rows.append(dict(model=PLAIN[card], band=b, people=len(sel), had_condition=int(sel.actual.sum()),
                             actual_pct=round(sel.actual.mean() * 100, 1) if len(sel) else None,
                             average_predicted_pct=round(sel.predicted.mean(), 1) if len(sel) else None))
    return pd.DataFrame(rows)


def false_alarms(held: dict) -> dict:
    """People WITHOUT the condition whom the model put in High or Critical."""
    out = {}
    for card, test in held.items():
        neg = test[test.actual == 0]
        out[PLAIN[card]] = (int((neg.predicted >= 50).sum()), len(neg))
    return out


def undiagnosed_high_bp(held: dict) -> tuple:
    """The BP label is 'ever told by a doctor'. Of the undiagnosed people the model flagged,
    how many had a measured BP of 140/90 or more at the survey exam?"""
    t = held["Hypertension"]
    flagged = t[(t.actual == 0) & (t.predicted >= 50)]
    high = int(((flagged.systolic_bp >= 140) | (flagged.diastolic_bp >= 90)).sum())
    return high, len(flagged)


def heldout_examples(held: dict, per_class: int = 4, seed: int = 2026) -> pd.DataFrame:
    """A random sample (not hand-picked) of people with and without each condition."""
    rng = np.random.default_rng(seed)
    rows = []
    for card, test in held.items():
        for actual in (1, 0):
            pool = test[test.actual == actual]
            pick = pool.iloc[np.sort(rng.choice(len(pool), size=per_class, replace=False))]
            for _, r in pick.iterrows():
                rows.append(dict(
                    model=PLAIN[card], source=SOURCE[card], person=r["patient_id"],
                    age=int(r["age"]), sex="M" if r["sex"] == 1 else "F",
                    bmi=_r(r.get("bmi")), systolic=_r(r.get("systolic_bp"), 0), diastolic=_r(r.get("diastolic_bp"), 0),
                    glucose=_r(r.get("glucose"), 0), cholesterol=_r(r.get("cholesterol"), 0),
                    smoker="yes" if r.get("smoking") == 1 else "no",
                    bun=_r(r.get("bun")), uric_acid=_r(r.get("uric_acid")),
                    actually_had_it="yes" if actual else "no",
                    predicted_pct=round(float(r["predicted"]), 1), band=band_of(r["predicted"])))
    return pd.DataFrame(rows)


def _r(v, nd=1):
    if v is None or pd.isna(v):
        return None
    return round(float(v), nd) if nd else int(round(float(v)))


# ── Tables for the demo patients ──────────────────────────────────────────────
def patient_rows(results: list) -> pd.DataFrame:
    rows = []
    for p, r in results:
        s = r["summary"]
        lever = r["levers"][0] if r["levers"] else None
        rows.append(dict(
            id=p["id"], name=p["name"], story=p["story"], age=p["age"], sex=p["sex"],
            height_cm=p["height"], weight_kg=p["weight"], bmi=round(p["weight"] / (p["height"] / 100) ** 2, 1),
            systolic_bp=p["sbp"], diastolic_bp=p["dbp"], fasting_glucose=p["glucose"], total_cholesterol=p["chol"],
            **{k: p.get(k) for k in OPTIONAL},
            smoking=p["smoking"], cigs_per_day=p["cigs"] if p["smoking"] == "Current" else 0,
            bp_diagnosed_before=p["bp_before"], on_bp_medicine=p["bp_meds"],
            diabetes_pct=r["pcts"]["Diabetes"], kidney_pct=r["pcts"]["CKD"],
            heart_10yr_pct=r["pcts"]["Heart Disease"],
            high_bp_pct="known" if r["known"] else r["pcts"]["Hypertension"],
            comorbidity_index=r["cri"], headline=s["headline"], why=s["reasons_text"],
            what_to_do=" | ".join(s["steps"]),
            biggest_change=f"{lever['label']} (index -{lever['cri_drop']:.1f})" if lever else "",
            point_to_make=p["point"]))
    return pd.DataFrame(rows)


def _opt(p, key, label, unit):
    return f"{label} {p[key]}{unit}" if p.get(key) is not None else None


def readme(results, bands: pd.DataFrame, alarms: dict, examples: pd.DataFrame, undiag: tuple) -> str:
    L = ["# Demo samples", "",
         "Sample patients to type into the live app, and real held-out people to show that the",
         "risk levels mean what they say. Made by `scripts/demo_samples.py`; every number below was",
         "computed by the shipped models, so the app shows the same values. Re-run the script after",
         "any retrain (`python scripts/demo_samples.py --render`).", "",
         "The seven demo patients are **made up for the demo** (no model was trained on them). The",
         "held-out people are **real survey participants the evaluated models never saw**.", "",
         "Files: `patients.csv` (inputs and results), `heldout_examples.csv`, `risk_bands.csv`,",
         "`sample_lab_report.pdf`; slides `reports/slides/demo_patients.png` and",
         "`reports/slides/risk_bands_check.png`.", "",
         "## Which patient to use", "",
         "| | Patient | Index on the gauge | Use it to show |", "|---|---|---|---|"]
    for p, r in results:
        L.append(f"| {p['id']} | {p['name']}, {p['age']}{p['sex'][0]}: {p['story']} | "
                 f"{r['cri']:.0f} ({level(r['cri'])}) | {p['use']} |")
    L += ["", "Suggested order for a 5-minute demo: **A** (healthy, nothing scary), **G** (critical: walk",
          "through the summary, then *Show all details*, then drag sugar to 95 in the what-if simulator),",
          "**C** (the old false alarm, now fixed), **E** (known high BP).", "",
          "The gauge level comes from the 0-100 index; the headline follows the highest single result,",
          "so the two can differ (C and D: index Low, headline \"raised\" because high BP is Medium).", ""]

    for p, r in results:
        s = r["summary"]
        step2 = [f"BP {p['sbp']} / {p['dbp']}", f"fasting sugar {p['glucose']}", f"cholesterol {p['chol']}"]
        extras = [x for x in (_opt(p, "waist", "waist", " cm"), _opt(p, "pulse", "pulse", ""),
                              _opt(p, "uric_acid", "uric acid", ""), _opt(p, "bun", "BUN", ""),
                              _opt(p, "triglycerides", "triglycerides", "")) if x]
        opt_text = ("untick *I don't know* and enter " + ", ".join(extras)) if extras \
            else "leave every *I don't know* box ticked"
        smoke = p["smoking"] + (f", {p['cigs']} a day (the slider's starting value)" if p["smoking"] == "Current" else "")
        chips = ", ".join(f"{c['name']} **{_pct_text(c['pct'])}**" for c in s["conditions"])
        L += [f"## {p['id']} · {p['name']}, {p['age']} ({p['sex'].lower()}): {p['story']}", "",
              f"- **Step 1:** age {p['age']}, {p['sex']}, height {p['height']} cm, weight {p['weight']} kg",
              f"- **Step 2:** {', '.join(step2)}; {opt_text}",
              f"- **Step 3:** smoking {smoke}; high BP diagnosed before: {p['bp_before']}; "
              f"BP medicine: {p['bp_meds']}", "",
              f"**You'll see:** {s['headline']}  ",
              f"{chips}; Comorbidity Risk Index **{r['cri']}** ({level(r['cri'])})  ",
              f"Why: {s['reasons_text']}  ",
              "What to do: " + " ".join(f"({i}) {x}" for i, x in enumerate(s["steps"], 1)), "",
              f"**Say:** {p['point']}", ""]

    L += ["## Real people the models never saw", "",
          "Each model's recipe was retrained on the locked 80% training split and scored on the",
          "untouched 20% test split, exactly how the test AUCs in `reports/model_metrics.json` were",
          "measured. The shipped models were refitted on all rows, so they are not used here.", "",
          "### Does a risk level mean what it says?", "",
          "Share of held-out people in each band who really had the condition "
          "(number of people in brackets):", "",
          "| Model | Low (<25%) | Medium (25-50%) | High (50-75%) | Critical (75%+) |", "|---|---|---|---|---|"]
    for model, g in bands.groupby("model", sort=False):
        cells = [f"{r.actual_pct:.0f}% ({r.people})" if r.people else "none" for r in g.itertuples()]
        L.append(f"| {model} | " + " | ".join(cells) + " |")
    L += ["", "False alarms: people **without** the condition whom the model put in High or Critical:", ""]
    for model, (n, total) in alarms.items():
        L.append(f"- {model}: {n} of {total:,} ({n / total * 100:.1f}%)")
    L += ["", f"High BP has the most, because its label is \"ever told by a doctor\": {undiag[0]} of the "
          f"{undiag[1]} flagged people already had a measured BP of 140/90 or more at the survey exam, so",
          "many of them are probably undiagnosed rather than false alarms.", "",
          "Heart is the weakest model (test AUC 0.69): it never reaches Critical and its bands are",
          "a few points off. Say so; it predicts a 10-year future event from a single visit.", "",
          "### A random sample of held-out people", "",
          "Four people with the condition and four without, per model, drawn at random (seed 2026),",
          "not picked by hand, so misses are included. All four models are in `heldout_examples.csv`.", ""]
    for model in ("Diabetes", "Kidney disease"):
        sub = examples[examples.model == model]
        extra = model == "Kidney disease"
        head = "| Age | Sex | BMI | BP | Sugar | Chol | Smoker |" + (" BUN | Uric acid |" if extra else "") + \
               " Really had it | App said |"
        L += [f"**{model}** ({sub.source.iloc[0]})", "", head, "|" + "---|" * (head.count("|") - 1)]
        for r in sub.itertuples():
            vals = [r.age, r.sex, _show(r.bmi), f"{_show(r.systolic)}/{_show(r.diastolic)}", _show(r.glucose),
                    _show(r.cholesterol), r.smoker]
            if extra:
                vals += [_show(r.bun), _show(r.uric_acid)]
            vals += [r.actually_had_it, f"{r.predicted_pct:.0f}% ({r.band})"]
            L.append("| " + " | ".join(str(v) for v in vals) + " |")
        L.append("")
    L += ["A dash means the survey did not measure that value; the model saw a blank.", "",
          "## Sample lab report (for the upload demo)", "",
          "`sample_lab_report.pdf` is a **fictional** report for patient F (Kamala), clearly marked as a",
          "sample. It prints urea instead of BUN, so the app shows its unit conversion",
          "(urea 60 mg/dL -> BUN 28). Reading it needs a Gemini API key in the sidebar and internet access.", "",
          "1. On Step 1, tick the consent box, upload the PDF, press *Read report*.",
          "2. Check the values, press *Use these values*; type height 155 and weight 62, then BP 150 / 92",
          "   (a lab report has no BP), and finish the wizard.",
          "3. The results match patient F above.", ""]
    return "\n".join(L)


def _pct_text(pct):
    if pct is None:
        return "known"
    return "<1%" if pct < 1 else f"{pct:.0f}%"


def _show(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return int(v) if isinstance(v, float) and v.is_integer() else v


# ── Slides and the sample report (rendered with Playwright) ──────────────────
TIER = {"Low": ("#0D9488", "#F0FDFB", "#99F6E4"), "Medium": ("#D97706", "#FFFBEB", "#FCD34D"),
        "High": ("#EA580C", "#FFF7ED", "#FED7AA"), "Critical": ("#DC2626", "#FEF2F2", "#FECACA")}
SLIDE_CSS = """
* { margin: 0; padding: 0; box-sizing: border-box; }
body { width: 1600px; height: 900px; background: #F8FAFC; color: #191919; padding: 40px 56px;
       font-family: Inter, 'Segoe UI', 'Helvetica Neue', Arial, 'Liberation Sans', sans-serif; }
h1 { font-size: 34px; font-weight: 800; letter-spacing: -0.02em; }
.sub { color: #666666; font-size: 18px; margin: 6px 0 24px; }
table { width: 100%; border-collapse: separate; border-spacing: 0 8px; }
th { text-align: left; font-size: 13px; letter-spacing: 0.06em; text-transform: uppercase; color: #666666;
     font-weight: 700; padding: 0 12px 2px; }
td { background: white; padding: 12px; font-size: 17px; vertical-align: middle;
     border-top: 1px solid #E2E8F0; border-bottom: 1px solid #E2E8F0; }
td:first-child { border-left: 1px solid #E2E8F0; border-radius: 10px 0 0 10px; }
td:last-child { border-right: 1px solid #E2E8F0; border-radius: 0 10px 10px 0; }
.chip { display: inline-block; min-width: 64px; text-align: center; padding: 4px 10px; border-radius: 999px;
        border: 1px solid; font-weight: 700; font-size: 17px; }
.who { font-weight: 700; } .story { color: #666666; font-size: 14px; margin-top: 2px; }
.vals { color: #191919; font-size: 14px; line-height: 1.45; }
.note { color: #666666; font-size: 14px; margin-top: 10px; }
"""


def _chip(pct, text=None):
    fg, bg, border = TIER[band_of(pct)]
    return (f"<span class='chip' style='color:{fg};background:{bg};border-color:{border}'>"
            f"{html.escape(text or ('<1%' if pct < 1 else f'{pct:.0f}%'))}</span>")


def patients_slide(results) -> str:
    rows = []
    for p, r in results:
        pc = r["pcts"]
        bmi = p["weight"] / (p["height"] / 100) ** 2
        vals = (f"BP {p['sbp']}/{p['dbp']} · sugar {p['glucose']}<br>BMI {bmi:.0f} · chol {p['chol']}"
                + (" · smoker" if p["smoking"] == "Current" else "")
                + (f"<br>BUN {p['bun']} · uric acid {p['uric_acid']}" if p.get("bun") else ""))
        htn = ("<span class='chip' style='color:#92400E;background:#FFFBEB;border-color:#FCD34D'>known</span>"
               if r["known"] else _chip(pc["Hypertension"]))
        lever = r["levers"][0]["label"] if r["levers"] else "Keep your yearly checkup"
        rows.append(
            f"<tr><td><div class='who'>{p['id']} · {html.escape(p['name'])}, {p['age']}{p['sex'][0]}</div>"
            f"<div class='story'>{html.escape(p['story'])}</div></td><td class='vals'>{vals}</td>"
            f"<td>{_chip(pc['Diabetes'])}</td><td>{_chip(pc['CKD'])}</td><td>{_chip(pc['Heart Disease'])}</td>"
            f"<td>{htn}</td><td>{_chip(r['cri'], format(r['cri'], '.0f'))}</td>"
            f"<td class='vals'>{html.escape(lever)}</td></tr>")
    return (f"<html><head><meta charset='utf-8'><style>{SLIDE_CSS}</style></head><body>"
            "<h1>Seven sample patients and what the app says</h1>"
            "<div class='sub'>Fictional patients typed into the live app; every number computed by the shipped "
            "models</div><table><tr><th>Patient</th><th>Key values</th><th>Diabetes</th><th>Kidney</th>"
            "<th>Heart (10 yrs)</th><th>High BP</th><th>Index (0-100)</th><th>Biggest improvement</th></tr>"
            + "".join(rows) + "</table><div class='note'>Colours use the app's bands: Low under 25, "
            "Medium 25-50, High 50-75, Critical 75 and over. Inputs for each patient: demo/README.md.</div>"
            "</body></html>")


def bands_slide(bands: pd.DataFrame, alarms: dict, undiag: tuple) -> str:
    models = list(dict.fromkeys(bands.model))
    head = "".join(f"<th>{html.escape(m)}</th>" for m in models)
    rows = []
    for b in BANDS:
        fg, bg, border = TIER[b]
        label = {"Low": "under 25%", "Medium": "25-50%", "High": "50-75%", "Critical": "75% and over"}[b]
        cells = []
        for m in models:
            r = bands[(bands.model == m) & (bands.band == b)].iloc[0]
            if not r.people:
                cells.append("<td class='vals' style='color:#999'>nobody placed here</td>")
                continue
            cells.append(f"<td><span style='font-size:26px;font-weight:800;color:{fg}'>{r.actual_pct:.0f}%</span>"
                         f"<div class='story'>of {r.people:,} people · predicted {r.average_predicted_pct:.0f}%"
                         f"</div></td>")
        rows.append(f"<tr><td><span class='chip' style='color:{fg};background:{bg};border-color:{border}'>"
                    f"{b}</span><div class='story'>app said {label}</div></td>{''.join(cells)}</tr>")
    alarm_txt = " · ".join(f"{m}: {n} of {t:,} ({n / t * 100:.1f}%)" for m, (n, t) in alarms.items())
    return (f"<html><head><meta charset='utf-8'><style>{SLIDE_CSS} td {{ padding: 22px 14px; }}</style>"
            "</head><body><h1>When the app says “High”, is it high?</h1>"
            "<div class='sub'>Real people the models never saw (locked 20% test split): share who really had "
            "the condition, by the band the app put them in</div>"
            f"<table><tr><th>Band</th>{head}</tr>{''.join(rows)}</table>"
            f"<div class='note'><strong>False alarms</strong> (people without the condition put in High or "
            f"Critical): {html.escape(alarm_txt)}</div>"
            f"<div class='note'>High BP's label is \u201cever told by a doctor\u201d: {undiag[0]} of its "
            f"{undiag[1]} flagged people already measured 140/90 or more, so many are likely undiagnosed.</div>"
            "<div class='note'>Diabetes, kidney, high BP: NHANES; heart: Framingham (10-year outcome). Models "
            "retrained on the other 80% for this check, as for the reported test AUCs.</div></body></html>")


REPORT_ROWS = [("Glucose, fasting (plasma)", "118", "mg/dL", "70 - 99"),
               ("HbA1c (glycated haemoglobin)", "6.1", "%", "below 5.7"),
               ("Total cholesterol", "220", "mg/dL", "below 200"),
               ("Triglycerides", "170", "mg/dL", "below 150"),
               ("Blood urea", "60", "mg/dL", "15 - 40"),
               ("Serum creatinine", "1.3", "mg/dL", "0.5 - 1.1"),
               ("Uric acid", "7.4", "mg/dL", "2.6 - 6.0")]


def lab_report_html() -> str:
    rows = "".join(f"<tr><td>{a}</td><td><b>{b}</b></td><td>{c}</td><td>{d}</td></tr>" for a, b, c, d in REPORT_ROWS)
    return ("<html><head><meta charset='utf-8'><style>"
            "body{font-family:Arial,'Liberation Sans',sans-serif;color:#222;margin:40px;font-size:13px}"
            ".banner{border:2px dashed #DC2626;color:#DC2626;font-weight:700;text-align:center;padding:8px;"
            "margin-bottom:18px;letter-spacing:.04em}h2{margin:0 0 4px}table{width:100%;border-collapse:collapse;"
            "margin-top:16px}th,td{border-bottom:1px solid #ccc;padding:7px 6px;text-align:left}"
            "th{background:#f1f5f9}.meta td{border:none;padding:2px 6px}.foot{margin-top:28px;color:#666;font-size:11px}"
            "</style></head><body>"
            "<div class='banner'>SAMPLE REPORT FOR A SOFTWARE DEMO · FICTIONAL PATIENT · NOT A MEDICAL RECORD</div>"
            "<h2>Demo Diagnostics (fictional laboratory)</h2><div>Biochemistry report</div>"
            "<table class='meta'><tr><td>Patient: Kamala (sample)</td><td>Age / Sex: 66 Yrs / Female</td></tr>"
            "<tr><td>Sample: venous blood, fasting 10 h</td><td>Report ID: DEMO-F-0001</td></tr></table>"
            f"<table><tr><th>Test</th><th>Result</th><th>Unit</th><th>Reference range</th></tr>{rows}</table>"
            "<div class='foot'>Made by scripts/demo_samples.py for the AarogyaDrishti AI upload demo. "
            "The values match demo patient F in demo/README.md.</div></body></html>")


def render(results, bands, alarms, undiag):
    from playwright.sync_api import sync_playwright
    os.makedirs(SLIDES_DIR, exist_ok=True)
    exe = os.path.join(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", ""), "chromium")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(**({"executable_path": exe} if os.path.exists(exe) else {}))
        page = browser.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=2)
        for name, body in (("demo_patients", patients_slide(results)), ("risk_bands_check", bands_slide(bands, alarms, undiag))):
            page.set_content(body)
            overflow = page.evaluate("document.body.scrollHeight > 900 || document.body.scrollWidth > 1600")
            if overflow:
                raise SystemExit(f"{name}: content does not fit on a 1600 x 900 slide")
            out = os.path.join(SLIDES_DIR, f"{name}.png")
            page.screenshot(path=out)
            print("wrote", os.path.relpath(out, ROOT))
        page.set_content(lab_report_html())
        out = os.path.join(DEMO_DIR, "sample_lab_report.pdf")
        page.pdf(path=out, format="A4")
        print("wrote", os.path.relpath(out, ROOT))
        browser.close()


def main(render_files: bool):
    os.makedirs(DEMO_DIR, exist_ok=True)
    results = [(p, analyse(patient_dict(p))) for p in PATIENTS]
    held = heldout_predictions()
    bands, alarms, examples = risk_bands(held), false_alarms(held), heldout_examples(held)
    undiag = undiagnosed_high_bp(held)
    patient_rows(results).to_csv(os.path.join(DEMO_DIR, "patients.csv"), index=False)
    examples.to_csv(os.path.join(DEMO_DIR, "heldout_examples.csv"), index=False)
    bands.to_csv(os.path.join(DEMO_DIR, "risk_bands.csv"), index=False)
    with open(os.path.join(DEMO_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme(results, bands, alarms, examples, undiag))
    for name in ("patients.csv", "heldout_examples.csv", "risk_bands.csv", "README.md"):
        print("wrote", os.path.join("demo", name))
    if render_files:
        render(results, bands, alarms, undiag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", action="store_true", help="also render the slides and the sample PDF (Playwright)")
    main(ap.parse_args().render)
