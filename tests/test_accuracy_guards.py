"""
Guards for the accuracy fixes, so they cannot silently regress:

  * calibration: predicted rates match real rates (no SMOTE inflation),
    and every model beats the "predict the average for everyone" baseline;
  * no step in diabetes risk at the old imputed glucose value (101 mg/dL);
  * leak-free chaining: upstream scores are cross-fitted for people the
    upstream model was trained on;
  * explanations: factors add up to the shown risk, use real inputs only,
    never blame a field the patient skipped, and never call an unhealthy
    value (high cholesterol, smoking, ...) protective;
  * explanations against a healthy person of the same age and sex add up to
    the gap between the two, give age and sex exactly zero, and sort every
    factor into can change / other results / can't change;
  * established risk factors never lower a model's risk when they rise;
  * demo personas: healthy people get low numbers, high-risk people high ones.

Run:  python -m pytest tests/test_accuracy_guards.py -q
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.chaining.cri import get_full_risk_profile  # noqa: E402
from src.explainability.factors import FACTOR_LABELS, explain, outside_healthy_range  # noqa: E402
from src.explainability.factors import CHANGEABLE_FACTORS, FIXED_FACTORS, LINKED_FACTORS  # noqa: E402
from src.explainability.generator import InsightGenerator  # noqa: E402
from src.explainability.levers import biggest_levers  # noqa: E402
from src.explainability.reference import healthy_reference  # noqa: E402
from src.models import ckd_model, diabetes_model, heart_model, hypertension_model  # noqa: E402
from src.models.upstream import add_upstream_risks  # noqa: E402

MODULES = {"diabetes": diabetes_model, "ckd": ckd_model, "heart": heart_model,
           "hypertension": hypertension_model}


def _encoded(age, sex, height, weight, sbp, dbp, glucose, chol, smoker=False, cigs=0.0, **optional):
    """Same encoding the dashboard's encode_inputs() produces."""
    d = {"age": float(age), "sex": 1.0 if sex == "Male" else 0.0, "bmi": weight / (height / 100) ** 2,
         "systolic_bp": float(sbp), "diastolic_bp": float(dbp), "glucose": float(glucose),
         "cholesterol": float(chol), "smoking": 1.0 if smoker else 0.0, "height": float(height),
         "cigs_per_day": float(cigs), "cigsPerDay": float(cigs), "BPMeds": 0.0}
    if "resting_pulse" in optional:
        d["heartRate"] = optional["resting_pulse"]
    d.update(optional)
    return d


PERSONAS = {
    "healthy_young_woman": _encoded(25, "Female", 162, 55, 112, 72, 85, 165, prevalentHyp=0.0),
    "healthy_middle_aged_man": _encoded(45, "Male", 175, 70, 118, 76, 92, 180,
                                        waist_circumference=84.0, resting_pulse=68.0, prevalentHyp=0.0),
    "prediabetic_overweight": _encoded(50, "Male", 170, 82, 132, 84, 112, 215,
                                       waist_circumference=98.0, triglycerides=180.0, prevalentHyp=0.0),
    "high_risk_smoker": _encoded(62, "Male", 168, 92, 158, 96, 168, 250, smoker=True, cigs=15.0,
                                 waist_circumference=108.0, triglycerides=260.0, uric_acid=7.8,
                                 resting_pulse=86.0, prevalentHyp=0.0),
}


# ── Calibration ────────────────────────────────────────────────────────────────
def _metrics():
    with open(os.path.join(ROOT, "reports", "model_metrics.json")) as f:
        return json.load(f)


@pytest.mark.parametrize("name,variant", [("diabetes", "checkup_safe"), ("ckd", "checkup_safe"),
                                          ("heart", "chained"), ("hypertension", "chained")])
def test_held_out_predictions_are_calibrated_and_beat_baseline(name, variant):
    test = _metrics()[name][variant]["test"]
    assert abs(test["mean_predicted"] - test["prevalence"]) < 0.03, test
    assert test["brier"] < test["brier_baseline"], f"{name} Brier no better than predicting the average"
    assert 0.7 < test["calibration_slope"] < 1.4, test


@pytest.mark.parametrize("name", ["diabetes", "ckd"])
def test_upstream_mean_prediction_matches_real_rate(name):
    module = MODULES[name]
    df = module.load_training_frame()
    p = module.predict_frame(module._load_model_data(), df)
    assert abs(p.mean() - df[module.TARGET].mean()) < 0.03


# ── The old imputed-glucose step ───────────────────────────────────────────────
def test_no_step_in_diabetes_risk_at_old_imputed_glucose():
    base = dict(age=50, sex=1.0, bmi=28, systolic_bp=125, diastolic_bp=80, cholesterol=190, smoking=0.0)
    risks = {g: diabetes_model.predict_risk({**base, "glucose": g}) for g in (99, 100, 101, 102)}
    assert risks[101] - risks[100] < 0.03, risks
    assert risks[102] - risks[99] < 0.05, risks


def test_predict_risk_refuses_multiple_rows():
    two = pd.DataFrame([PERSONAS["healthy_young_woman"], PERSONAS["high_risk_smoker"]])
    with pytest.raises(ValueError):
        diabetes_model.predict_risk(two)


# ── Leak-free chaining ─────────────────────────────────────────────────────────
def test_upstream_scores_are_cross_fitted_for_training_people():
    train = diabetes_model.load_training_frame().sample(300, random_state=0)
    shipped = add_upstream_risks(train)["diabetes_risk"].to_numpy()
    crossfit = add_upstream_risks(train, crossfit=True)["diabetes_risk"].to_numpy()
    assert not np.allclose(shipped, crossfit), "cross-fitting did not change in-sample scores"


# ── Explanations ───────────────────────────────────────────────────────────────
@pytest.mark.parametrize("persona", list(PERSONAS))
def test_explanations_add_up_and_use_real_inputs(persona):
    patient = PERSONAS[persona]
    profile = get_full_risk_profile(patient)
    chained = dict(patient, diabetes_risk=profile["diabetes_risk"], ckd_risk=profile["ckd_risk"])
    for name, module in MODULES.items():
        md = module._load_model_data()
        X = module.design_matrix(pd.DataFrame([chained]), md["fill_values"], md["features"])
        expl = explain(md, X, chained)
        risk_key = {"heart": "heart_risk", "hypertension": "hypertension_risk",
                    "diabetes": "diabetes_risk", "ckd": "ckd_risk"}[name]
        assert abs(expl["risk"] - profile[risk_key]) < 1e-6, f"{name}: explained risk differs from shown risk"
        total = sum(expl["factors"].values())
        assert abs(total - (expl["risk"] - expl["average"]) * 100) < 0.05, f"{name}: factors don't add up"
        assert set(expl["factors"]) <= set(FACTOR_LABELS), f"{name}: unknown factor {set(expl['factors'])}"
        shown = {r["label"] for r in expl["raising"] + expl["lowering"]}
        assert not shown & set(expl["not_provided"]), f"{name}: skipped field shown as a reason"
        protective = [r["label"] for r in expl["lowering"] if outside_healthy_range(r["factor"], chained)]
        assert not protective, f"{name}: unhealthy value shown as keeping risk down: {protective}"


# Raising any of these (others fixed) must never lower a model's risk. Left free, the models learned
# survey artifacts: treated patients have lower cholesterol/BP, and many quit smoking after diagnosis.
# Blood pressure moves as a reading (both numbers): raising only the lower number at a fixed upper
# number narrows the pulse pressure, which is itself a legitimate risk marker.
RISK_FACTOR_STEPS = {
    "cholesterol": ({"cholesterol": 180.0}, {"cholesterol": 280.0}),
    "blood_pressure": ({"systolic_bp": 115.0, "diastolic_bp": 74.0}, {"systolic_bp": 165.0, "diastolic_bp": 100.0}),
    "systolic_bp": ({"systolic_bp": 115.0}, {"systolic_bp": 165.0}),
    "glucose": ({"glucose": 90.0}, {"glucose": 160.0}),
    "smoking": ({"smoking": 0.0, "cigs_per_day": 0.0, "cigsPerDay": 0.0},
                {"smoking": 1.0, "cigs_per_day": 15.0, "cigsPerDay": 15.0}),
    "bmi": ({"bmi": 22.0}, {"bmi": 34.0}),
}


@pytest.mark.parametrize("persona", list(PERSONAS))
@pytest.mark.parametrize("factor", list(RISK_FACTOR_STEPS))
def test_risk_factors_never_lower_risk(persona, factor):
    lo, hi = RISK_FACTOR_STEPS[factor]
    low = get_full_risk_profile(dict(PERSONAS[persona], **lo))
    high = get_full_risk_profile(dict(PERSONAS[persona], **hi))
    for key in ("diabetes_risk", "ckd_risk", "heart_risk", "hypertension_risk"):
        assert high[key] >= low[key] - 1e-9, f"{persona}: raising {factor} lowered {key} ({low[key]:.4f} -> {high[key]:.4f})"


RISK_KEYS = {"diabetes": "diabetes_risk", "ckd": "ckd_risk", "heart": "heart_risk",
             "hypertension": "hypertension_risk"}


def _reference_explanations(patient):
    """{model: (explanation vs a healthy same-age, same-sex person, patient profile, reference profile)}"""
    prof = get_full_risk_profile(patient)
    ref = healthy_reference(patient)
    rprof = get_full_risk_profile(ref)
    pc = dict(patient, diabetes_risk=prof["diabetes_risk"], ckd_risk=prof["ckd_risk"])
    rc = dict(ref, diabetes_risk=rprof["diabetes_risk"], ckd_risk=rprof["ckd_risk"])
    out = {}
    for name, module in MODULES.items():
        md = module._load_model_data()
        X = module.design_matrix(pd.DataFrame([pc]), md["fill_values"], md["features"])
        R = module.design_matrix(pd.DataFrame([rc]), md["fill_values"], md["features"])
        out[name] = (explain(md, X, pc, X_ref=R, reference=rc), prof, rprof, pc)
    return out


@pytest.mark.parametrize("persona", list(PERSONAS))
def test_reference_explanations_add_up_and_ignore_age_and_sex(persona):
    for name, (expl, prof, rprof, pc) in _reference_explanations(PERSONAS[persona]).items():
        key = RISK_KEYS[name]
        assert abs(expl["risk"] - prof[key]) < 1e-6, f"{name}: explained risk differs from shown risk"
        assert abs(expl["reference_risk"] - rprof[key]) < 1e-6, f"{name}: wrong reference risk"
        gap = (expl["risk"] - expl["reference_risk"]) * 100
        assert abs(sum(expl["factors"].values()) - gap) < 0.05, f"{name}: factors don't add up to the gap"
        assert abs(expl["factors"].get("age", 0.0)) < 1e-6, f"{name}: age credited against a same-age reference"
        assert abs(expl["factors"].get("sex", 0.0)) < 1e-6, f"{name}: sex credited against a same-sex reference"
        g = expl["groups"]
        assert all(r["factor"] in CHANGEABLE_FACTORS for r in g["change"] + g["helping"]), name
        assert all(r["factor"] in LINKED_FACTORS for r in g["linked"]), name
        assert all(r["factor"] in FIXED_FACTORS for r in g["fixed"]), name
        assert all(r["points"] > 0 for r in g["change"]) and all(r["points"] < 0 for r in g["helping"]), name
        assert not [r for r in g["helping"] if outside_healthy_range(r["factor"], pc)], name


def test_healthy_reference_keeps_who_you_are_and_what_you_skipped():
    p = PERSONAS["healthy_middle_aged_man"]          # waist given; triglycerides and uric acid skipped
    ref = healthy_reference(p)
    assert (ref["age"], ref["sex"], ref["height"]) == (p["age"], p["sex"], p["height"])
    assert ref["glucose"] == 90.0 and ref["waist_circumference"] == 80.0 and ref["smoking"] == 0.0
    assert "triglycerides" not in ref and "uric_acid" not in ref


def test_the_healthy_reference_explains_to_nothing():
    ref = healthy_reference(PERSONAS["high_risk_smoker"])
    for name, (expl, *_rest) in _reference_explanations(ref).items():
        assert all(abs(v) < 1e-6 for v in expl["factors"].values()), (name, expl["factors"])


def test_high_risk_card_leads_with_what_can_change():
    expl = _reference_explanations(PERSONAS["high_risk_smoker"])
    assert expl["diabetes"][0]["groups"]["change"][0]["factor"] == "glucose"
    assert {"smoking", "cholesterol"} <= {r["factor"] for r in expl["heart"][0]["groups"]["change"]}
    html = InsightGenerator().render(expl["diabetes"][0], reference_label="a healthy 62-year-old man")
    assert "What you can change" in html and "What you can't change" in html
    assert "A healthy 62-year-old man" in html


# ── Demo personas ──────────────────────────────────────────────────────────────
def test_healthy_people_get_low_numbers():
    for persona in ("healthy_young_woman", "healthy_middle_aged_man"):
        prof = get_full_risk_profile(PERSONAS[persona])
        assert prof["diabetes_risk"] < 0.10, (persona, prof)
        assert prof["ckd_risk"] < 0.15, (persona, prof)
        assert prof["heart_risk"] < 0.15, (persona, prof)
        assert prof["hypertension_risk"] < 0.25, (persona, prof)
        assert prof["cri"] < 0.20, (persona, prof)
    assert biggest_levers(PERSONAS["healthy_young_woman"]) == []


def test_risk_rises_with_the_persona_profile():
    order = ["healthy_young_woman", "healthy_middle_aged_man", "prediabetic_overweight", "high_risk_smoker"]
    cri = [get_full_risk_profile(PERSONAS[p])["cri"] for p in order]
    assert cri == sorted(cri), dict(zip(order, cri))


def test_high_risk_person_gets_high_numbers_and_levers():
    prof = get_full_risk_profile(PERSONAS["high_risk_smoker"])
    assert prof["diabetes_risk"] > 0.5, prof
    assert prof["hypertension_risk"] > 0.5, prof
    levers = biggest_levers(PERSONAS["high_risk_smoker"])
    assert levers and all(lv["cri_drop"] > 0 for lv in levers)
