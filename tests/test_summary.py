"""
The short patient summary at the top of the results page: right headline for
the risk level, only out-of-range values as reasons, concrete next steps, and
short enough to read in 30 seconds.

Run:  python -m pytest tests/test_summary.py -q
"""
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from src.chaining.cri import compute_cri, get_full_risk_profile  # noqa: E402
from src.explainability.factors import explain  # noqa: E402
from src.explainability.levers import biggest_levers  # noqa: E402
from src.explainability.reference import healthy_reference  # noqa: E402
from src.explainability.summary import build_summary, level  # noqa: E402
from test_accuracy_guards import MODULES, PERSONAS  # noqa: E402

CARD = {"diabetes": "Diabetes", "ckd": "CKD", "heart": "Heart Disease", "hypertension": "Hypertension"}
KEYS = {"Diabetes": "diabetes_risk", "CKD": "ckd_risk", "Heart Disease": "heart_risk",
        "Hypertension": "hypertension_risk"}


def _summary(patient):
    """Build the summary exactly as the dashboard does."""
    known = patient.get("prevalentHyp") == 1.0

    def adjust(prof):
        if not known:
            return prof
        return dict(prof, cri=compute_cri(prof["diabetes_risk"], prof["ckd_risk"], prof["heart_risk"], 1.0))

    prof = get_full_risk_profile(patient)
    ref = healthy_reference(patient)
    rprof = get_full_risk_profile(ref)
    pc = dict(patient, diabetes_risk=prof["diabetes_risk"], ckd_risk=prof["ckd_risk"])
    rc = dict(ref, diabetes_risk=rprof["diabetes_risk"], ckd_risk=rprof["ckd_risk"])
    explanations = {}
    for name, module in MODULES.items():
        md = module._load_model_data()
        X = module.design_matrix(pd.DataFrame([pc]), md["fill_values"], md["features"])
        R = module.design_matrix(pd.DataFrame([rc]), md["fill_values"], md["features"])
        explanations[CARD[name]] = explain(md, X, pc, X_ref=R, reference=rc)
    pcts = {card: round(prof[key] * 100, 1) for card, key in KEYS.items()}
    return build_summary(pcts, patient, explanations, biggest_levers(patient, adjust=adjust),
                         known_hypertension=known)


def _words(s):
    return len((s["headline"] + " " + s["reasons_text"] + " " + " ".join(s["steps"])).split())


def test_level_bands_match_the_cards():
    assert [level(x) for x in (0, 24.9, 25, 49.9, 50, 74.9, 75, 100)] == \
        ["Low", "Low", "Medium", "Medium", "High", "High", "Critical", "Critical"]


@pytest.mark.parametrize("persona", ["healthy_young_woman", "healthy_middle_aged_man"])
def test_healthy_people_get_a_short_reassuring_summary(persona):
    s = _summary(PERSONAS[persona])
    assert s["level"] == "Low"
    assert s["headline"].startswith("All your results are low")
    assert s["reasons"] == [] and "healthy ranges" in s["reasons_text"]
    assert s["steps"] == ["Keep your yearly checkup."]


def test_high_risk_person_is_told_to_see_a_doctor_with_reasons_and_steps():
    s = _summary(PERSONAS["high_risk_smoker"])
    assert s["level"] == "Critical"
    assert s["headline"] == "Your results need a doctor's attention soon."
    assert s["reasons"][0] == "Blood sugar 168 (diabetes range)"
    assert "Smoking" in s["reasons"], "a current smoker must always see smoking as a reason"
    assert s["steps"][0].startswith("See a doctor this month") and "HbA1c" in s["steps"][0]
    assert s["steps"][1].startswith("Bring fasting sugar from 168")


def test_known_high_bp_is_shown_as_known_and_treatment_is_a_step():
    s = _summary(dict(PERSONAS["healthy_middle_aged_man"], prevalentHyp=1.0, BPMeds=1.0))
    assert {"name": "High blood pressure", "pct": None, "level": "Known"} in s["conditions"]
    assert any("blood-pressure treatment" in step for step in s["steps"])


@pytest.mark.parametrize("persona", list(PERSONAS))
def test_summary_is_short(persona):
    s = _summary(PERSONAS[persona])
    assert len(s["reasons"]) <= 3 and len(s["steps"]) <= 3
    assert _words(s) <= 70, f"{persona}: summary has {_words(s)} words"
