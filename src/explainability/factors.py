"""
Patient-facing explanations built on SHAP.

What this adds on top of raw SHAP values:

1. **Real inputs, not model internals.** Engineered features are folded back
   into the inputs they are made from (pulse pressure -> blood pressure,
   age x glucose -> half to age and half to blood sugar, ...), so a patient
   never sees "Lipid Interaction" as a reason.
2. **Percentage points.** SHAP values for XGBoost are in log-odds. They are
   rescaled so the factors add up to (final risk - average risk), in the same
   calibrated percentage the card shows.
3. **Skipped fields are flagged, not blamed.** Inputs the patient left blank
   are listed as "not provided" instead of being shown as drivers.
4. **Clinical context.** Each factor carries the guideline range its value
   falls in (ADA glucose, ACC/AHA 2017 BP, WHO BMI, NCEP lipids, IDF South
   Asian waist).
5. **No "protective" unhealthy values.** A value outside its healthy range is
   never listed as keeping a risk down. If it happens to pull one estimate
   below average, it is listed separately as "outside the healthy range" so
   the patient is not told that, say, high cholesterol is good for them.
"""
import functools

import numpy as np
import pandas as pd
import shap

from src.models.common import apply_platt

# factor id -> label shown to the patient
FACTOR_LABELS = {
    'age': 'Age', 'sex': 'Sex', 'weight': 'Weight (BMI)', 'waist': 'Waist size',
    'blood_pressure': 'Blood pressure', 'glucose': 'Fasting blood sugar',
    'cholesterol': 'Total cholesterol', 'triglycerides': 'Triglycerides',
    'smoking': 'Smoking', 'pulse': 'Resting pulse', 'uric_acid': 'Uric acid',
    'bun': 'BUN (kidney blood test)', 'bp_history': 'Past high-BP diagnosis',
    'bp_meds': 'BP medication', 'diabetes_risk': 'Diabetes likelihood',
    'ckd_risk': 'Kidney (CKD) likelihood',
}

# model feature -> [(factor id, share of that feature's contribution)]
FEATURE_TO_FACTORS = {
    'age': [('age', 1.0)], 'sex': [('sex', 1.0)],
    'bmi': [('weight', 1.0)], 'waist_circumference': [('waist', 1.0)],
    'systolic_bp': [('blood_pressure', 1.0)], 'diastolic_bp': [('blood_pressure', 1.0)],
    'pulse_pressure': [('blood_pressure', 1.0)], 'mean_arterial_pressure': [('blood_pressure', 1.0)],
    'glucose': [('glucose', 1.0)],
    'age_glucose_interaction': [('age', 0.5), ('glucose', 0.5)],
    'cholesterol': [('cholesterol', 1.0)], 'triglycerides': [('triglycerides', 1.0)],
    'lipid_interaction': [('cholesterol', 0.5), ('triglycerides', 0.5)],
    'smoking': [('smoking', 1.0)], 'cigs_per_day': [('smoking', 1.0)], 'cigsPerDay': [('smoking', 1.0)],
    'resting_pulse': [('pulse', 1.0)], 'heartRate': [('pulse', 1.0)],
    'uric_acid': [('uric_acid', 1.0)], 'uric_acid_sex_norm': [('uric_acid', 1.0)],
    'bun': [('bun', 1.0)],
    'bmi_age_interaction': [('weight', 0.5), ('age', 0.5)],
    'prevalentHyp': [('bp_history', 1.0)], 'BPMeds': [('bp_meds', 1.0)],
    'diabetes_risk': [('diabetes_risk', 1.0)], 'ckd_risk': [('ckd_risk', 1.0)],
    'comorbidity_risk_interaction': [('diabetes_risk', 0.5), ('ckd_risk', 0.5)],
}

# factor id -> wizard input that must be present for the factor to count as "provided"
OPTIONAL_INPUT_OF = {
    'waist': 'waist_circumference', 'pulse': 'resting_pulse', 'uric_acid': 'uric_acid',
    'bun': 'bun', 'triglycerides': 'triglycerides', 'bp_history': 'prevalentHyp',
}


@functools.lru_cache(maxsize=8)
def _explainer(model):
    return shap.TreeExplainer(model)


def feature_points(model_data: dict, X_row: pd.DataFrame):
    """Per-feature contributions in percentage points of calibrated risk.
    Returns (points_by_feature, risk, average_risk)."""
    explainer = _explainer(model_data['model'])
    sv = np.asarray(explainer.shap_values(X_row), dtype=float).reshape(-1)
    base = float(np.ravel(explainer.expected_value)[0])
    total = float(sv.sum())
    cal = model_data['calibrator']
    risk = float(apply_platt(cal, base + total))
    avg = float(apply_platt(cal, base))
    scale = (risk - avg) / total if abs(total) > 1e-12 else 0.0
    points = {f: float(v) * scale * 100.0 for f, v in zip(X_row.columns, sv)}
    return points, risk, avg


def factor_points(points_by_feature: dict) -> dict:
    out = {}
    for feat, pts in points_by_feature.items():
        for factor, share in FEATURE_TO_FACTORS.get(feat, [(feat, 1.0)]):
            out[factor] = out.get(factor, 0.0) + pts * share
    return out


def not_provided(patient: dict) -> set:
    missing = set()
    for factor, key in OPTIONAL_INPUT_OF.items():
        value = patient.get(key)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            missing.add(factor)
    return missing


# ── Clinical reference ranges ──────────────────────────────────────────────────
def _band(value, cuts):
    for limit, text in cuts:
        if value < limit:
            return text
    return cuts[-1][1]


def reference_note(factor: str, p: dict) -> str:
    """One short sentence placing the patient's value in its guideline range."""
    male = p.get('sex') == 1.0
    try:
        if factor == 'glucose':
            g = p['glucose']
            band = ('normal (below 100)' if g < 100 else
                    'the prediabetes range (100–125, ADA)' if g < 126 else
                    'the diabetes range (126 or higher, ADA)')
            return f"{g:.0f} mg/dL is in {band}."
        if factor == 'blood_pressure':
            s, d = p['systolic_bp'], p['diastolic_bp']
            if s >= 140 or d >= 90:
                band = 'stage 2 high blood pressure (140/90 or higher)'
            elif s >= 130 or d >= 80:
                band = 'stage 1 high blood pressure (130–139 / 80–89)'
            elif s >= 120:
                band = 'elevated (120–129 / below 80)'
            else:
                band = 'normal (below 120/80)'
            return f"{s:.0f}/{d:.0f} mmHg is {band}, per ACC/AHA 2017."
        if factor == 'weight':
            b = p['bmi']
            band = _band(b, [(18.5, 'underweight'), (25, 'healthy (18.5–24.9)'),
                             (30, 'overweight (25–29.9)'), (1e9, 'obese (30 or higher)')])
            return f"BMI {b:.1f} is {band} by WHO categories; risk in South Asian adults rises from 23."
        if factor == 'cholesterol':
            c = p['cholesterol']
            band = _band(c, [(200, 'desirable (below 200)'), (240, 'borderline high (200–239)'),
                             (1e9, 'high (240 or higher)')])
            return f"{c:.0f} mg/dL is {band}."
        if factor == 'triglycerides':
            t = p['triglycerides']
            band = _band(t, [(150, 'normal (below 150)'), (200, 'borderline high (150–199)'),
                             (500, 'high (200–499)'), (1e9, 'very high (500 or higher)')])
            return f"{t:.0f} mg/dL is {band}."
        if factor == 'waist':
            w, limit = p['waist_circumference'], (90 if male else 80)
            where = 'above' if w >= limit else 'below'
            return f"{w:.0f} cm is {where} the {limit} cm limit for South Asian {'men' if male else 'women'} (IDF)."
        if factor == 'uric_acid':
            u, limit = p['uric_acid'], (7.2 if male else 6.0)
            where = 'above' if u > limit else 'within'
            return f"{u:.1f} mg/dL is {where} the usual upper limit ({limit} for {'men' if male else 'women'})."
        if factor == 'bun':
            b = p['bun']
            band = 'below' if b < 7 else ('within' if b <= 20 else 'above')
            return f"{b:.0f} mg/dL is {band} the usual 7–20 range."
        if factor == 'pulse':
            r = p['resting_pulse']
            band = 'below' if r < 60 else ('within' if r <= 100 else 'above')
            return f"{r:.0f} bpm is {band} the usual 60–100 range."
        if factor == 'smoking':
            return "Current smoker." if p.get('smoking') == 1.0 else "Not a current smoker."
        if factor == 'age':
            return f"Age {p['age']:.0f}."
        if factor in ('diabetes_risk', 'ckd_risk'):
            return f"Estimated at {p[factor] * 100:.0f}% by the {'diabetes' if factor == 'diabetes_risk' else 'kidney'} model."
        if factor == 'bp_history':
            return "Diagnosed before." if p.get('prevalentHyp') == 1.0 else "Not diagnosed before."
        if factor == 'bp_meds':
            return "Taking BP medication." if p.get('BPMeds') == 1.0 else "Not on BP medication."
    except (KeyError, TypeError):
        return ""
    return ""


# factors with a guideline range (outside_healthy_range can say whether the value is in it)
RANGED_FACTORS = {'glucose', 'blood_pressure', 'weight', 'cholesterol', 'triglycerides', 'waist',
                  'uric_acid', 'bun', 'pulse'}


def outside_healthy_range(factor: str, p: dict) -> bool:
    """True when the patient's value is above the guideline range used in reference_note."""
    male = p.get('sex') == 1.0
    try:
        checks = {
            'glucose': lambda: p['glucose'] >= 100,
            'blood_pressure': lambda: p['systolic_bp'] >= 130 or p['diastolic_bp'] >= 80,
            'weight': lambda: p['bmi'] >= 25,
            'cholesterol': lambda: p['cholesterol'] >= 200,
            'triglycerides': lambda: p['triglycerides'] >= 150,
            'waist': lambda: p['waist_circumference'] >= (90 if male else 80),
            'uric_acid': lambda: p['uric_acid'] > (7.2 if male else 6.0),
            'bun': lambda: p['bun'] > 20,
            'pulse': lambda: p['resting_pulse'] > 100,
            'smoking': lambda: p.get('smoking') == 1.0,
        }
        return bool(checks[factor]()) if factor in checks else False
    except (KeyError, TypeError):
        return False


def explain(model_data: dict, X_row: pd.DataFrame, patient: dict, top_k: int = 4) -> dict:
    """Everything the dashboard needs to explain one model's prediction."""
    points, risk, avg = feature_points(model_data, X_row)
    factors = factor_points(points)
    skipped = not_provided(patient)
    shown = {f: v for f, v in factors.items() if f not in skipped}
    ranked = sorted(shown.items(), key=lambda kv: abs(kv[1]), reverse=True)

    def rows(items):
        return [{'factor': f, 'label': FACTOR_LABELS.get(f, f.replace('_', ' ').title()),
                 'points': v, 'note': reference_note(f, patient),
                 'in_healthy_range': f in RANGED_FACTORS and not outside_healthy_range(f, patient)}
                for f, v in items]

    below = [kv for kv in ranked if kv[1] <= -0.5]
    return {
        'risk': risk,
        'average': avg,
        'raising': rows([kv for kv in ranked if kv[1] >= 0.5][:top_k]),
        'lowering': rows([kv for kv in below if not outside_healthy_range(kv[0], patient)][:top_k]),
        # unhealthy values that still pulled this estimate down: shown with a caveat, never as protective
        'out_of_range': rows([kv for kv in below if outside_healthy_range(kv[0], patient)][:top_k]),
        'not_provided': sorted(FACTOR_LABELS[f] for f in skipped if f in factors),
        'factors': factors,
    }
