"""
The short patient summary shown at the top of the results page.

Five lines a person in a hurry can read in 30 seconds: a headline, the four
results, the main reasons, and what to do next. It is built by fixed rules from
numbers the page already computes (risk levels, guideline ranges, the
explanation factors and the "what would lower your risk most" levers), so the
wording is the same every time and never says anything the numbers don't.
"""
from src.explainability.factors import CHANGEABLE_FACTORS, outside_healthy_range

LEVELS = ('Low', 'Medium', 'High', 'Critical')

# plain names, in the order the cards use
PLAIN_NAMES = {
    'Diabetes': 'Diabetes',
    'CKD': 'Kidney disease',
    'Heart Disease': 'Heart disease (10 yrs)',
    'Hypertension': 'High blood pressure',
}

HEADLINES = {
    'Critical': "Your results need a doctor's attention soon.",
    'High': "Some results are high. Please see a doctor in the next few weeks.",
    'Medium': "Some results are raised. A few changes now can bring them down.",
    'Low': "All your results are low. Keep up your routine checkups.",
}
VISITS = {
    'Critical': "See a doctor this month",
    'High': "See a doctor in the next few weeks",
    'Medium': "Mention these results at your next checkup",
    'Low': "Keep your yearly checkup",
}

# tie-break order when two reasons carry the same weight
REASON_ORDER = ['glucose', 'blood_pressure', 'smoking', 'weight', 'waist', 'cholesterol',
                'triglycerides', 'uric_acid', 'bun', 'pulse']


def level(pct: float) -> str:
    """Same 25 / 50 / 75 bands as the cards."""
    return 'Low' if pct < 25 else 'Medium' if pct < 50 else 'High' if pct < 75 else 'Critical'


def short_reason(factor: str, p: dict) -> str:
    """'Blood sugar 168 (diabetes range)' — only called for values outside the healthy range."""
    male = p.get('sex') == 1.0
    if factor == 'glucose':
        return f"Blood sugar {p['glucose']:.0f} ({'diabetes' if p['glucose'] >= 126 else 'prediabetes'} range)"
    if factor == 'blood_pressure':
        s, d = p['systolic_bp'], p['diastolic_bp']
        return f"Blood pressure {s:.0f}/{d:.0f} ({'high' if s >= 140 or d >= 90 else 'raised'})"
    if factor == 'weight':
        return f"Weight: BMI {p['bmi']:.0f} ({'obese' if p['bmi'] >= 30 else 'overweight'})"
    if factor == 'waist':
        return f"Waist {p['waist_circumference']:.0f} cm (above {90 if male else 80})"
    if factor == 'cholesterol':
        return f"Cholesterol {p['cholesterol']:.0f} ({'high' if p['cholesterol'] >= 240 else 'borderline'})"
    if factor == 'triglycerides':
        return f"Triglycerides {p['triglycerides']:.0f} ({'high' if p['triglycerides'] >= 200 else 'borderline'})"
    if factor == 'smoking':
        return "Smoking"
    if factor == 'uric_acid':
        return f"Uric acid {p['uric_acid']:.1f} (high)"
    if factor == 'bun':
        return f"BUN {p['bun']:.0f} (high)"
    if factor == 'pulse':
        return f"Resting pulse {p['resting_pulse']:.0f} (high)"
    return factor


def top_reasons(patient: dict, explanations: dict, k: int = 3) -> list:
    """Values outside their healthy range, ranked by how much they raise the four results together."""
    weight = {}
    for expl in (explanations or {}).values():
        for factor, pts in expl.get('factors', {}).items():
            weight[factor] = weight.get(factor, 0.0) + max(pts, 0.0)
    flagged = [f for f in REASON_ORDER if f in CHANGEABLE_FACTORS and outside_healthy_range(f, patient)]
    flagged.sort(key=lambda f: (-round(weight.get(f, 0.0), 6), REASON_ORDER.index(f)))
    top = flagged[:k]
    # every guideline flags current smoking, so a smoker always sees it even if other values weigh more
    if 'smoking' in flagged and 'smoking' not in top:
        top = top[:k - 1] + ['smoking']
    return [short_reason(f, patient) for f in top]


def tests_to_ask_for(patient: dict, pcts: dict) -> list:
    tests = []
    if patient.get('glucose', 0) >= 100:
        tests.append("an HbA1c test")
    if pcts.get('CKD', 0) >= 25 or (patient.get('bun') or 0) > 20:
        tests.append("a kidney function test")
    if (patient.get('cholesterol') or 0) >= 200 or (patient.get('triglycerides') or 0) >= 150:
        tests.append("a cholesterol test")
    return tests[:2]


def build_summary(pcts: dict, patient: dict, explanations: dict, levers: list,
                  known_hypertension: bool = False) -> dict:
    """pcts: {'Diabetes': 97.5, 'CKD': ..., 'Heart Disease': ..., 'Hypertension': ...} in percent."""
    scored = {n: v for n, v in pcts.items() if not (n == 'Hypertension' and known_hypertension)}
    worst = max((level(v) for v in scored.values()), key=LEVELS.index, default='Low')

    headline = HEADLINES[worst]
    if known_hypertension and worst == 'Low':
        headline = "Your other results are low. Keep following your blood-pressure treatment."

    conditions = [{'name': PLAIN_NAMES.get(n, n), 'pct': v, 'level': level(v)}
                  for n, v in sorted(scored.items(), key=lambda kv: -kv[1])]
    if known_hypertension:
        conditions.append({'name': PLAIN_NAMES['Hypertension'], 'pct': None, 'level': 'Known'})

    tests = tests_to_ask_for(patient, pcts)
    visit = VISITS[worst] + (f" and ask for {' and '.join(tests)}." if tests else ".")
    steps = [visit]
    if known_hypertension:
        steps.append("Keep taking your blood-pressure treatment as your doctor advised.")
    for i, lv in enumerate(levers or []):
        if len(steps) >= 3:
            break
        steps.append(lv['label'] + (" — your biggest improvement." if i == 0 else "."))

    reasons = top_reasons(patient, explanations)
    return {
        'level': worst,
        'headline': headline,
        'conditions': conditions,
        'reasons': reasons,
        'reasons_text': " · ".join(reasons) if reasons else "Your values are in healthy ranges.",
        'steps': steps,
    }
