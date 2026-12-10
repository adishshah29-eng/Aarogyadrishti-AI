"""
"What would lower your risk most": re-score the patient with one modifiable
number moved to a healthier target and rank the changes by their effect.

These are model predictions for a person with those numbers. They are
associations learned from survey data, not a promise that changing one value
will change a person's risk by exactly that much.
"""
from src.chaining.cri import get_full_risk_profile

DISEASES = ('diabetes_risk', 'ckd_risk', 'heart_risk', 'hypertension_risk')


def scenarios(p: dict) -> list:
    """(id, label, modified patient) for each lever that applies to this patient."""
    out = []
    bmi = p.get('bmi')
    if bmi is not None and bmi >= 25:
        new_bmi = max(24.9, bmi * 0.9)
        q = dict(p, bmi=new_bmi)
        if p.get('waist_circumference') is not None:
            q['waist_circumference'] = p['waist_circumference'] * new_bmi / bmi
        h = p.get('height')
        if h:
            old_kg, new_kg = bmi * (h / 100) ** 2, new_bmi * (h / 100) ** 2
            label = f"Lose {old_kg - new_kg:.0f} kg (to about {new_kg:.0f} kg)"
        else:
            label = f"Bring BMI from {bmi:.1f} to {new_bmi:.1f}"
        out.append(('weight', label, q))
    g = p.get('glucose')
    if g is not None and g >= 100:
        out.append(('glucose', f"Bring fasting sugar from {g:.0f} to 95 mg/dL", dict(p, glucose=95.0)))
    s, d = p.get('systolic_bp'), p.get('diastolic_bp')
    if s is not None and d is not None and (s >= 120 or d >= 80):
        ns, nd = min(s, 118.0), min(d, 78.0)
        out.append(('blood_pressure', f"Bring blood pressure from {s:.0f}/{d:.0f} to {ns:.0f}/{nd:.0f}",
                    dict(p, systolic_bp=ns, diastolic_bp=nd)))
    c = p.get('cholesterol')
    if c is not None and c >= 200:
        out.append(('cholesterol', f"Bring cholesterol from {c:.0f} to 190 mg/dL", dict(p, cholesterol=190.0)))
    t = p.get('triglycerides')
    if t is not None and t >= 150:
        out.append(('triglycerides', f"Bring triglycerides from {t:.0f} to 140 mg/dL",
                    dict(p, triglycerides=140.0)))
    if p.get('smoking') == 1.0:
        out.append(('smoking', "Quit smoking", dict(p, smoking=0.0, cigs_per_day=0.0, cigsPerDay=0.0)))
    return out


def biggest_levers(p: dict, adjust=None, top_k: int = 3, min_drop_points: float = 0.5) -> list:
    """Rank levers by how much they lower the Comorbidity Risk Index.
    `adjust(profile) -> profile` lets the caller apply the same post-processing
    the dashboard applies (e.g. a known high-BP diagnosis)."""
    adjust = adjust or (lambda prof: prof)
    base = adjust(get_full_risk_profile(p))
    results = []
    for lever_id, label, q in scenarios(p):
        prof = adjust(get_full_risk_profile(q))
        drop = (base['cri'] - prof['cri']) * 100
        if drop < min_drop_points:
            continue
        results.append({
            'id': lever_id, 'label': label, 'cri_drop': drop,
            'disease_drops': {k: (base[k] - prof[k]) * 100 for k in DISEASES},
            'new_profile': prof,
        })
    results.sort(key=lambda r: r['cri_drop'], reverse=True)
    return results[:top_k]
