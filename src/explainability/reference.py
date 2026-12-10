"""
The healthy comparison person used to explain a patient's results.

Explanations answer "why am I higher than a healthy person like me?" instead of
"why am I different from the average adult in a US survey?". The reference has
the patient's own age, sex and height, so age and sex contribute exactly zero
and every point of difference comes from something else. Every value that can
change is set to a guideline-normal value (ADA glucose, ACC/AHA 2017 BP, WHO
Asian BMI, NCEP cholesterol and triglycerides, IDF South Asian waist).

Optional values the patient did not give stay missing in the reference too, so
a skipped field contributes zero instead of being blamed.
"""
import math

# value used for the reference when the patient's value is known
HEALTHY_VALUES = {
    'glucose': 90.0, 'systolic_bp': 115.0, 'diastolic_bp': 75.0, 'bmi': 22.0,
    'cholesterol': 180.0, 'smoking': 0.0, 'cigs_per_day': 0.0, 'cigsPerDay': 0.0,
    'triglycerides': 120.0, 'bun': 14.0, 'resting_pulse': 70.0, 'heartRate': 70.0,
    'prevalentHyp': 0.0, 'BPMeds': 0.0,
}
# sex-specific healthy values: (male, female)
HEALTHY_BY_SEX = {'waist_circumference': (80.0, 72.0), 'uric_acid': (5.0, 4.0)}

REFERENCE_SUMMARY = "fasting sugar 90, BP 115/75, BMI 22, cholesterol 180, non-smoker"


def _known(value) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def healthy_reference(patient: dict) -> dict:
    """Copy of the patient with every changeable value set to a healthy one.
    Age, sex and height are kept; values the patient left blank stay blank."""
    male = patient.get('sex') == 1.0
    ref = {k: v for k, v in patient.items() if k not in ('diabetes_risk', 'ckd_risk')}
    for key, value in HEALTHY_VALUES.items():
        if _known(patient.get(key)):
            ref[key] = value
    for key, (m, f) in HEALTHY_BY_SEX.items():
        if _known(patient.get(key)):
            ref[key] = m if male else f
    return ref


def describe_reference(patient: dict) -> str:
    """'a healthy 62-year-old man'."""
    who = 'man' if patient.get('sex') == 1.0 else 'woman'
    return f"a healthy {patient['age']:.0f}-year-old {who}"
