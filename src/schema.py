"""
Canonical feature schema for AarogyaDrishti AI.

Defines the shared feature set used across all datasets and models, together
with the **units** each feature is expressed in and the **plausible clinical
range** for validation. Keeping units here is what prevents the class of bug
where one dataset encodes a feature differently from another (e.g. cholesterol
as mg/dL vs an ordinal 1-3 category): every processed dataset is cleaned to
these canonical units, and the dashboard validates inputs against these ranges.
"""

# The canonical list of features collected at checkup time.
CANONICAL_FEATURES = [
    'patient_id',
    'age',
    'sex',
    'bmi',
    'systolic_bp',
    'diastolic_bp',
    'glucose',
    'cholesterol',
    'smoking',
    'alcohol',
    'physical_activity',
    'family_history',
]

# Canonical unit for each numeric feature. All processed datasets and all model
# inputs must use these units.
FEATURE_UNITS = {
    'age':               'years',
    'sex':               'binary (1=male, 0=female)',
    'bmi':               'kg/m^2',
    'systolic_bp':       'mmHg',
    'diastolic_bp':      'mmHg',
    'glucose':           'mg/dL',
    'cholesterol':       'mg/dL',
    'smoking':           'binary (1=smoker)',
    'alcohol':           'binary (1=yes)',
    'physical_activity': 'binary (1=active)',
    'family_history':    'reserved (not populated by any shipped model)',
    'waist_circumference': 'cm',
    'resting_pulse':     'bpm',
    'uric_acid':         'mg/dL',
    'bun':               'mg/dL',
    'triglycerides':     'mg/dL',
}

# Physiologically plausible ranges, used by the dashboard to warn on bad input.
FEATURE_RANGES = {
    'age':         (1, 110),
    'bmi':         (13.0, 60.0),
    'systolic_bp': (70, 220),
    'diastolic_bp':(40, 140),
    'glucose':     (50, 600),
    'cholesterol': (100, 500),
    'waist_circumference': (50, 160),
    'resting_pulse': (40, 140),
    'uric_acid': (2.0, 12.0),
    'bun': (5.0, 60.0),
    'triglycerides': (30, 800),
}


def range_warnings(values: dict) -> list:
    """Return a list of (field, message) warnings for any value outside its
    canonical plausible range. `values` maps feature name -> numeric value.
    Also enforces the systolic > diastolic relationship when both are present.
    """
    labels = {
        'age': 'Age', 'bmi': 'BMI', 'systolic_bp': 'Systolic BP',
        'diastolic_bp': 'Diastolic BP', 'glucose': 'Fasting Glucose',
        'cholesterol': 'Cholesterol', 'waist_circumference': 'Waist',
        'resting_pulse': 'Resting pulse', 'uric_acid': 'Uric acid', 'bun': 'BUN',
        'triglycerides': 'Triglycerides',
    }
    warnings = []
    for feat, (lo, hi) in FEATURE_RANGES.items():
        if feat in values and values[feat] is not None:
            v = values[feat]
            if not (lo <= v <= hi):
                unit = FEATURE_UNITS.get(feat, '')
                warnings.append((labels[feat], f"{v} is outside the expected range {lo}–{hi} {unit}."))
    sbp, dbp = values.get('systolic_bp'), values.get('diastolic_bp')
    if sbp is not None and dbp is not None and sbp <= dbp:
        warnings.append(("BP relationship", f"Systolic BP ({sbp}) must be greater than Diastolic BP ({dbp})."))
    return warnings


def encode_inputs(age, sex, bmi, sbp, dbp, glucose, chol, smoking,
                   height=None, waist_circumference=None, resting_pulse=None,
                   uric_acid=None, bun=None, triglycerides=None,
                   cigs_per_day=0.0, prevalent_hyp=None, bp_meds=None):
    """One wizard answer set -> the patient dict every model reads.

    Numbers are in the canonical units above (glucose and cholesterol in
    mg/dL). Smoking is 0/1 because every model was trained on a binary flag;
    "Former" counts as 0. Optional values the patient doesn't know are left
    out of the dict: the models then see a blank (NaN) and route it the way
    they learned from survey rows where that test wasn't done. A typical
    (median) value is filled in only for inputs that were almost never blank
    in a model's training data (src/models/common.fill_values_for).
    """
    d = {
        'age':               float(age),
        'sex':               1.0 if sex == "Male" else 0.0,
        'bmi':               float(bmi),
        'systolic_bp':       float(sbp),
        'diastolic_bp':      float(dbp),
        'glucose':           float(glucose),
        'cholesterol':       float(chol),
        'smoking':           {'Never': 0.0, 'Former': 0.0, 'Current': 1.0}[smoking],
    }
    if height is not None:
        d['height'] = float(height)
    if waist_circumference is not None:
        d['waist_circumference'] = float(waist_circumference)
    if resting_pulse is not None:
        d['resting_pulse'] = float(resting_pulse)
        d['heartRate'] = float(resting_pulse)  # Framingham (heart model) naming
    if uric_acid is not None:
        d['uric_acid'] = float(uric_acid)
    if bun is not None:
        d['bun'] = float(bun)
    if triglycerides is not None:
        d['triglycerides'] = float(triglycerides)
    d['cigs_per_day'] = float(cigs_per_day)
    d['cigsPerDay'] = float(cigs_per_day)      # Framingham (heart model) naming
    if prevalent_hyp is not None:
        d['prevalentHyp'] = float(prevalent_hyp)
    if bp_meds is not None:
        d['BPMeds'] = float(bp_meds)
    return d
