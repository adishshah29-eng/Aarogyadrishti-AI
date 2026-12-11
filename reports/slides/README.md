# Slide figures: did the models learn the clinical cut-offs?

No threshold is programmed into any model. These two figures show where the
learned curves bend, with the guideline cut-offs drawn on top. Regenerate with
`python -m scripts.cutoff_figures` (needs matplotlib).

Both figures use the reference chart palette and are 16:9 (2000 × 1125 px), so
they drop straight into a slide.

## `glucose_cutoffs.png` — diabetes model vs fasting sugar (ADA 100 / 126)

Left: each dot is one NHANES 2021–23 adult with a measured fasting glucose
(n = 3,226); the y-axis is how much their sugar moved the model's diabetes
score (SHAP, log-odds). Right: the likelihood for two example men as only
their sugar changes.

What the curve shows (average effect for people at that value):

| Fasting sugar (mg/dL) | ~77–97 | ~102 | ~112 | ~117 | ~127 | ~137 | ~147 | ~152–157 |
|---|---|---|---|---|---|---|---|---|
| Effect (log-odds) | −1.41 to −1.36 | −1.11 | −0.44 | +0.15 | +1.43 | +2.31 | +3.99 | +4.48 to +4.52 |

- **Flat below 100**: every normal value is treated the same.
- **Starts rising at 100**, the ADA prediabetes cut-off.
- **Turns from lowering to raising risk at about 115–120**, then climbs
  steeply through 126 (ADA diabetes) up to about 150, and levels off above.

Speaker line: *"Nobody told the model about 100 or 126. It learned from 3,000
real people that sugar below 100 doesn't matter, that risk starts at 100, and
that it climbs fastest through the diabetes cut-off."*

## `bp_cutoffs.png` — high-blood-pressure model vs the reading (ACC/AHA 2017)

Left: each dot is one NHANES 2021–23 adult with a measured BP (n = 6,119);
the y-axis is the combined effect of systolic, diastolic, pulse pressure and
mean arterial pressure on the model's score. Right: the likelihood for the
same two men as their reading changes (diastolic set to 0.6 × systolic + 2,
e.g. 130/80).

| Systolic (mmHg) | ~88 | ~107 | ~117 | ~122 | ~127 | ~132 | ~142 | ~162 | ~177 |
|---|---|---|---|---|---|---|---|---|---|
| Effect (log-odds) | −0.52 | −0.35 | −0.14 | −0.03 | +0.11 | +0.27 | +0.45 | +0.76 | +0.87 |

- **Switches from lowering to raising risk at about 120–125**, inside the
  "elevated" zone (120–129).
- **Rises fastest between about 115 and 135** (elevated and stage 1), then
  more slowly in stage 2.
- **Be honest on this one:** it is a smooth ramp, not a sharp step at 130 or
  140. The label is a doctor's diagnosis, and many diagnosed people are
  treated and have normal readings, which smooths the curve.

Speaker line: *"For blood pressure the model's effect turns positive right
where the guidelines start calling BP elevated, and climbs fastest through
stage 1."*

# Architecture slides

Regenerate with `python scripts/architecture_diagrams.py --png` (the PNGs need
Playwright). The same diagrams, with summary cards underneath, are in
`docs/architecture/high_level.html` and `docs/architecture/low_level.html`;
open them in a browser to zoom.

## `architecture_high_level.png` — what talks to what

Online (per patient, in seconds, no database) and offline (training, run once)
in two bands. Follow the numbers: ① values typed in, or ② read from a lab
report by Gemini and checked by the user; ③ the app sends one row to the
chained engine (stage 1: diabetes and kidney; stage 2: heart and BP, which use
the stage-1 risks); ④ four risks and the 0–100 index go to explainability;
⑤ the summary, reasons and levers come back; ⑥ the patient sees the Simple
view first.

Speaker line: *"The heart and blood-pressure models take the diabetes and
kidney risks as inputs, so the four results are linked the way the diseases
are."*

## `architecture_low_level.png` — modules and functions

Same flow at the level of files and functions: `get_full_risk_profile()` runs
stage 1, stage 2, `compute_cri()` and `apply_known_conditions()`;
`healthy_reference()` builds the comparison person, `factors.explain()` runs
baseline SHAP against it, `build_summary()` writes the short patient summary.
The middle row is the files the app reads (models, guideline advice, metrics);
the bottom band is the training pipeline that writes them.

Speaker line: *"Every reason on the screen is a SHAP value against a healthy
person of the same age and sex, so the points add up exactly to the
difference in risk."*

# Demo slides

Made by `python scripts/demo_samples.py --render`, with the full demo script in
`demo/README.md`.

## `demo_patients.png` — seven sample patients

Fictional patients A–G, from healthy to critical, with what the app shows for
each (checked by typing each one into the running app). Use it as the slide
before the live demo, then type in A, G, C and E.

## `risk_bands_check.png` — when the app says "High", is it high?

Real people from the locked 20% test split (models retrained on the other
80%), grouped by the band the app put them in, with the share who really had
the condition. Diabetes: 98% of the people it called Critical had diabetes;
8% of those it called Low did.

Speaker line: *"When the app says 60%, about 60 in 100 such people really have
it. That is what calibrated means."* Be ready for the high-BP false-alarm
number: its label is "ever told by a doctor", and many flagged people already
measured 140/90 or more.

