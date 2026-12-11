"""
Draw the high-level and low-level architecture diagrams.

Writes two self-contained HTML pages (inline SVG, open in any browser):
  docs/architecture/high_level.html
  docs/architecture/low_level.html

With --png, also renders 16:9 slide images with Playwright:
  reports/slides/architecture_high_level.png
  reports/slides/architecture_low_level.png

Every box, arrow and label is placed here in code, so the pictures stay in step
with the code they describe. Run from the repo root:
  python scripts/architecture_diagrams.py --png
"""
import argparse
import html
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DOCS_DIR = os.path.join(ROOT, "docs", "architecture")
SLIDES_DIR = os.path.join(ROOT, "reports", "slides")

# Semantic colours (fill, stroke) by component type.
TYPES = {
    "frontend": ("rgba(8,51,68,0.4)", "#22d3ee"),
    "service": ("rgba(6,78,59,0.4)", "#34d399"),
    "store": ("rgba(76,29,149,0.4)", "#a78bfa"),
    "external": ("rgba(120,53,15,0.3)", "#fbbf24"),
    "person": ("rgba(30,41,59,0.5)", "#94a3b8"),
}
MASK = "#0f172a"
MUTED = "#94a3b8"
BG = "#020617"
CHAR_W = 0.61     # monospace glyph width in em, used to check that text fits its box
PAD = 12


def esc(text):
    return html.escape(str(text), quote=True)


class Diagram:
    def __init__(self, width, height):
        self.w, self.h = width, height
        # paint order: boundaries, containers, arrows, boxes, labels; so arrows show inside a
        # container but pass behind ordinary boxes
        self.bounds, self.containers, self.arrows, self.boxes, self.labels = [], [], [], [], []
        self.colors = set()

    # ── boxes ──────────────────────────────────────────────────────────────
    def box(self, x, y, w, h, kind, title, lines=(), note=None, title_size=12.5, line_size=10.5,
            container=False, center=False):
        fill, stroke = TYPES[kind]
        cls = "container-box" if container else "box"
        tx = x + w / 2 if center else x + PAD
        anchor = "middle" if center else "start"
        out = [f'<g class="{cls}">',
               f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{MASK}"/>',
               f'<rect class="frame" x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="1.5"/>']
        ty = y + 8 + title_size
        self._fits(title, title_size, w, "title")
        out.append(f'<text x="{tx}" y="{ty}" fill="white" font-size="{title_size}" font-weight="700" '
                   f'text-anchor="{anchor}">{esc(title)}</text>')
        ly = ty + 5
        for line in lines:
            ly += line_size + 4
            self._fits(line, line_size, w, "line")
            out.append(f'<text x="{tx}" y="{ly}" fill="{MUTED}" font-size="{line_size}" '
                       f'text-anchor="{anchor}">{esc(line)}</text>')
        if note:
            ly += line_size + 5
            self._fits(note, line_size - 1, w, "note")
            out.append(f'<text x="{tx}" y="{ly}" fill="{stroke}" font-size="{line_size - 1}" '
                       f'text-anchor="{anchor}">{esc(note)}</text>')
        if ly > y + h - 4 and not container:
            raise ValueError(f"text overflows the bottom of box {title!r}: {ly} > {y + h - 4}")
        out.append("</g>")
        (self.containers if container else self.boxes).append("\n".join(out))

    @staticmethod
    def _fits(text, size, w, what):
        need = len(text) * size * CHAR_W + 2 * PAD
        if need > w:
            raise ValueError(f"{what} {text!r} needs {need:.0f}px, box is {w}px")

    def boundary(self, x, y, w, h, label, color="#fbbf24"):
        self.bounds.append((
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="rgba(251,191,36,0.03)" '
            f'stroke="{color}" stroke-width="1" stroke-dasharray="8,4"/>'))
        self.text(x + 12, y + 18, label, color=color, size=11, weight=700)

    # ── arrows and text ───────────────────────────────────────────────────
    def arrow(self, points, color="#64748b", dashed=False, both=False):
        self.colors.add(color)
        mid = color.lstrip("#")
        d = "M " + " L ".join(f"{px} {py}" for px, py in points)
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        start = f' marker-start="url(#as-{mid})"' if both else ""
        self.arrows.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6"{dash}'
                           f'{start} marker-end="url(#ae-{mid})"/>')

    def text(self, x, y, text, color=MUTED, size=9.5, weight=400, anchor="start", cls="label"):
        self.labels.append(
            f'<text class="{cls}" x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" stroke="{BG}" stroke-width="4" paint-order="stroke" '
            f'stroke-linejoin="round">{esc(text)}</text>')

    def legend(self, x, y, items):
        """items: (kind or 'boundary' / 'dashed' / 'arrow', label)"""
        for kind, label in items:
            if kind in TYPES:
                fill, stroke = TYPES[kind]
                self.labels.append(f'<rect x="{x}" y="{y - 9}" width="18" height="11" rx="2" fill="{fill}" '
                                   f'stroke="{stroke}" stroke-width="1"/>')
            elif kind == "boundary":
                self.labels.append(f'<rect x="{x}" y="{y - 9}" width="18" height="11" rx="2" fill="none" '
                                   f'stroke="#fbbf24" stroke-width="1" stroke-dasharray="3,2"/>')
            else:
                dash = ' stroke-dasharray="4,3"' if kind == "dashed" else ""
                self.labels.append(f'<line x1="{x}" y1="{y - 4}" x2="{x + 18}" y2="{y - 4}" stroke="#94a3b8" '
                                   f'stroke-width="1.5"{dash}/>')
            self.text(x + 25, y, label, size=10, cls="legend")
            x += 25 + len(label) * 10 * CHAR_W + 28

    def svg(self):
        markers = []
        for c in sorted(self.colors):
            mid = c.lstrip("#")
            markers.append(f'<marker id="ae-{mid}" markerWidth="9" markerHeight="7" refX="8.5" refY="3.5" '
                           f'orient="auto"><polygon points="0 0, 9 3.5, 0 7" fill="{c}"/></marker>')
            markers.append(f'<marker id="as-{mid}" markerWidth="9" markerHeight="7" refX="0.5" refY="3.5" '
                           f'orient="auto"><polygon points="9 0, 0 3.5, 9 7" fill="{c}"/></marker>')
        return "\n".join([
            f'<svg viewBox="0 0 {self.w} {self.h}" xmlns="http://www.w3.org/2000/svg" role="img">',
            "<defs>", *markers,
            '<pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">'
            '<path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1e293b" stroke-width="0.5"/></pattern>',
            "</defs>",
            '<rect width="100%" height="100%" fill="url(#grid)"/>',
            *self.bounds, *self.containers, *self.arrows, *self.boxes, *self.labels, "</svg>"])


# ════════════════════════════════════════════════════════════════════════════
# High level: what talks to what
# ════════════════════════════════════════════════════════════════════════════
def high_level() -> Diagram:
    d = Diagram(1200, 700)
    amber, cyan, green, violet, grey = "#fbbf24", "#22d3ee", "#34d399", "#a78bfa", "#94a3b8"

    d.boundary(185, 20, 1000, 415, "ONLINE · for each patient, in seconds · no database")
    d.boundary(185, 470, 1000, 170, "OFFLINE · training, run once (about 1.5 min)")

    # arrows first (behind the boxes)
    d.arrow([(160, 150), (203, 150)], grey)                                  # ① user -> app
    d.arrow([(205, 190), (162, 190)], cyan)                                  # ⑥ app -> user
    d.arrow([(162, 367), (203, 367)], amber, dashed=True, both=True)         # reader <-> Gemini
    d.arrow([(312, 320), (312, 287)], green, dashed=True)                    # reader -> wizard
    d.arrow([(420, 160), (453, 160)], cyan)                                  # ③ app -> engine
    d.arrow([(825, 160), (863, 160)], green)                                 # ④ engine -> explain
    d.arrow([(1015, 70), (1015, 50), (312, 50), (312, 68)], green)           # ⑤ explain -> app
    d.arrow([(640, 320), (640, 287)], violet)                                # models -> engine
    d.arrow([(825, 380), (845, 380), (845, 240), (863, 240)], violet)        # models -> explain
    d.arrow([(1015, 320), (1015, 287)], violet)                              # guidelines -> explain
    for x1, x2 in ((420, 453), (625, 658), (910, 943)):                      # offline chain
        d.arrow([(x1, 565), (x2, 565)], green)
    d.arrow([(785, 500), (785, 417)], violet)                                # training -> model files
    # inside the engine: stage 1 -> stage 2
    for y1, y2 in ((156, 156), (156, 212), (212, 156), (212, 212)):
        d.arrow([(610, y1), (660, y2)], "#6ee7b7")

    # people and outside services
    d.box(20, 120, 140, 90, "person", "User", ["patient or", "doctor, in a", "web browser"])
    d.box(20, 322, 140, 90, "external", "Gemini API", ["external,", "reads the", "lab report"])

    # online
    d.box(205, 70, 215, 215, "frontend", "Streamlit web app",
          ["3-step input wizard", "range checks on inputs", "Simple view: short", "  summary first",
           "Doctor view: all the", "  details on request", "what-if simulator"], note="src/dashboard/")
    d.box(205, 320, 215, 95, "service", "Lab-report reader",
          ["optional, with consent", "PDF, photo or Word", "read in memory only"])
    d.box(455, 70, 370, 215, "service", "Chained risk engine", container=True,
          lines=["XGBoost · monotone · calibrated"])
    d.text(472, 129, "STAGE 1", color="#6ee7b7", size=9, weight=700)
    d.text(660, 129, "STAGE 2 · uses stage-1 risks", color="#6ee7b7", size=9, weight=700)
    d.box(472, 135, 138, 44, "service", "Diabetes", ["has it now"], title_size=11.5, line_size=9.5)
    d.box(472, 191, 138, 44, "service", "Kidney (CKD)", ["has markers now"], title_size=11.5, line_size=9.5)
    d.box(660, 135, 150, 44, "service", "Heart disease", ["next 10 years"], title_size=11.5, line_size=9.5)
    d.box(660, 191, 150, 44, "service", "Hypertension", ["diagnosed now"], title_size=11.5, line_size=9.5)
    d.box(472, 246, 338, 28, "service", "CRI: one 0-100 index from all four", title_size=11, center=True)
    d.box(865, 70, 300, 215, "service", "Explainability",
          ["SHAP: you vs a healthy person", "  of the same age and sex",
           "split: can / can't change", "biggest levers, re-scored",
           "patient summary written by", "  fixed rules (no AI text)",
           "notes cite guideline ranges"], note="src/explainability/")
    d.box(455, 320, 370, 95, "store", "Model files",
          ["4 calibrated XGBoost models", "accuracy metrics + evaluation cache"], note="models/ · reports/")
    d.box(865, 320, 300, 95, "store", "Guideline advice",
          ["plain-language advice per factor", "sources: ADA, ACC/AHA, WHO, IDF"], note="src/config/")

    # offline
    d.box(205, 500, 215, 120, "store", "Real survey data",
          ["NHANES 2017-18: kidney", "NHANES 2021-23:", "  diabetes, BP", "Framingham: heart"],
          note="no synthetic rows")
    d.box(455, 500, 170, 120, "service", "Dataset builders",
          ["join exam + lab", "  files", "define labels", "blanks stay blank"])
    d.box(660, 500, 250, 120, "service", "Training",
          ["locked 80/20 split", "5-fold cross-validation", "monotone XGBoost",
           "Platt calibration", "cross-fitted stage 1"])
    d.box(945, 500, 220, 120, "service", "Evaluation",
          ["20% test set, scored", "  once", "new people:", "  NHANES 2021-23"])

    # arrow labels (on top)
    d.text(172, 143, "①", color="white", size=12, anchor="middle")
    d.text(172, 208, "⑥", color="white", size=12, anchor="middle")
    d.text(436, 152, "③", color="white", size=12, anchor="middle")
    d.text(844, 152, "④", color="white", size=12, anchor="middle")
    d.text(660, 45, "⑤ summary · reasons · levers", color="white", size=10.5, anchor="middle")
    d.text(320, 306, "② pre-fills, after review", color="#6ee7b7", size=9.5)
    d.text(172, 359, "②", color="white", size=12, anchor="middle")
    d.text(648, 306, "loaded once, cached", size=9.5)
    d.text(793, 458, "writes model files", size=9.5)

    d.legend(185, 672, [("frontend", "web page"), ("service", "Python code"), ("store", "data / files"),
                        ("external", "outside service"), ("person", "person"),
                        ("boundary", "where it runs"), ("dashed", "optional path")])
    return d


HIGH_CARDS = [
    ("cyan", "One request, step by step", [
        "① values typed in, or ② read from a lab report and checked by the user",
        "③ the app sends one row to the chained engine",
        "④ four calibrated risks and the 0-100 index go to explainability",
        "⑤ summary, reasons and levers come back; ⑥ Simple view first, Doctor view on request"]),
    ("emerald", "Accuracy, measured honestly", [
        "Real survey data only; no SMOTE or synthetic rows",
        "Held-out 20% test AUC: diabetes 0.861, kidney 0.806, heart 0.695, BP 0.801",
        "New people (NHANES 2021-23): kidney 0.805, heart 0.788",
        "Monotone limits: a worse value can never lower a risk"]),
    ("rose", "Privacy and safety", [
        "No database: values live only in the browser session",
        "A lab report is read in memory after consent and never saved",
        "The patient summary uses fixed rules, not generated text",
        "A screening aid, not a diagnosis"]),
]


# ════════════════════════════════════════════════════════════════════════════
# Low level: modules and functions
# ════════════════════════════════════════════════════════════════════════════
def low_level() -> Diagram:
    d = Diagram(1400, 890)
    amber, cyan, green, violet, light = "#fbbf24", "#22d3ee", "#34d399", "#a78bfa", "#6ee7b7"

    d.boundary(15, 12, 1370, 500, "PER PATIENT · inside the Streamlit app · src/")
    d.boundary(15, 650, 1370, 185, "OFFLINE TRAINING · scripts/ + src/models/ · run once")
    for x, label in ((35, "INPUT · src/dashboard, src/report_ingest"), (355, "SCORING · src/chaining, src/models"),
                     (735, "EXPLAINING · src/explainability"), (1115, "OUTPUT · src/dashboard/app.py")):
        d.text(x, 50, label, color="#64748b", size=9, weight=700)
    d.text(35, 572, "FILES IN THE REPO", color="#64748b", size=9, weight=700)
    d.text(35, 588, "(no database)", color="#64748b", size=9)

    # ── arrows ──
    d.arrow([(170, 107), (170, 128)], amber, dashed=True, both=True)        # Gemini <-> reader
    d.arrow([(170, 230), (170, 253)], green, dashed=True)                   # reader -> wizard
    d.arrow([(170, 355), (170, 378)], cyan)                                 # wizard -> encode
    d.arrow([(305, 425), (330, 425), (330, 138), (368, 138)], cyan)         # encode -> stage 1
    d.arrow([(520, 180), (520, 208)], light)                                # stage 1 -> stage 2
    d.arrow([(520, 290), (520, 318)], light)                                # stage 2 -> CRI
    d.arrow([(520, 383), (520, 411)], light)                                # CRI -> known conditions
    d.arrow([(685, 200), (733, 200)], green)                                # engine -> factors
    d.arrow([(733, 95), (687, 95)], green, dashed=True)                     # reference scored by engine
    d.arrow([(900, 130), (900, 150)], green)                                # reference -> factors
    d.arrow([(1065, 304), (1090, 304), (1090, 200), (1113, 200)], green)    # summary -> simple view
    d.arrow([(1065, 381), (1113, 381)], green)                              # levers -> doctor view
    d.arrow([(1065, 455), (1113, 455)], green)                              # render -> doctor view
    d.arrow([(1240, 240), (1240, 268)], cyan)                               # simple -> doctor
    d.arrow([(520, 540), (520, 493)], violet)                               # models -> engine
    d.arrow([(900, 540), (900, 485)], violet)                               # guidelines -> render
    d.arrow([(1240, 540), (1240, 485)], violet)                             # metrics -> doctor view
    d.arrow([(255, 745), (293, 745)], green)                                # raw -> builders
    d.arrow([(505, 745), (543, 745)], green)                                # builders -> training
    d.arrow([(943, 790), (907, 790)], green, dashed=True)                   # tuned params -> training
    d.arrow([(615, 680), (615, 612)], violet)                               # training -> models
    d.arrow([(860, 680), (860, 625), (1180, 625), (1180, 612)], violet)     # training -> metrics
    d.arrow([(1300, 680), (1300, 612)], violet)                             # eval cache -> metrics

    # ── input column ──
    d.box(35, 60, 270, 47, "external", "Gemini API (external)", ["called only after consent"],
          title_size=12, line_size=10)
    d.box(35, 130, 270, 100, "service", "report_panel.py + report_ingest/",
          ["extract_gemini.extract(): file in", "  memory, PDF/image/Word, <=10 MB",
           "normalize.build_result(): units,", "  ranges, urea -> BUN",
           ], title_size=12, line_size=10)
    d.box(35, 255, 270, 100, "frontend", "app.py: 3-step wizard",
          ["1 age, sex, height, weight", "2 BP, sugar, cholesterol + 5", "  optional lab values",
           "3 smoking, BP history, BP medicine"], title_size=12, line_size=10)
    d.box(35, 380, 270, 95, "frontend", "check and encode",
          ["schema.range_warnings(): flags", "  impossible values",
           "schema.encode_inputs(): one-row table,", "  unknown values stay NaN"], title_size=12, line_size=10)

    # ── scoring column ──
    d.box(355, 60, 330, 432, "service", "cri.get_full_risk_profile()", container=True)
    d.box(370, 92, 300, 88, "service", "Stage 1: diabetes_model, ckd_model",
          ["feature_engineering: pulse pressure,", "  age x glucose, BMI x age, ...",
           "XGBoost margin -> Platt sigmoid"], title_size=11.5, line_size=10)
    d.box(370, 208, 300, 82, "service", "Stage 2: heart, hypertension",
          ["ChainedRecipe.predict_risk():", "  inputs + stage-1 risks + interaction",
           "XGBoost margin -> Platt sigmoid"], title_size=11.5, line_size=10)
    d.box(370, 318, 300, 65, "service", "compute_cri(): index 0-100",
          ["0.30 D + 0.20 K + 0.25 H + 0.25 BP", "+ D*H, BP*H, D*BP interaction terms"],
          title_size=11.5, line_size=10)
    d.box(370, 411, 300, 65, "service", "apply_known_conditions()",
          ["diagnosed high BP counts as", "  certain in the index"], title_size=11.5, line_size=10)

    # ── explaining column ──
    d.box(735, 60, 330, 70, "service", "reference.healthy_reference()",
          ["same age, sex, height as the patient;", "sugar 90, BP 115/75, BMI 22, chol 180"],
          title_size=12, line_size=10)
    d.box(735, 150, 330, 104, "service", "factors.explain()",
          ["TreeExplainer(model, data=1 reference", "  row, interventional): baseline SHAP",
           "points add up to risk - reference risk", "groups: change / helping / linked / fixed",
           "notes cite ADA, ACC/AHA, WHO, IDF ranges"],
          title_size=12, line_size=10)
    d.box(735, 274, 330, 60, "service", "summary.build_summary()",
          ["headline, chips, <=3 reasons, <=3 steps", "fixed rules, no generated text"],
          title_size=12, line_size=10)
    d.box(735, 356, 330, 50, "service", "levers.biggest_levers()",
          ["re-scores each realistic change"], title_size=12, line_size=10)
    d.box(735, 428, 330, 55, "service", "generator.InsightGenerator.render()",
          ["doctor cards + advice from the YAML"], title_size=12, line_size=10)

    # ── output column ──
    d.box(1115, 60, 250, 180, "frontend", "Simple view (opens first)",
          ["one headline", "4 condition chips", "Why: up to 3 reasons", "What to do: up to 3", "  steps",
           "CRI gauge, 0-100"], title_size=12, line_size=10)
    d.box(1115, 268, 250, 215, "frontend", "Doctor view",
          ["condition cards (calibrated %)", "why-cards: can / can't change", "what would lower risk most",
           "values used", "model evidence: AUC, ROC,", "  calibration curves",
           "what-if simulator (re-runs", "  the scoring engine)"], title_size=12, line_size=10)

    # ── files ──
    d.box(355, 540, 330, 70, "store", "models/*.pkl",
          ["4 XGBoost models + Platt calibrators", "feature lists, blank-fill values"],
          title_size=12, line_size=10)
    d.box(735, 540, 330, 70, "store", "src/config/clinical_guidelines.yaml",
          ["plain-language advice for each factor", "sources: ADA, ACC/AHA, WHO, NCEP, IDF"],
          title_size=12, line_size=10)
    d.box(1115, 540, 250, 70, "store", "reports/model_metrics.json",
          ["+ models/eval_cache.pkl", "AUC, Brier, ROC, calibration"], title_size=12, line_size=10)

    # ── training ──
    d.box(35, 680, 220, 140, "store", "data/raw/",
          ["nhanes/2017-2018/*.xpt", "nhanes/2021-2023/*.xpt", "framingham.csv",
           "real adults only"], title_size=12, line_size=10)
    d.box(295, 680, 210, 140, "service", "build_*_nhanes.py",
          ["join exam + lab files", "define the labels", "unknown values stay", "  blank",
           "-> data/processed/"], title_size=12, line_size=10)
    d.box(545, 680, 360, 140, "service", "retrain_all.py -> each model module",
          ["order: diabetes, CKD first; then heart, BP", "locked_split(): one 80/20 split, seed 42",
           "cross_validate(): 5-fold CV on the 80%", "oof_margins() -> fit_platt(): calibration",
           "monotone limits on every risk factor", "stage 2: add_upstream_risks(crossfit=True)",
           "the 20% test set is scored once"], title_size=12, line_size=10)
    d.box(945, 680, 420, 140, "service", "Checks and tuning",
          ["generate_eval_cache.py -> ROC + calibration data", "run_external_validation.py -> new people,",
           "  NHANES 2021-23: CKD AUC 0.805, heart 0.788",
           "tune_hyperparameters.py -> tuned_params.py", "  (Optuna, 5-fold CV log loss)"],
          title_size=12, line_size=10)

    # ── arrow labels ──
    d.text(178, 122, "consent", size=9)
    d.text(178, 246, "pre-fills, after review", color=light, size=9)
    d.text(178, 371, "Calculate", color="#67e8f9", size=9)
    d.text(528, 199, "+ diabetes_risk, ckd_risk", color=light, size=9)
    d.text(709, 194, "risks", size=9, anchor="middle")
    d.text(709, 89, "scored", size=9, anchor="middle")
    d.text(709, 110, "too", size=9, anchor="middle")
    d.text(1248, 258, "Show all details", color="#67e8f9", size=9)
    d.text(528, 530, "loaded once, cached", size=9)
    d.text(908, 530, "advice text", size=9)
    d.text(1248, 530, "evidence panel", size=9)
    d.text(623, 640, "writes models", size=9)
    d.text(868, 645, "writes metrics", size=9)
    d.text(925, 783, "params", size=9, anchor="middle")

    d.legend(15, 868, [("frontend", "web page"), ("service", "Python module"), ("store", "file"),
                       ("external", "outside service"), ("boundary", "where it runs"),
                       ("dashed", "optional / feedback")])
    return d


LOW_CARDS = [
    ("emerald", "Why chained", [
        "Diabetes and kidney risk are inputs to the heart and BP models",
        "Stage 1 is trained and saved first; stage 2 trains on its scores",
        "Cross-fitting: each training person gets a stage-1 score from a model that never saw them",
        "Heart CV AUC: chained 0.733 vs isolated 0.730"]),
    ("violet", "How a reason is computed", [
        "Baseline SHAP against one reference row: a healthy person of the same age and sex",
        "Points add up exactly to (your risk - reference risk), in percentage points",
        "Age and sex match the reference, so they get exactly 0 points",
        "Engineered terms are folded back into the values the patient typed"]),
    ("amber", "Checked by 107 automated tests", [
        "No risk factor can lower a risk (monotone steps)",
        "Explanations add up; a healthy person explains to nothing",
        "Summary stays under 70 words, at most 3 reasons and 3 steps",
        "Browser test: wizard to Simple view to Doctor view"]),
]


# ════════════════════════════════════════════════════════════════════════════
# Page
# ════════════════════════════════════════════════════════════════════════════
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title}</title>
  <!-- Optional: these two scripts only power the PNG/PDF export buttons. The diagram renders without them. -->
  <script src="https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js" integrity="sha384-ZZ1pncU3bQe8y31yfZdMFdSpttDoPmOZg2wguVK9almUodir1PghgT0eY7Mrty8H" crossorigin="anonymous"></script>
  <script src="https://cdn.jsdelivr.net/npm/jspdf@2.5.2/dist/jspdf.umd.min.js" integrity="sha384-en/ztfPSRkGfME4KIm05joYXynqzUgbsG5nMrj/xEFAHXkeZfO3yMK8QQ+mP7p1/" crossorigin="anonymous"></script>
  <style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{ font-family: 'JetBrains Mono', ui-monospace, 'SF Mono', SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace;
           background: #020617; min-height: 100vh; padding: 2rem; color: white; }}
    .container {{ max-width: {max_width}px; margin: 0 auto; }}
    .header {{ margin-bottom: 1.25rem; }}
    .header-row {{ display: flex; align-items: center; gap: 1rem; margin-bottom: 0.4rem; }}
    .pulse-dot {{ width: 12px; height: 12px; background: #22d3ee; border-radius: 50%; }}
    h1 {{ font-size: 1.5rem; font-weight: 700; letter-spacing: -0.025em; }}
    .subtitle {{ color: #94a3b8; font-size: 0.875rem; margin-left: 1.75rem; }}
    .diagram-container {{ background: rgba(15, 23, 42, 0.5); border-radius: 1rem; border: 1px solid #1e293b;
                         padding: 1rem; overflow-x: auto; }}
    svg {{ width: 100%; min-width: 900px; display: block;
          font-family: 'JetBrains Mono', ui-monospace, 'SF Mono', SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; margin-top: 1.5rem; }}
    .card {{ background: rgba(15, 23, 42, 0.5); border-radius: 0.75rem; border: 1px solid #1e293b; padding: 1.25rem; }}
    .card-header {{ display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.75rem; }}
    .card-dot {{ width: 8px; height: 8px; border-radius: 50%; }}
    .card-dot.cyan {{ background: #22d3ee; }} .card-dot.emerald {{ background: #34d399; }}
    .card-dot.violet {{ background: #a78bfa; }} .card-dot.amber {{ background: #fbbf24; }}
    .card-dot.rose {{ background: #fb7185; }}
    .card h3 {{ font-size: 0.875rem; font-weight: 600; }}
    .card ul {{ list-style: none; color: #94a3b8; font-size: 0.75rem; line-height: 1.45; }}
    .card li {{ margin-bottom: 0.4rem; }}
    .footer {{ text-align: center; margin-top: 1.5rem; color: #475569; font-size: 0.75rem; }}
    .toolbar {{ display: flex; gap: 0.5rem; margin-left: auto; flex-shrink: 0; align-items: center; }}
    .toolbar-toggle {{ background: transparent; border: none; color: #475569; cursor: pointer; font-size: 1.25rem;
                      line-height: 1; padding: 0.25rem 0.5rem; border-radius: 0.375rem; }}
    .toolbar-toggle:hover {{ color: #94a3b8; background: rgba(30, 41, 59, 0.5); }}
    .toolbar-actions {{ display: none; gap: 0.5rem; }}
    .toolbar.expanded .toolbar-actions {{ display: flex; }}
    .toolbar-actions button {{ background: rgba(30, 41, 59, 0.8); border: 1px solid #334155; color: #94a3b8;
                              padding: 0.375rem 0.75rem; border-radius: 0.375rem; font-family: inherit;
                              font-size: 0.75rem; cursor: pointer; white-space: nowrap; }}
    .toolbar-actions button:hover {{ background: rgba(51, 65, 85, 0.8); color: white; border-color: #475569; }}
    /* slide mode: header and diagram only, sized to fill a 16:9 screen */
    body.slide {{ padding: 22px 28px; height: 100vh; overflow: hidden; }}
    body.slide .container {{ max-width: none; height: 100%; display: flex; flex-direction: column; }}
    body.slide .header {{ margin-bottom: 12px; }}
    body.slide .diagram-container {{ flex: 1; min-height: 0; padding: 10px; display: flex; justify-content: center; }}
    body.slide svg {{ width: auto; height: 100%; min-width: 0; }}
    body.slide .cards, body.slide .footer, body.slide .toolbar {{ display: none; }}
    @media print {{ body {{ background: #020617; padding: 1rem; }} .toolbar {{ display: none !important; }} }}
  </style>
</head>
<body>
  <div class="container" id="report-container">
    <div class="header">
      <div class="header-row">
        <div class="pulse-dot"></div>
        <h1>{heading}</h1>
        <div class="toolbar">
          <div class="toolbar-actions">
            <button onclick="exportAs(this, 'copy')">Copy</button>
            <button onclick="exportAs(this, 'png')">PNG</button>
            <button onclick="exportAs(this, 'pdf')">PDF</button>
          </div>
          <button class="toolbar-toggle" onclick="this.parentElement.classList.toggle('expanded')"
                  title="Export options" aria-label="Export options">&#8943;</button>
        </div>
      </div>
      <p class="subtitle">{subtitle}</p>
    </div>
    <div class="diagram-container">
{svg}
    </div>
    <div class="cards">
{cards}
    </div>
    <p class="footer">AarogyaDrishti AI · drawn by scripts/architecture_diagrams.py from the code it describes</p>
  </div>
  <script>
    if (new URLSearchParams(location.search).has('slide')) document.body.classList.add('slide');
    async function exportAs(btn, kind) {{
      const orig = btn.textContent;
      btn.textContent = '...';
      try {{
        const el = document.getElementById('report-container');
        const r = el.getBoundingClientRect();
        const pad = 32;
        const canvas = await html2canvas(document.body, {{ backgroundColor: '#020617', scale: 2, useCORS: true,
          ignoreElements: (e) => e.classList && e.classList.contains('toolbar'),
          x: r.left + window.scrollX - pad, y: r.top + window.scrollY - pad,
          width: r.width + pad * 2, height: r.height + pad * 2 }});
        if (kind === 'copy') {{
          const blob = await new Promise(res => canvas.toBlob(res, 'image/png'));
          await navigator.clipboard.write([new ClipboardItem({{ 'image/png': blob }})]);
        }} else if (kind === 'png') {{
          const link = document.createElement('a');
          link.download = '{stem}.png';
          link.href = canvas.toDataURL('image/png');
          link.click();
        }} else {{
          const {{ jsPDF }} = window.jspdf;
          const pdf = new jsPDF({{ orientation: canvas.width > canvas.height ? 'landscape' : 'portrait',
                                  unit: 'px', format: [canvas.width, canvas.height], hotfixes: ['px_scaling'] }});
          pdf.addImage(canvas.toDataURL('image/png'), 'PNG', 0, 0, canvas.width, canvas.height);
          pdf.save('{stem}.pdf');
        }}
        btn.textContent = 'Done';
      }} catch (e) {{
        btn.textContent = 'Failed';
      }}
      setTimeout(() => btn.textContent = orig, 2000);
    }}
  </script>
</body>
</html>
"""


def cards_html(cards):
    out = []
    for color, title, items in cards:
        lis = "".join(f"<li>• {esc(i)}</li>" for i in items)
        out.append(f'      <div class="card"><div class="card-header"><div class="card-dot {color}"></div>'
                   f'<h3>{esc(title)}</h3></div><ul>{lis}</ul></div>')
    return "\n".join(out)


PAGES = {
    "high_level": dict(builder=high_level, cards=HIGH_CARDS, max_width=1300,
                       title="AarogyaDrishti AI: high-level architecture",
                       heading="AarogyaDrishti AI: high-level architecture",
                       subtitle="How a checkup becomes four calibrated risks, one index and a plain-language summary"),
    "low_level": dict(builder=low_level, cards=LOW_CARDS, max_width=1500,
                      title="AarogyaDrishti AI: low-level architecture",
                      heading="AarogyaDrishti AI: low-level architecture",
                      subtitle="Modules and functions on the per-patient path, and the offline training pipeline"),
}


def write_pages() -> dict:
    os.makedirs(DOCS_DIR, exist_ok=True)
    paths = {}
    for stem, spec in PAGES.items():
        page = PAGE.format(title=esc(spec["title"]), heading=esc(spec["heading"]),
                           subtitle=esc(spec["subtitle"]), svg=spec["builder"]().svg(),
                           cards=cards_html(spec["cards"]), max_width=spec["max_width"], stem=stem)
        path = os.path.join(DOCS_DIR, f"{stem}.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(page)
        paths[stem] = path
        print("wrote", os.path.relpath(path, ROOT))
    return paths


# Run in the page: every text must sit inside its own box, and no two texts may overlap.
CHECK_JS = """() => {
  const problems = [];
  const r = (el) => el.getBBox();
  const inside = (a, b) => a.x >= b.x - 0.5 && a.y >= b.y - 0.5 &&
                           a.x + a.width <= b.x + b.width + 0.5 && a.y + a.height <= b.y + b.height + 0.5;
  const hit = (a, b) => a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
  const leafFrames = [...document.querySelectorAll('g.box > rect.frame')].map(r);
  for (const g of document.querySelectorAll('g.box, g.container-box')) {
    const frame = r(g.querySelector('rect.frame'));
    for (const t of g.querySelectorAll('text')) {
      if (!inside(r(t), frame)) problems.push('outside its box: ' + t.textContent);
    }
  }
  const texts = [...document.querySelectorAll('svg text')];
  for (let i = 0; i < texts.length; i++) {
    for (let j = i + 1; j < texts.length; j++) {
      if (hit(r(texts[i]), r(texts[j]))) problems.push('overlap: ' + texts[i].textContent + ' / ' + texts[j].textContent);
    }
  }
  for (const t of document.querySelectorAll('text.label, text.legend')) {
    for (const f of leafFrames) if (hit(r(t), f)) problems.push('label on a box: ' + t.textContent);
  }
  return problems;
}"""


def render_pngs(paths: dict):
    from playwright.sync_api import sync_playwright
    os.makedirs(SLIDES_DIR, exist_ok=True)
    with sync_playwright() as p:
        # same lookup as tests/test_wizard_e2e.py: a pre-installed Chromium under PLAYWRIGHT_BROWSERS_PATH
        exe = os.path.join(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", ""), "chromium")
        browser = p.chromium.launch(**({"executable_path": exe} if os.path.exists(exe) else {}))
        page = browser.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=2)
        for stem, path in paths.items():
            page.goto(f"file://{path}?slide")
            page.wait_for_timeout(300)
            problems = page.evaluate(CHECK_JS)
            if problems:
                raise SystemExit(f"{stem}: layout problems:\n  " + "\n  ".join(problems))
            out = os.path.join(SLIDES_DIR, f"architecture_{stem}.png")
            page.screenshot(path=out)
            print("wrote", os.path.relpath(out, ROOT))
        browser.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--png", action="store_true", help="also render 16:9 slide PNGs (needs Playwright)")
    args = ap.parse_args()
    pages = write_pages()
    if args.png:
        render_pngs(pages)
