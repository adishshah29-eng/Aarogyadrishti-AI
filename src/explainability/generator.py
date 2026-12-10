import html
import os

import yaml

from src.explainability.reference import REFERENCE_SUMMARY

RED, TEAL = '#DC2626', '#0D9488'


class InsightGenerator:
    """Turns an explanation from src.explainability.factors.explain() into
    HTML, adding plain-language advice from src/config/clinical_guidelines.yaml.
    Clinical wording lives in the YAML, not in the UI code."""

    def __init__(self, config_path: str = None):
        if config_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(base_dir, "config", "clinical_guidelines.yaml")
        with open(config_path, "r", encoding="utf-8") as f:
            self.features = (yaml.safe_load(f) or {}).get("features", {})

    def _rows(self, rows, direction: str = None, show_advice: bool = True) -> str:
        """direction 'raising' / 'lowering', or None to decide per row from its sign.
        show_advice=False leaves out the per-factor advice (the dashboard gives its advice once, in the summary)."""
        items = []
        for r in rows:
            d = direction or ('raising' if r['points'] > 0 else 'lowering')
            color = RED if d == 'raising' else TEAL
            advice = self.features.get(r['factor'], {}).get(d, "")
            if d == 'raising' and r.get('in_healthy_range'):
                # a normal value can still sit a little above the comparison; don't give advice meant for high values
                advice = "Within the healthy range, so no action is needed for this value; it only nudges this estimate up."
                if not show_advice:
                    advice = "Within the healthy range; no action needed."
            elif not show_advice:
                advice = ""
            sign = "+" if r['points'] >= 0 else "−"
            note = f" <span style='color:#64748B'>{html.escape(r['note'])}</span>" if r['note'] else ""
            items.append(
                f"<li style='margin-bottom:6px'><strong>{html.escape(r['label'])}</strong> "
                f"<span style='color:{color};font-weight:700'>{sign}{abs(r['points']):.1f} pts</span>."
                f"{note}" + (f"<br><span>{html.escape(advice)}</span>" if advice else "") + "</li>")
        return "<ul style='margin:4px 0 0 0;padding-left:18px'>" + "".join(items) + "</ul>"

    @staticmethod
    def _heading(text: str, color: str = None) -> str:
        style = f" style='color:{color}'" if color else ""
        return f"<div style='margin-top:10px'><strong{style}>{text}</strong></div>"

    def render(self, expl: dict, unit_label: str = "likelihood", reference_label: str = None,
               show_advice: bool = True, define_reference: bool = True) -> str:
        """define_reference=False leaves out the healthy reference's values (sugar 90, BP 115/75, ...)
        when the page states them once for all the cards."""
        risk, avg, ref = expl['risk'] * 100, expl['average'] * 100, expl.get('reference_risk')
        if ref is not None:
            who = html.escape(reference_label or "a healthy person of your age and sex")
            parts = [
                f"<div style='margin-bottom:4px'>{who[0].upper() + who[1:]}"
                f"{f' ({REFERENCE_SUMMARY})' if define_reference else ''}: "
                f"<strong>{ref * 100:.1f}%</strong> &nbsp;→&nbsp; your {unit_label}: <strong>{risk:.1f}%</strong>.</div>"
                f"<div style='color:#64748B;font-size:0.8rem'>The points below explain that difference. "
                f"For context, the average adult in the survey data: {avg:.1f}%.</div>"
            ]
        else:
            who = None
            parts = [
                f"<div style='margin-bottom:8px'>Typical adult in the training data: "
                f"<strong>{avg:.1f}%</strong> &nbsp;→&nbsp; your {unit_label}: "
                f"<strong>{risk:.1f}%</strong>. The factors below explain the difference "
                f"(in percentage points).</div>"
            ]

        groups = expl.get('groups') or {'change': expl['raising'], 'helping': expl['lowering'],
                                        'linked': [], 'fixed': []}
        parts.append(self._heading("What you can change"))
        if groups['change']:
            parts.append(self._rows(groups['change'], 'raising', show_advice))
        elif any(r['points'] > 0 for r in groups['linked']):
            parts.append("<div>None of your values pushes this up directly; the difference comes through "
                         "your diabetes and kidney results below, which depend on values such as blood sugar, "
                         "blood pressure and weight.</div>")
        else:
            parts.append("<div>None of the values you can change is pushing this up by a meaningful amount.</div>")
        if groups['helping']:
            parts.append(self._heading("Already helping:", 'var(--teal-600)'))
            parts.append(self._rows(groups['helping'], 'lowering', show_advice))

        if groups['linked']:
            parts.append(self._heading("Through your other results"))
            parts.append(self._rows(groups['linked'], show_advice=show_advice))

        if who is not None or groups['fixed']:
            parts.append(self._heading("What you can't change"))
            if who is not None:
                parts.append(f"<div>Your age and sex: {who} has <strong>{ref * 100:.1f}%</strong>. "
                             f"That part comes from age and sex alone.</div>")
            if groups['fixed']:
                parts.append(self._rows(groups['fixed'], show_advice=show_advice))

        if expl.get('out_of_range'):
            items = "; ".join(f"{html.escape(r['label'])} ({html.escape(r['note'])})" if r['note']
                              else html.escape(r['label']) for r in expl['out_of_range'])
            parts.append("<div style='margin-top:8px;color:#92400E;font-size:0.85rem'><strong>Outside the "
                         "healthy range, but not counted against you here:</strong> " + items + " These still "
                         "matter for your health. In the survey data many people with this condition were "
                         "already being treated for them, which hides their effect on this estimate.</div>")
        if expl['not_provided']:
            parts.append("<div style='margin-top:8px;color:#92400E;font-size:0.8rem'>Not provided, so not "
                         "used as a reason: " + html.escape(", ".join(expl['not_provided'])) +
                         ". Adding them would make this estimate more specific.</div>")
        return "".join(parts)
