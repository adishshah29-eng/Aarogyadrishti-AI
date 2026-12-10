import html
import os

import yaml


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

    def _rows(self, rows, direction: str, color: str) -> str:
        items = []
        for r in rows:
            advice = self.features.get(r['factor'], {}).get(direction, "")
            if direction == 'raising' and r.get('in_healthy_range'):
                # a normal value can still sit a little above the average adult's; don't give advice meant for high values
                advice = "Within the healthy range, so no action is needed for this value; it only nudges this estimate up."
            sign = "+" if r['points'] >= 0 else "−"
            note = f" <span style='color:#64748B'>{html.escape(r['note'])}</span>" if r['note'] else ""
            items.append(
                f"<li style='margin-bottom:6px'><strong>{html.escape(r['label'])}</strong> "
                f"<span style='color:{color};font-weight:700'>{sign}{abs(r['points']):.1f} pts</span>."
                f"{note}<br><span>{html.escape(advice)}</span></li>")
        return "<ul style='margin:4px 0 0 0;padding-left:18px'>" + "".join(items) + "</ul>"

    def render(self, expl: dict, unit_label: str = "likelihood") -> str:
        parts = [
            f"<div style='margin-bottom:8px'>Typical adult in the training data: "
            f"<strong>{expl['average'] * 100:.1f}%</strong> &nbsp;→&nbsp; your {unit_label}: "
            f"<strong>{expl['risk'] * 100:.1f}%</strong>. The factors below explain the difference "
            f"(in percentage points).</div>"
        ]
        if expl['raising']:
            parts.append("<strong>Pushing it up:</strong>")
            parts.append(self._rows(expl['raising'], 'raising', '#DC2626'))
        else:
            parts.append("<div>Nothing is pushing this up by a meaningful amount.</div>")
        if expl['lowering']:
            parts.append("<div style='margin-top:8px'><strong style='color:var(--teal-600)'>"
                         "Keeping it down:</strong></div>")
            parts.append(self._rows(expl['lowering'], 'lowering', '#0D9488'))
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
