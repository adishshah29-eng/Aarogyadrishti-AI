"""Screening cut-offs (85% recall) and the eight-algorithm comparison. All fast; no full training."""
import json
import os

import numpy as np
import pytest

from src.models import algorithms, common, diabetes_model

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
METRICS = os.path.join(ROOT, "reports", "model_metrics.json")
COMPARISON = os.path.join(ROOT, "reports", "algorithm_comparison.json")

# model -> (metrics key, variant, recall at the app's 25% line from the earlier analysis)
MODELS = {"diabetes": "checkup_safe", "ckd": "checkup_safe", "heart": "chained", "hypertension": "chained"}
RECALL_AT_25 = {"diabetes": 0.55, "ckd": 0.60, "heart": 0.33, "hypertension": 0.87}


def test_screening_threshold_is_highest_cutoff_reaching_target():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.2).astype(int)
    p = np.clip(0.15 + 0.5 * y * rng.random(2000) + 0.2 * rng.random(2000), 0, 1)
    t = common.screening_threshold(y, p, 0.85)
    assert common.operating_point(y, p, t)["recall"] >= 0.85
    higher = np.sort(p[p > t])[0]
    assert common.operating_point(y, p, higher)["recall"] < 0.85


def test_screening_threshold_needs_positive_cases():
    with pytest.raises(ValueError):
        common.screening_threshold(np.zeros(5), np.linspace(0, 1, 5))


def test_operating_point_exact_values():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.6, 0.2, 0.7, 0.3, 0.2, 0.1])
    r = common.operating_point(y, p, 0.5)          # flagged: 0.9 0.8 0.6 0.7
    assert r["confusion"] == [3, 1, 1, 3]          # tn fp fn tp
    assert r["recall"] == 0.75 and r["specificity"] == 0.75
    assert r["ppv"] == 0.75 and r["npv"] == 0.75 and r["flagged"] == 0.5


@pytest.mark.parametrize("name", list(MODELS))
def test_metrics_json_has_screening(name):
    with open(METRICS) as f:
        sc = json.load(f)[name][MODELS[name]]["screening"]
    assert sc["cv"]["recall"] >= 0.85
    assert 0 < sc["threshold"] < 1
    assert sc["bands_test"]["0.25"]["recall"] == pytest.approx(RECALL_AT_25[name], abs=0.01)


@pytest.mark.parametrize("key", list(algorithms.SPECS))
def test_every_algorithm_fits_and_predicts_with_blanks(key):
    df = diabetes_model.load_training_frame().sample(400, random_state=0).reset_index(drop=True)
    assert df["waist_circumference"].isna().any() or df["uric_acid"].isna().any()   # real blanks present
    spec = algorithms.SPECS[key]
    fit_fn, predict_fn = algorithms.make_fit_predict(diabetes_model, spec, None, n_splits=2)
    model_data = fit_fn(df)
    p = predict_fn(model_data, df)
    assert len(p) == len(df) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()


@pytest.mark.skipif(not os.path.exists(COMPARISON), reason="comparison not run yet")
def test_comparison_matches_shipped_xgboost_and_is_complete():
    with open(COMPARISON) as f:
        comp = json.load(f)
    with open(METRICS) as f:
        shipped = json.load(f)
    for name, variant in MODELS.items():
        assert set(algorithms.ALGORITHM_KEYS) <= set(comp[name]), f"{name}: missing algorithms"
        assert comp[name]["xgboost"]["test"]["auc"] == pytest.approx(shipped[name][variant]["test"]["auc"], abs=1e-3)
        for key in algorithms.ALGORITHM_KEYS:
            assert comp[name][key]["screening"]["cv"]["recall"] >= 0.85
