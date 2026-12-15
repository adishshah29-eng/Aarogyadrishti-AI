"""
Shared recipe for the two downstream (chained) models, Heart Disease and
Hypertension. Both consume the upstream ``diabetes_risk`` and ``ckd_risk``
scores as features; this module keeps their training, evaluation and
prediction code in one place.
"""
import functools
import os

import pandas as pd

from src.models import common
from src.models.upstream import UPSTREAM_FEATURES, add_upstream_risks, ensure_upstream


class ChainedRecipe:
    def __init__(self, name, data_csv, target, raw_features, engineered, chained_engineered,
                 monotone, params, engineer, engineer_chained):
        self.name = name
        self.data_csv = data_csv
        self.target = target
        self.raw_features = list(raw_features)
        self.engineered = list(engineered)
        self.chained_engineered = list(chained_engineered)
        self.features = self.raw_features + self.engineered + UPSTREAM_FEATURES + self.chained_engineered
        self.isolated_features = self.raw_features + self.engineered
        assert len(monotone) == len(self.features), "one monotone flag per chained feature"
        self.monotone = tuple(monotone)
        self.isolated_monotone = self.monotone[:len(self.isolated_features)]
        self.params = {**params, 'monotone_constraints': self.monotone}
        self.engineer = engineer
        self.engineer_chained = engineer_chained
        self._derived = set(self.engineered + self.chained_engineered + UPSTREAM_FEATURES)

    # ── data ──
    def load_training_frame(self) -> pd.DataFrame:
        """Training data with leak-free (cross-fitted) upstream risks."""
        mtimes = tuple(os.path.getmtime(common.model_path(n)) for n in ("diabetes", "ckd"))
        return _training_frame_cached(self.data_csv, mtimes).copy()

    def _raw_needed(self, features):
        return list(dict.fromkeys(self.raw_features + [f for f in features if f not in self._derived]))

    def design_matrix(self, df: pd.DataFrame, fills: dict, features) -> pd.DataFrame:
        if any(f in UPSTREAM_FEATURES or f in self.chained_engineered for f in features):
            df = ensure_upstream(df)
        df = common.prepare_raw(df, self._raw_needed(features), fills)
        df = self.engineer(df)
        if any(f in self.chained_engineered for f in features):
            df = self.engineer_chained(df)
        return df[features].astype(float)

    # ── fit / predict ──
    def fit(self, train_df: pd.DataFrame, features=None, monotone=None, params=None) -> dict:
        features = list(features or self.features)
        params = dict(params or self.params)
        if monotone is not None:
            params['monotone_constraints'] = tuple(monotone)
        elif features != self.features:
            params.pop('monotone_constraints', None)
        fills = common.fill_values_for(train_df, self._raw_needed(features))
        X = self.design_matrix(train_df, fills, features)
        y = train_df[self.target].astype(int)
        model, calibrator = common.fit_calibrated(X, y, params)
        return {'model': model, 'calibrator': calibrator, 'features': features,
                'raw_features': self.raw_features, 'fill_values': fills,
                'prevalence': float(y.mean()), 'n_train': int(len(y))}

    def predict_frame(self, model_data: dict, df: pd.DataFrame):
        X = self.design_matrix(df, model_data['fill_values'], model_data['features'])
        return common.predict_calibrated(model_data['model'], model_data['calibrator'], X)

    def train_and_evaluate(self, extra_variants: dict = None) -> dict:
        """CV on the 80% train split for the shipped (chained) model, the
        isolated ablation (same params, same monotonic constraints minus the
        three chained features — so the delta measures chaining alone) and any
        extra comparison variants; locked 20% test for the shipped recipe; then
        the final model on all rows."""
        title = self.name.title()
        df = self.load_training_frame()
        train_idx, _ = common.locked_split(df[self.target])
        train_df = df.iloc[train_idx]

        variants = {
            'chained': lambda d: self.fit(d),
            'isolated': lambda d: self.fit(d, features=self.isolated_features,
                                           monotone=self.isolated_monotone),
        }
        for vname, feats in (extra_variants or {}).items():
            variants[vname] = (lambda f: (lambda d: self.fit(d, features=f)))(feats)

        results = {}
        cv_probs = {}
        for vname, fit_fn in variants.items():
            print(f"{title} — {vname}: 5-fold CV on the 80% train split...")
            cv, cv_probs[vname] = common.cross_validate(train_df, self.target, fit_fn, self.predict_frame)
            results[vname] = {'cv': cv}
        print(f"{title} — chained: locked 20% test split...")
        test, y_test, test_probs, _ = common.holdout(df, self.target, lambda d: self.fit(d), self.predict_frame)
        results['chained']['test'] = test
        results['chained']['screening'] = common.screening_report(
            train_df[self.target].to_numpy(), cv_probs['chained'], y_test, test_probs)
        common.print_screening(title, results['chained']['screening'])

        for vname, r in results.items():
            m = r['cv']
            print(f"  {vname:9s} CV  AUC={m['auc']:.4f}  Brier={m['brier']:.4f} "
                  f"(baseline {m['brier_baseline']:.4f})  mean predicted={m['mean_predicted']:.3f} "
                  f"vs actual {m['prevalence']:.3f}")
        m = results['chained']['test']
        print(f"  chained   TEST AUC={m['auc']:.4f}  Brier={m['brier']:.4f}")
        d_auc = results['chained']['cv']['auc'] - results['isolated']['cv']['auc']
        print(f"  Chaining delta (CV AUC, chained - isolated): {d_auc:+.4f}")

        path = common.save_model(self.name, self.fit(df))
        print(f"Saved {path}")
        return results

    # ── shipped-model interface ──
    def load(self) -> dict:
        return common.load_model(self.name)

    def predict_risk(self, patient) -> float:
        return common.single_risk(self.predict_frame(self.load(), common.to_frame(patient)))

    def predict_risk_batch(self, patient_df: pd.DataFrame, out_col: str) -> pd.DataFrame:
        df = patient_df.copy()
        probs = self.predict_frame(self.load(), df)
        ids = df['patient_id'].to_numpy() if 'patient_id' in df.columns else range(len(df))
        return pd.DataFrame({'patient_id': ids, out_col: probs})


@functools.lru_cache(maxsize=4)
def _training_frame_cached(data_csv: str, _upstream_mtimes) -> pd.DataFrame:
    if not os.path.exists(data_csv):
        raise FileNotFoundError(f"{data_csv} not found; build it first (see scripts/).")
    return add_upstream_risks(pd.read_csv(data_csv), crossfit=True)
