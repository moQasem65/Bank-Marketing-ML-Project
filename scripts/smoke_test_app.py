"""Smoke tests for the Phase 3 app.

Two layers:

* ``pure`` - the crash-proof batch helpers in ``src/batch.py`` are exercised on
  real bytes: comma and semicolon files, the messy sample, a file with a missing
  required column, an empty file, extreme values, unseen categories, all-missing
  rows, and the CSV export round trip.
* ``ui`` - the real Streamlit script is executed with ``AppTest`` so every tab
  runs: EDA charts, the single-record form, the threshold slider, model and
  split switches, and the experiment tables.

Run from the project root:

    python scripts/smoke_test_app.py
"""
from __future__ import annotations

import io
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bank_prep import QuantileClipper, unknown_to_nan  # noqa: E402,F401
from src.batch import (check_required_columns, clean_categoricals, clip_extremes,  # noqa: E402
                       coerce_numeric, detect_delimiter, flag_extremes, metrics_at_threshold,
                       parse_upload, predict_frame, to_csv_bytes, unseen_categories)
from src.features import build_features  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        detail = fn()
        RESULTS.append((name, True, str(detail)))
        print(f'PASS  {name}: {detail}', flush=True)
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, False, f'{type(exc).__name__}: {exc}'))
        print(f'FAIL  {name}: {type(exc).__name__}: {exc}', flush=True)
        traceback.print_exc()


def main() -> int:
    # ------------------------------------------------------------------ setup
    import joblib
    models_dir = ROOT / 'saved_models'
    m = {
        'clf_XGBoostClassifier': joblib.load(models_dir / 'phase3' / 'clf_XGBoostClassifier.pkl'),
        'reg_XGBoostRegressor': joblib.load(models_dir / 'phase3' / 'reg_XGBoostRegressor.pkl'),
        'cluster': joblib.load(models_dir / 'clustering_model.pkl'),
    }
    clean_bytes = (ROOT / 'sample_data' / 'sample_clean.csv').read_bytes()
    messy_bytes = (ROOT / 'sample_data' / 'sample_messy.csv').read_bytes()
    clean_df = pd.read_csv(ROOT / 'sample_data' / 'sample_clean.csv')
    semi_bytes = clean_df.to_csv(index=False, sep=';').encode('utf-8')

    raw = pd.read_csv(ROOT / 'data' / 'bank-full.csv', sep=';')
    bounds = {c: {'min': float(pd.to_numeric(raw[c], errors='coerce').min()),
                  'max': float(pd.to_numeric(raw[c], errors='coerce').max()),
                  'lo': float(pd.to_numeric(raw[c], errors='coerce').quantile(0.005)),
                  'hi': float(pd.to_numeric(raw[c], errors='coerce').quantile(0.995))}
              for c in ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']}
    levels = {c: sorted(raw[c].dropna().unique().tolist())
              for c in ['job', 'marital', 'education', 'default', 'housing', 'loan',
                        'contact', 'month', 'poutcome']}

    # ------------------------------------------------------------- pure layer
    def t_clean_comma():
        df, sep = parse_upload(clean_bytes)
        assert sep == ',', sep
        assert len(df) == 20, len(df)
        assert 'y' in df.columns
        out = predict_frame(df, m, 'XGBoostClassifier', 'XGBoostRegressor')
        assert len(out) == 20
        assert out['subscribe_probability'].between(0, 1).all()
        return f'20 rows, sep={sep!r}, 20 predictions, mean p={out["subscribe_probability"].mean():.3f}'

    def t_messy_comma():
        df, sep = parse_upload(messy_bytes)
        assert sep == ',', sep
        missing, extra = check_required_columns(df)
        assert not missing, missing
        clean, _ = coerce_numeric(df)
        clean, _ = clean_categoricals(clean)
        clean, _ = clip_extremes(clean, bounds)
        out = predict_frame(clean, m, 'XGBoostClassifier', 'XGBoostRegressor')
        assert len(out) == 20
        assert out['subscribe_probability'].notna().all()
        return f'20 rows, shuffled columns, {int(df.isna().sum().sum())} blank cells, all scored'

    def t_semicolon():
        df, sep = parse_upload(semi_bytes)
        assert sep == ';', sep
        out = predict_frame(df, m, 'XGBoostClassifier', 'XGBoostRegressor')
        assert len(out) == 20
        return f'delimiter auto-detected as {sep!r}, 20 predictions'

    def t_semicolon_messy():
        messy_df = pd.read_csv(ROOT / 'sample_data' / 'sample_messy.csv')
        data = messy_df.to_csv(index=False, sep=';').encode()
        df, sep = parse_upload(data)
        assert sep == ';'
        clean, _ = coerce_numeric(df)
        clean, _ = clean_categoricals(clean)
        clean, _ = clip_extremes(clean, bounds)
        out = predict_frame(clean, m, 'XGBoostClassifier', 'XGBoostRegressor')
        assert len(out) == 20
        return 'semicolon messy file scored without error'

    def t_missing_column():
        df = clean_df.drop(columns=['job'])
        data = df.to_csv(index=False).encode()
        parsed, sep = parse_upload(data)
        missing, extra = check_required_columns(parsed)
        assert missing == ['job'], missing
        return f'missing column detected before any model call: {missing}'

    def t_two_missing_columns():
        df = clean_df.drop(columns=['job', 'poutcome', 'marital'])
        parsed, _ = parse_upload(df.to_csv(index=False).encode())
        missing, _ = check_required_columns(parsed)
        assert set(missing) == {'job', 'poutcome', 'marital'}, missing
        return f'3 missing columns reported: {missing}'

    def t_empty_file():
        try:
            parse_upload(b'')
        except ValueError as exc:
            return f'empty upload rejected with a message: {exc}'
        raise AssertionError('empty upload did not raise')

    def t_extremes():
        df = clean_df.copy()
        df.loc[0, 'balance'] = 999_999
        df.loc[1, 'balance'] = -50_000
        df.loc[2, 'age'] = 250
        clean, _ = coerce_numeric(df)
        clean, clipped = clip_extremes(clean, bounds)
        assert clipped['balance'] == 2 and clipped['age'] == 1, clipped
        assert clean.loc[0, 'balance'] == bounds['balance']['max']
        assert clean.loc[2, 'age'] == bounds['age']['max']
        extreme = flag_extremes(clean, bounds)
        out = predict_frame(clean, m, 'XGBoostClassifier', 'XGBoostRegressor')
        assert out['subscribe_probability'].notna().all()
        return (f'impossible values clipped to the training range ({sum(clipped.values())} cells), '
                f'{sum(extreme.values())} legitimate extremes flagged but kept, 20 rows scored')

    def t_legit_extreme_untouched():
        df = clean_df.copy()
        real_max = float(pd.to_numeric(raw['balance'], errors='coerce').max())
        df.loc[0, 'balance'] = real_max
        clean, _ = coerce_numeric(df)
        clean, clipped = clip_extremes(clean, bounds)
        assert clipped['balance'] == 0, clipped
        assert clean.loc[0, 'balance'] == real_max
        return f'a real balance of {real_max:,.0f} EUR passes through unchanged'

    def t_unknown_categories():
        df = clean_df.copy()
        df.loc[0, 'job'] = 'astronaut'
        df.loc[1, 'education'] = 'doctorate'
        clean, changed = clean_categoricals(df)
        unseen = unseen_categories(clean, levels)
        assert unseen['job'] >= 1 and unseen['education'] >= 1, unseen
        out = predict_frame(clean, m, 'XGBoostClassifier', 'XGBoostRegressor')
        assert out['subscribe_probability'].notna().all()
        return f'unseen values counted {unseen["job"] + unseen["education"]}, encoding ignored them'

    def t_all_missing_row():
        df = clean_df.head(3).copy()
        for c in df.columns:
            if c != 'y':
                df.loc[0, c] = np.nan
        out = predict_frame(df, m, 'XGBoostClassifier', 'XGBoostRegressor')
        assert out['subscribe_probability'].notna().all()
        return f'row of pure NaN imputed inside the pipeline, p={out["subscribe_probability"].iloc[0]:.3f}'

    def t_text_in_numeric():
        df = clean_df.head(3).copy()
        df['balance'] = df['balance'].astype(object)
        df.loc[0, 'balance'] = 'not a number'
        clean, report = coerce_numeric(df)
        assert report['balance'] == 1, report
        clean, _ = clean_categoricals(clean)
        clean, _ = clip_extremes(clean, bounds)
        out = predict_frame(clean, m, 'XGBoostClassifier', 'XGBoostRegressor')
        assert out['subscribe_probability'].notna().all()
        return 'text in a numeric column coerced to NaN and imputed'

    def t_download():
        df, _ = parse_upload(clean_bytes)
        out = predict_frame(df, m, 'XGBoostClassifier', 'XGBoostRegressor')
        payload = to_csv_bytes(out)
        back = pd.read_csv(io.BytesIO(payload))
        assert len(back) == 20
        for col in ['subscribed_prediction', 'subscribe_probability',
                    'predicted_balance_eur', 'segment_cluster']:
            assert col in back.columns, col
        return f'export re-read: {len(back)} rows x {back.shape[1]} cols, {len(payload) / 1024:.1f} KB'

    def t_threshold_metrics():
        z = np.load(ROOT / 'reports' / 'eval' / 'clf_predictions.npz')
        y, p = z['y_val'], z['val_XGBoostClassifier']
        lo = metrics_at_threshold(y, p, 0.30)
        mid = metrics_at_threshold(y, p, 0.50)
        hi = metrics_at_threshold(y, p, 0.80)
        assert lo['recall'] > mid['recall'] > hi['recall']
        assert lo['precision'] < mid['precision'] < hi['precision']
        for k in (lo, mid, hi):
            assert k['tp'] + k['fp'] + k['tn'] + k['fn'] == k['n']
        return (f'threshold 0.30/0.50/0.80 -> recall {lo["recall"]:.3f}/{mid["recall"]:.3f}/'
                f'{hi["recall"]:.3f}, precision {lo["precision"]:.3f}/{mid["precision"]:.3f}/'
                f'{hi["precision"]:.3f}')

    def t_single_row():
        row = pd.DataFrame([{
            'age': 41, 'job': 'technician', 'marital': 'married', 'education': 'secondary',
            'default': 'no', 'balance': 1200, 'housing': 'yes', 'loan': 'no',
            'contact': 'cellular', 'day': 15, 'month': 'may', 'duration': 0,
            'campaign': 2, 'pdays': -1, 'previous': 0, 'poutcome': 'unknown'}])
        proba = float(m['clf_XGBoostClassifier'].predict_proba(build_features(row, 'clf'))[:, 1][0])
        seg = int(m['cluster'].predict(build_features(row, 'clu'))[0])
        assert 0 <= proba <= 1 and 0 <= seg <= 3
        return f'p={proba:.3f}, cluster={seg}'

    for name, fn in [
        ('batch: clean comma CSV', t_clean_comma),
        ('batch: messy comma CSV', t_messy_comma),
        ('batch: semicolon CSV', t_semicolon),
        ('batch: semicolon messy CSV', t_semicolon_messy),
        ('batch: missing required column', t_missing_column),
        ('batch: three missing columns', t_two_missing_columns),
        ('batch: empty upload', t_empty_file),
        ('batch: extreme values', t_extremes),
        ('batch: legitimate extreme untouched', t_legit_extreme_untouched),
        ('batch: unknown categories', t_unknown_categories),
        ('batch: all-missing row', t_all_missing_row),
        ('batch: text in numeric column', t_text_in_numeric),
        ('batch: CSV export round trip', t_download),
        ('bonus 3: threshold metrics', t_threshold_metrics),
        ('single record: model scoring', t_single_row),
    ]:
        check(name, fn)

    # --------------------------------------------------------------- ui layer
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / 'app' / 'app.py'), default_timeout=240)

    def t_app_runs():
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        return f'{len(at.tabs)} tab groups, {len(at.metric)} metrics, {len(at.dataframe)} tables, 0 exceptions'

    def t_threshold_slider():
        before = {m.label: m.value for m in at.metric}
        at.slider(key='thr_value').set_value(0.30).run()
        assert not at.exception, [e.value for e in at.exception]
        after = {m.label: m.value for m in at.metric}
        assert before['Recall'] != after['Recall'], (before.get('Recall'), after.get('Recall'))
        assert before['Precision'] != after['Precision']
        return (f'Recall {before["Recall"]} -> {after["Recall"]}, '
                f'Precision {before["Precision"]} -> {after["Precision"]}')

    def t_model_switch():
        at.selectbox(key='thr_model').set_value('LogisticRegression').run()
        assert not at.exception, [e.value for e in at.exception]
        metrics = {m.label: m.value for m in at.metric}
        return f'LogisticRegression: precision {metrics["Precision"]}, recall {metrics["Recall"]}'

    def t_split_switch():
        at.selectbox(key='thr_split').set_value('Held-out test (reference only)').run()
        assert not at.exception, [e.value for e in at.exception]
        metrics = {m.label: m.value for m in at.metric}
        return f'test view: flagged YES = {metrics["Flagged as YES"]}'

    def t_experiment_switch():
        for exp in ['E01 - missing values: "unknown" as a category vs imputation',
                    'E06 - default vs tuned hyperparameters (RandomizedSearchCV)',
                    'E09 - K-Means++ vs hierarchical Ward']:
            at.selectbox(key='exp_select').set_value(exp).run()
            assert not at.exception, [e.value for e in at.exception]
        return 'E01, E06 and E09 tables all rendered'

    def t_single_form():
        at.number_input(key='single_age').set_value(67).run()
        at.number_input(key='single_balance').set_value(2400).run()
        at.selectbox(key='single_job').set_value('retired').run()
        at.selectbox(key='single_poutcome').set_value('success').run()
        at.button(key='single_submit').click().run()
        assert not at.exception, [e.value for e in at.exception]
        labels = {m.label: m.value for m in at.metric}
        assert 'Term-deposit subscription' in labels, list(labels)
        return (f'retired client with prior success -> {labels["Term-deposit subscription"]}, '
                f'{labels["Estimated yearly balance"]}, {labels["Segment"]}')

    def t_batch_selectors():
        at.selectbox(key='batch_clf').set_value('AdaBoostClassifier').run()
        at.selectbox(key='batch_reg').set_value('LinearRegression').run()
        assert not at.exception, [e.value for e in at.exception]
        return 'batch model selectors switch without error'

    for name, fn in [
        ('ui: full app run', t_app_runs),
        ('ui: bonus 3 threshold slider', t_threshold_slider),
        ('ui: threshold model switch', t_model_switch),
        ('ui: threshold split switch', t_split_switch),
        ('ui: experiment tables', t_experiment_switch),
        ('ui: single-record form submit', t_single_form),
        ('ui: batch model selectors', t_batch_selectors),
    ]:
        check(name, fn)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    print(f'\n{passed}/{len(RESULTS)} checks passed, {failed} failed')
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
