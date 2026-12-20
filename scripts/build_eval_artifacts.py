"""Phase 3 helper: cache per-model evaluation predictions and the baseline models.

Why this exists
---------------
The Streamlit app has to do three things that the Phase 1/2 artifacts do not cover:

1. let the user pick a *different* trained classifier/regressor (not only the
   selected XGBoost), and
2. drive the Bonus 3 decision-threshold slider over real evaluation data, and
3. do both without retraining anything at click time.

So this script fits the four baseline estimators from section 7 of the notebook on
the same training split (``reports/tables/train_index.npy``), stores each fitted
pipeline in ``saved_models/phase3/``, and stores out-of-fold probabilities on the
training split (the *validation* view) plus probabilities on the held-out test
split (a *reference* view, already reported once in Phase 2).

Validation probabilities come from 5-fold cross-validation on the training split
only, so exploring a threshold on them is a validation exercise. The held-out
column exists so the slider can also be inspected on test data, exactly as the
brief asks, but the report and the app both say the production threshold must be
chosen on validation, never on the test split.

Run from the project root:

    python scripts/build_eval_artifacts.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, r2_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bank_prep import QuantileClipper, unknown_to_nan  # noqa: E402,F401  (pickle deps)
from src.features import build_features  # noqa: E402

RANDOM_STATE = 42
DATA = ROOT / 'data' / 'bank-full.csv'
TABLES = ROOT / 'reports' / 'tables'
EVAL = ROOT / 'reports' / 'eval'
MODELS = ROOT / 'saved_models' / 'phase3'


def clf_estimators() -> dict:
    """The exact baseline estimators of notebook section 7.2."""
    return {
        'LogisticRegression': LogisticRegression(max_iter=1000, n_jobs=1),
        'DecisionTreeClassifier': DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE),
        'AdaBoostClassifier': AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
            n_estimators=80, random_state=RANDOM_STATE),
        'XGBoostClassifier': XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.9,
            colsample_bytree=0.9, tree_method='hist', n_jobs=1,
            random_state=RANDOM_STATE, verbosity=0, eval_metric='logloss'),
    }


def reg_estimators() -> dict:
    """The exact baseline estimators of notebook section 7.1."""
    return {
        'LinearRegression': LinearRegression(),
        'DecisionTreeRegressor': DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE),
        'AdaBoostRegressor': AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=4, random_state=RANDOM_STATE),
            n_estimators=80, random_state=RANDOM_STATE),
        'XGBoostRegressor': XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.9,
            colsample_bytree=0.9, tree_method='hist', n_jobs=1,
            random_state=RANDOM_STATE, verbosity=0),
    }


def build_preprocessor_for(X: pd.DataFrame) -> Pipeline:
    """Same ColumnTransformer recipe as the notebook (unknown kept as a category)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline as P
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    ct = ColumnTransformer(
        [('num', P([('impute', SimpleImputer(strategy='median')),
                    ('scale', StandardScaler())]), num),
         ('cat', P([('impute', SimpleImputer(strategy='most_frequent')),
                    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat)],
        remainder='drop', sparse_threshold=0)
    return ct


def main() -> None:
    t0 = time.time()
    EVAL.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(DATA, sep=';')
    y_clf = (raw['y'] == 'yes').astype(int)
    y_reg = raw['balance'].astype(float)

    idx_train = pd.Index(np.load(TABLES / 'train_index.npy'))
    idx_test = pd.Index(np.load(TABLES / 'test_index.npy'))
    assert len(idx_train) + len(idx_test) == len(raw)
    assert not set(idx_train) & set(idx_test)

    X_clf = build_features(raw, 'clf')
    X_reg = build_features(raw, 'reg')

    Xtr_c, Xte_c = X_clf.loc[idx_train], X_clf.loc[idx_test]
    ytr_c, yte_c = y_clf.loc[idx_train], y_clf.loc[idx_test]
    Xtr_r, Xte_r = X_reg.loc[idx_train], X_reg.loc[idx_test]
    ytr_r, yte_r = y_reg.loc[idx_train], y_reg.loc[idx_test]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    store: dict[str, np.ndarray] = {
        'y_val': ytr_c.to_numpy(),
        'y_test': yte_c.to_numpy(),
    }
    metrics: dict[str, dict] = {'classification': {}, 'regression': {},
                                'splits': {'validation_rows': int(len(idx_train)),
                                           'test_rows': int(len(idx_test)),
                                           'cv_folds': 5, 'random_state': RANDOM_STATE}}

    for name, est in clf_estimators().items():
        pipe = Pipeline([('prep', build_preprocessor_for(Xtr_c)), ('model', est)])
        print(f'[clf] {name}: out-of-fold probabilities ...', flush=True)
        oof = cross_val_predict(pipe, Xtr_c, ytr_c, cv=cv, method='predict_proba',
                                n_jobs=1)[:, 1]
        print(f'[clf] {name}: fitting on the full training split ...', flush=True)
        pipe.fit(Xtr_c, ytr_c)
        test = pipe.predict_proba(Xte_c)[:, 1]
        joblib.dump(pipe, MODELS / f'clf_{name}.pkl')
        store[f'val_{name}'] = oof
        store[f'test_{name}'] = test
        metrics['classification'][name] = {
            'validation_roc_auc': float(roc_auc_score(ytr_c, oof)),
            'validation_pr_auc': float(average_precision_score(ytr_c, oof)),
            'validation_f1_at_050': float(f1_score(ytr_c, (oof >= 0.5).astype(int))),
            'test_roc_auc': float(roc_auc_score(yte_c, test)),
            'test_pr_auc': float(average_precision_score(yte_c, test)),
            'test_f1_at_050': float(f1_score(yte_c, (test >= 0.5).astype(int))),
        }
        print('   ', metrics['classification'][name], flush=True)

    for name, est in reg_estimators().items():
        pipe = Pipeline([('prep', build_preprocessor_for(Xtr_r)), ('model', est)])
        print(f'[reg] {name}: fitting ...', flush=True)
        pipe.fit(Xtr_r, ytr_r)
        joblib.dump(pipe, MODELS / f'reg_{name}.pkl')
        pred = pipe.predict(Xte_r)
        metrics['regression'][name] = {
            'test_rmse': float(np.sqrt(np.mean((yte_r - pred) ** 2))),
            'test_mae': float(np.mean(np.abs(yte_r - pred))),
            'test_r2': float(r2_score(yte_r, pred)),
        }
        print('   ', metrics['regression'][name], flush=True)

    # The Phase 2 selected (tuned) classifier is the production model. Cache its
    # probabilities too, so the app can offer it next to the four baselines and the
    # threshold slider can use it. Out-of-fold scores come from refitting clones on
    # the training folds; the test scores come from the pipeline that was fitted on
    # the training split only.
    print('[clf] XGBoostTuned (Phase 2 selection): out-of-fold probabilities ...', flush=True)
    tuned = joblib.load(ROOT / 'saved_models' / 'best_classifier.pkl')
    oof = cross_val_predict(tuned, Xtr_c, ytr_c, cv=cv, method='predict_proba', n_jobs=1)[:, 1]
    test = tuned.predict_proba(Xte_c)[:, 1]
    joblib.dump(tuned, MODELS / 'clf_XGBoostTuned.pkl')
    store['val_XGBoostTuned'] = oof
    store['test_XGBoostTuned'] = test
    metrics['classification']['XGBoostTuned'] = {
        'validation_roc_auc': float(roc_auc_score(ytr_c, oof)),
        'validation_pr_auc': float(average_precision_score(ytr_c, oof)),
        'validation_f1_at_050': float(f1_score(ytr_c, (oof >= 0.5).astype(int))),
        'test_roc_auc': float(roc_auc_score(yte_c, test)),
        'test_pr_auc': float(average_precision_score(yte_c, test)),
        'test_f1_at_050': float(f1_score(yte_c, (test >= 0.5).astype(int))),
    }
    print('   ', metrics['classification']['XGBoostTuned'], flush=True)

    np.savez_compressed(EVAL / 'clf_predictions.npz', **store)
    with open(EVAL / 'model_metrics.json', 'w') as fh:
        json.dump(metrics, fh, indent=2)

    print(f'done in {time.time() - t0:.1f}s')
    print('wrote', EVAL / 'clf_predictions.npz', (EVAL / 'clf_predictions.npz').stat().st_size // 1024, 'KB')
    print('wrote', len(list(MODELS.glob("*.pkl"))), 'models in', MODELS)


if __name__ == '__main__':
    main()
