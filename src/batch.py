"""Batch-prediction helpers used by ``app/app.py`` and by the smoke tests.

Kept out of the Streamlit file so the crash-proof paths (delimiter detection,
column alignment, missing columns, missing cells, unknown categories, extreme
values, download bytes) can be tested directly, without a browser.
"""
from __future__ import annotations

import csv
import io

import numpy as np
import pandas as pd

from src.features import (CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, REQUIRED_RAW,
                          build_features)


def decode_upload(data: bytes) -> str:
    for enc in ('utf-8-sig', 'utf-8', 'latin-1'):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode('latin-1', errors='replace')


def detect_delimiter(text: str) -> str:
    """Return the delimiter of an uploaded CSV.

    A Sniffer pass first (it understands quotes), then a plain count of the
    candidate delimiters on the header line. ``;`` wins ties because the source
    file of this project is semicolon separated.
    """
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=',;\t|')
        return dialect.delimiter
    except csv.Error:
        pass
    lines = sample.splitlines()
    header = lines[0] if lines else ''
    counts = {sep: header.count(sep) for sep in (';', ',', '\t', '|')}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ','


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case, trim and snake-case headers so ``' Age '`` and ``'age'`` both work."""
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(' ', '_').replace('-', '_')
                   for c in out.columns]
    out = out.loc[:, ~out.columns.duplicated()]
    return out


def parse_upload(data: bytes) -> tuple[pd.DataFrame, str]:
    text = decode_upload(data)
    if not text.strip():
        raise ValueError('The uploaded file is empty.')
    sep = detect_delimiter(text)
    df = pd.read_csv(io.StringIO(text), sep=sep)
    return normalize_columns(df), sep


def check_required_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    missing = [c for c in REQUIRED_RAW if c not in df.columns]
    extra = [c for c in df.columns if c not in REQUIRED_RAW]
    return missing, extra


def coerce_numeric(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Turn numeric columns into numbers; report cells that had to become NaN."""
    out = df.copy()
    report = {}
    for col in NUMERIC_COLUMNS:
        if col not in out.columns:
            continue
        before_na = int(out[col].isna().sum())
        out[col] = pd.to_numeric(out[col], errors='coerce')
        report[col] = int(out[col].isna().sum()) - before_na
    return out, report


def clean_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    out = df.copy()
    changed = 0
    for col in CATEGORICAL_COLUMNS:
        if col not in out.columns:
            continue
        s = out[col].astype('object')
        stripped = s.where(s.isna(), s.astype(str).str.strip().str.lower())
        stripped = stripped.replace({'': np.nan, 'nan': np.nan, 'none': np.nan, 'null': np.nan})
        changed += int((stripped.fillna('~') != s.fillna('~')).sum())
        out[col] = stripped
    return out, changed


def clip_extremes(df: pd.DataFrame, bounds: dict) -> tuple[pd.DataFrame, dict]:
    """Hard guard: clip numeric inputs to the min/max actually observed in training.

    This catches impossible entries (a balance of 999,999, an age of 250) without
    touching legitimate extremes: a real balance of 102,127 is inside the training
    range and is passed through unchanged.
    """
    out = df.copy()
    counts = {}
    for col in [c for c in NUMERIC_COLUMNS if c != 'duration']:
        if col not in out.columns:
            continue
        lo, hi = bounds[col]['min'], bounds[col]['max']
        s = pd.to_numeric(out[col], errors='coerce')
        clipped = s.clip(lower=lo, upper=hi)
        counts[col] = int((s.notna() & (s != clipped)).sum())
        out[col] = clipped
    return out, counts


def flag_extremes(df: pd.DataFrame, bounds: dict) -> dict:
    """Count values outside the 0.5-99.5% band. They are reported, not changed."""
    counts = {}
    for col in [c for c in NUMERIC_COLUMNS if c != 'duration']:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors='coerce')
        counts[col] = int(((s < bounds[col]['lo']) | (s > bounds[col]['hi'])).sum())
    return counts


def unseen_categories(df: pd.DataFrame, levels: dict) -> dict:
    """Count values per categorical column that never appeared in training."""
    out = {}
    for col, allowed in levels.items():
        if col not in df.columns:
            continue
        s = df[col].dropna().astype(str)
        bad = ~s.isin([str(a) for a in allowed])
        out[col] = int(bad.sum())
    return out


def predict_frame(df: pd.DataFrame, models: dict, clf_name: str, reg_name: str) -> pd.DataFrame:
    """Predict on a cleaned raw-column frame. Rows are never dropped."""
    out = df.copy()
    clf = models[f'clf_{clf_name}']
    reg = models[f'reg_{reg_name}']
    clu = models['cluster']

    p = clf.predict_proba(build_features(df, 'clf'))[:, 1]
    out['subscribed_prediction'] = np.where(p >= 0.5, 'yes', 'no')
    out['subscribe_probability'] = np.round(p, 4)
    out['predicted_balance_eur'] = np.round(reg.predict(build_features(df, 'reg')), 2)
    out['segment_cluster'] = clu.predict(build_features(df, 'clu')).astype(int)
    return out


def metrics_at_threshold(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(len(y_true), 1)
    return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'precision': precision, 'recall': recall, 'specificity': specificity,
            'f1': f1, 'accuracy': accuracy,
            'balanced_accuracy': 0.5 * (recall + specificity),
            'predicted_positive': int(pred.sum()), 'n': int(len(y_true))}


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode('utf-8')
