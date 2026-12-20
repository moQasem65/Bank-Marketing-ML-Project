"""Feature engineering shared by the notebook, the Streamlit app and the report build.

The notebook keeps its own copy of these functions so that the executed Phase 1/2
file stays byte-identical; this module is the Phase 3 entry point used by
``app/app.py`` and ``scripts/build_eval_artifacts.py``. The column lists below are
read off the fitted Phase 1/2 pipelines (``feature_names_in_``), so the app feeds
the models exactly the columns they were trained on.
"""
from __future__ import annotations

import pandas as pd

RAW_COLUMNS = [
    'age', 'job', 'marital', 'education', 'default', 'balance', 'housing', 'loan',
    'contact', 'day', 'month', 'duration', 'campaign', 'pdays', 'previous',
    'poutcome', 'y',
]

NUMERIC_COLUMNS = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
CATEGORICAL_COLUMNS = ['job', 'marital', 'education', 'default', 'housing', 'loan',
                       'contact', 'month', 'poutcome']

#: columns each saved pipeline expects, in the order they were trained on
CLF_FEATURES = [
    'age', 'job', 'marital', 'education', 'default', 'balance', 'housing', 'loan',
    'contact', 'day', 'month', 'campaign', 'pdays', 'previous', 'poutcome',
    'was_previously_contacted', 'num_loans', 'contact_intensity',
]
REG_FEATURES = [
    'age', 'job', 'marital', 'education', 'default', 'housing', 'loan', 'pdays',
    'previous', 'poutcome', 'was_previously_contacted', 'num_loans',
]
CLU_FEATURES = [
    'age', 'job', 'marital', 'education', 'default', 'housing', 'loan', 'previous',
    'poutcome', 'was_previously_contacted', 'num_loans',
]

#: raw columns the app must receive before it can build any feature
REQUIRED_RAW = ['age', 'job', 'marital', 'education', 'default', 'balance', 'housing',
                'loan', 'contact', 'day', 'month', 'campaign', 'pdays', 'previous',
                'poutcome']

FEATURES_BY_TASK = {'clf': CLF_FEATURES, 'reg': REG_FEATURES, 'clu': CLU_FEATURES}


def add_common_features(df: pd.DataFrame) -> pd.DataFrame:
    """The two features every task may use."""
    out = df.copy()
    out['was_previously_contacted'] = (out['pdays'] != -1).astype(int)
    out['num_loans'] = (out['housing'].eq('yes').astype(int)
                        + out['loan'].eq('yes').astype(int))
    return out


def add_classification_features(df: pd.DataFrame) -> pd.DataFrame:
    """Common features plus ``contact_intensity`` (current-campaign, pre-call only)."""
    out = add_common_features(df)
    out['contact_intensity'] = out['campaign'] / (out['previous'] + 1)
    return out


def build_features(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Return exactly the columns the saved ``task`` pipeline was trained on.

    ``task`` is one of ``clf`` (predict y), ``reg`` (predict balance) or ``clu``
    (segmentation). Rows are never dropped: imputation lives inside the pipelines.
    """
    if task == 'clf':
        out = add_classification_features(df)
    else:
        out = add_common_features(df)
    missing = [c for c in FEATURES_BY_TASK[task] if c not in out.columns]
    if missing:
        raise KeyError(f'cannot build {task} features, missing raw columns: {missing}')
    return out[FEATURES_BY_TASK[task]]
