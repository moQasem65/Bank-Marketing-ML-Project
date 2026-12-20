"""Bank Marketing - Phase 3 Streamlit application.

Run from the project root:

    streamlit run app/app.py

The file is organised top to bottom:
  1. bootstrap (paths + the ``src.bank_prep`` import that the pickles need)
  2. cached loaders (data, models, evaluation probabilities, report tables)
  3. pure helpers for the batch path (delimiter detection, column alignment,
     validation, coercion, clipping, prediction) - imported by the smoke tests
  4. four tabs: Overview & EDA / Single prediction / Batch prediction /
     Model comparison & bonus challenges
"""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------- #
# 1. Bootstrap. The pickles were written with classes from src.bank_prep, so the
#    project root has to be importable and that module imported *before* any
#    joblib.load call. Without this every .pkl raises ModuleNotFoundError.
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bank_prep import QuantileClipper, unknown_to_nan  # noqa: E402,F401
from src.features import (CATEGORICAL_COLUMNS, CLF_FEATURES, CLU_FEATURES,  # noqa: E402
                          NUMERIC_COLUMNS, REG_FEATURES, REQUIRED_RAW,
                          build_features)

DATA = ROOT / 'data' / 'bank-full.csv'
MODELS = ROOT / 'saved_models'
MODELS3 = MODELS / 'phase3'
TABLES = ROOT / 'reports' / 'tables'
FIGURES = ROOT / 'reports' / 'figures'
EVAL = ROOT / 'reports' / 'eval'

SELECTED_CLF = 'XGBoostTuned'           # the tuned model selected in Phase 2 (best validation ROC-AUC)
SELECTED_REG = 'XGBoostRegressor'
CLF_MODEL_LABELS = {
    'XGBoostTuned': 'XGBoost (tuned, selected in Phase 2)',
    'XGBoostClassifier': 'XGBoost (baseline, 200 trees)',
    'AdaBoostClassifier': 'AdaBoost (80 trees on depth-4 stumps)',
    'LogisticRegression': 'Logistic regression',
    'DecisionTreeClassifier': 'Decision tree (depth 8)',
}
REG_MODEL_LABELS = {
    'XGBoostRegressor': 'XGBoost (baseline, 200 trees)',
    'AdaBoostRegressor': 'AdaBoost (80 trees)',
    'DecisionTreeRegressor': 'Decision tree (depth 8)',
    'LinearRegression': 'Linear regression',
}
# The tuned Phase 2 model is the production classifier and the default in every
# selector; the four baseline estimators are offered next to it for comparison.
PRODUCTION_MODEL_FILE = MODELS / 'best_classifier.pkl'

EXPERIMENTS = {
    'E01 - missing values: "unknown" as a category vs imputation': ['t11_e01_missing_regression.csv',
                                                                    't12_e01_missing_classification.csv'],
    'E02 - outliers: clip the 1-99% tails vs retain extremes': ['t13_e02_outliers_regression.csv',
                                                                't14_e02_outliers_classification.csv'],
    'E03 - scaling: none vs StandardScaler vs MinMaxScaler': ['t15_e03_scaling_regression.csv',
                                                              't16_e03_scaling_classification.csv'],
    'E04 - original vs engineered features': ['t17_e04_engineered_regression.csv',
                                              't18_e04_engineered_classification.csv'],
    'E05 - without PCA vs with PCA (95% variance)': ['t19_e05_pca_regression.csv',
                                                     't20_e05_pca_classification.csv'],
    'E06 - default vs tuned hyperparameters (RandomizedSearchCV)': ['t21_e06_tuning_regression.csv',
                                                                   't22_e06_tuning_classification.csv'],
    'E07 - a single decision tree vs AdaBoost on top of it': ['t23_e07_tree_vs_adaboost_regression.csv',
                                                              't24_e07_tree_vs_adaboost_classification.csv'],
    'E08 - K-Means: k scan, random init vs k-means++': ['t05_e08_kmeans_scan.csv',
                                                        't06_e08_init_comparison.csv'],
    'E09 - K-Means++ vs hierarchical Ward': ['t07_e09_hierarchical_comparison.csv'],
}

st.set_page_config(page_title='Bank Marketing - ML System', page_icon='🏦',
                   layout='wide', initial_sidebar_state='expanded')


# --------------------------------------------------------------------------- #
# 2. Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA, sep=';')


@st.cache_resource(show_spinner='Loading models ...')
def load_models() -> dict:
    models = {
        'clf_production': joblib.load(PRODUCTION_MODEL_FILE),
        'reg_production': joblib.load(MODELS / 'best_regressor.pkl'),
        'cluster': joblib.load(MODELS / 'clustering_model.pkl'),
        'preprocessor': joblib.load(MODELS / 'preprocessor_pipeline.pkl'),
    }
    for name in CLF_MODEL_LABELS:
        models[f'clf_{name}'] = joblib.load(MODELS3 / f'clf_{name}.pkl')
    for name in REG_MODEL_LABELS:
        models[f'reg_{name}'] = joblib.load(MODELS3 / f'reg_{name}.pkl')
    return models


@st.cache_data(show_spinner=False)
def load_eval() -> dict:
    with np.load(EVAL / 'clf_predictions.npz') as z:
        return {k: z[k] for k in z.files}


@st.cache_data(show_spinner=False)
def load_eval_metrics() -> dict:
    with open(EVAL / 'model_metrics.json') as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


@st.cache_data(show_spinner=False)
def training_bounds() -> dict:
    """Ranges used for input validation and for clipping extreme batch values."""
    raw = load_raw()
    out = {}
    for col in NUMERIC_COLUMNS:
        s = pd.to_numeric(raw[col], errors='coerce')
        out[col] = {
            'min': float(s.min()), 'max': float(s.max()),
            'lo': float(s.quantile(0.005)), 'hi': float(s.quantile(0.995)),
            'median': float(s.median()),
        }
    return out


@st.cache_data(show_spinner=False)
def category_levels() -> dict:
    raw = load_raw()
    return {c: sorted(raw[c].dropna().unique().tolist()) for c in CATEGORICAL_COLUMNS}


@st.cache_data(show_spinner=False)
def cluster_profiles() -> pd.DataFrame:
    return read_table('t08_cluster_profiles.csv')


@st.cache_data(show_spinner=False)
def eda_frame() -> pd.DataFrame:
    raw = load_raw()
    raw['subscribed'] = (raw['y'] == 'yes').astype(int)
    return raw


# --------------------------------------------------------------------------- #
# 3. Pure helpers live in src/batch.py so the smoke tests can call them without
#    a browser. They cover the crash-proof paths of the batch tab.
# --------------------------------------------------------------------------- #
from src.batch import (check_required_columns, clean_categoricals, clip_extremes,  # noqa: E402
                       coerce_numeric, detect_delimiter, flag_extremes, metrics_at_threshold,
                       normalize_columns, parse_upload, predict_frame,
                       to_csv_bytes, unseen_categories)


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title('End-to-End Bank Marketing & Customer Segmentation System')
st.caption('Advanced Machine Learning project · Benha National University · '
           'UCI Bank Marketing (bank-full.csv, 45,211 rows) · models trained in Phase 1 & 2')

tab_eda, tab_single, tab_batch, tab_compare = st.tabs(
    ['Overview & EDA', 'Single prediction', 'Batch prediction (CSV)', 'Models & bonus challenges'])


# --------------------------------------------------------------------------- #
# Tab 1 - Overview and interactive EDA
# --------------------------------------------------------------------------- #
with tab_eda:
    st.subheader('Project objectives')
    st.markdown(
        """
        This system answers three questions a bank's campaign team actually asks, all from the same
        pre-call snapshot of a client:

        1. **Will this client subscribe to a term deposit?** (classification, target `y`)
        2. **What is the client's yearly balance?** (regression, target `balance` in EUR)
        3. **Which segment does this client belong to?** (K-Means++ segmentation, no target)

        Every model uses only information available *before* the call. `duration` is dropped
        everywhere: it is measured while the call runs, so a model that uses it would look excellent
        and be useless in production.
        """
    )

    raw = eda_frame()
    bounds = training_bounds()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric('Rows', f'{len(raw):,}')
    c2.metric('Columns', f'{raw.shape[1] - 1}')
    c3.metric('Subscribed', f'{raw["subscribed"].mean() * 100:.2f}%')
    c4.metric('Overdrawn clients', f'{int((raw["balance"] < 0).sum()):,}',
              help='Negative balance is a real state, not bad data. These rows are kept.')
    c5.metric('Median balance', f'€{raw["balance"].median():,.0f}')

    st.divider()
    st.subheader('Interactive EDA')
    st.caption('The 10 analysis questions and the 5 business insights are in the expander at the '
               'bottom of this tab; the charts here are rebuilt live from data/bank-full.csv.')

    q1, q2 = st.columns(2)
    with q1:
        fig = px.pie(raw, names='y', title='Q1 · Term-deposit outcome (pie)',
                     color='y', color_discrete_map={'no': '#9aa5b1', 'yes': '#1f9d55'}, hole=0.35)
        fig.update_layout(height=380, margin=dict(t=60, b=10))
        st.plotly_chart(fig, key='eda_pie')
    with q2:
        by_month = (raw.groupby('month', as_index=False)
                    .agg(clients=('y', 'size'), rate=('subscribed', 'mean')))
        order = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
        by_month['month'] = pd.Categorical(by_month['month'], order, ordered=True)
        by_month = by_month.sort_values('month')
        fig = px.line(by_month, x='month', y='rate', markers=True,
                      title='Q2 · Subscription rate by contact month (line)')
        fig.update_yaxes(tickformat='.0%')
        fig.update_layout(height=380, margin=dict(t=60, b=10))
        st.plotly_chart(fig, key='eda_line')

    q3, q4 = st.columns(2)
    with q3:
        fig = px.area(by_month, x='month', y='clients', color_discrete_sequence=['#4c78a8'],
                      title='Q3 · Campaign volume by month (area)')
        fig.update_layout(height=380, margin=dict(t=60, b=10))
        st.plotly_chart(fig, key='eda_area')
    with q4:
        fig = px.histogram(raw, x='age', nbins=40, color='y',
                           color_discrete_map={'no': '#9aa5b1', 'yes': '#1f9d55'},
                           title='Q4 · Age distribution split by outcome (histogram)')
        fig.update_layout(height=380, margin=dict(t=60, b=10), bargap=0.05)
        st.plotly_chart(fig, key='eda_hist')

    q5, q6 = st.columns(2)
    with q5:
        fig = px.box(raw, x='y', y='balance', color='y',
                     color_discrete_map={'no': '#9aa5b1', 'yes': '#1f9d55'},
                     title='Q5 · Balance by outcome (box)')
        fig.update_yaxes(range=[-2000, 8000], title='balance (EUR, axis trimmed)')
        fig.update_layout(height=380, margin=dict(t=60, b=10), showlegend=False)
        st.plotly_chart(fig, key='eda_box')
    with q6:
        by_job = (raw.groupby('job', as_index=False)
                  .agg(clients=('y', 'size'), rate=('subscribed', 'mean'))
                  .sort_values('rate'))
        fig = px.bar(by_job, x='rate', y='job', orientation='h',
                     title='Q7 · Subscription rate by job (bar)',
                     hover_data={'clients': True})
        fig.update_xaxes(tickformat='.0%')
        fig.update_layout(height=420, margin=dict(t=60, b=10))
        st.plotly_chart(fig, key='eda_bar')

    q7, q8 = st.columns(2)
    with q7:
        sample = raw.sample(min(4000, len(raw)), random_state=42)
        fig = px.scatter(sample, x='age', y='balance', color='y', opacity=0.55,
                         color_discrete_map={'no': '#9aa5b1', 'yes': '#1f9d55'},
                         title='Q8 · Age vs balance (scatter, 4,000-row sample)')
        fig.update_yaxes(range=[-2000, 15000])
        fig.update_layout(height=400, margin=dict(t=60, b=10))
        st.plotly_chart(fig, key='eda_scatter')
    with q8:
        cap = raw['campaign'].clip(upper=12)
        bub = (pd.DataFrame({'campaign': cap, 'subscribed': raw['subscribed']})
               .groupby('campaign', as_index=False)
               .agg(clients=('subscribed', 'size'), rate=('subscribed', 'mean')))
        fig = px.scatter(bub, x='campaign', y='rate', size='clients', size_max=60,
                         title='Q9 · Conversion vs number of contacts (bubble, size = clients)')
        fig.update_yaxes(tickformat='.0%')
        fig.update_layout(height=400, margin=dict(t=60, b=10))
        st.plotly_chart(fig, key='eda_bubble')

    with st.expander('The 10 EDA questions (Phase 1/2 answers)'):
        st.dataframe(read_table('t03_eda_questions.csv'), width='stretch', hide_index=True)
    with st.expander('5 actionable business insights'):
        st.dataframe(read_table('t04_business_insights.csv'), width='stretch', hide_index=True)
    with st.expander('Before vs after preprocessing (Phase 1/2 figures)'):
        b1, b2, b3 = st.columns(3)
        b1.image(str(FIGURES / 'fig11_before_after_scaling.png'), caption='Numeric scaling')
        b2.image(str(FIGURES / 'fig12_before_after_unknown.png'), caption='"unknown" handling')
        b3.image(str(FIGURES / 'fig13_before_after_encoding.png'), caption='One-hot encoding')


# --------------------------------------------------------------------------- #
# Tab 2 - Single record prediction
# --------------------------------------------------------------------------- #
with tab_single:
    st.subheader('Score one client')
    st.caption('All inputs are pre-call client attributes. `duration` is not asked for: it is the '
               'post-call leakage feature and no model uses it.')
    models = load_models()
    bounds = training_bounds()
    levels = category_levels()

    with st.form('single_record'):
        r1 = st.columns(4)
        age = r1[0].number_input('Age', min_value=18, max_value=95, value=40, step=1, key='single_age',
                                 help='Range accepted by the form: 18-95 (data range 18-95).')
        balance = r1[1].number_input('Balance (EUR)', min_value=-9000, max_value=110000, key='single_balance',
                                     value=int(bounds['balance']['median']), step=100,
                                     help='Negative values are valid: the client is overdrawn.')
        day = r1[2].number_input('Last contact day of month', min_value=1, max_value=31, value=15, key='single_day')
        month = r1[3].selectbox('Last contact month', levels['month'], index=levels['month'].index('may'), key='single_month')

        r2 = st.columns(4)
        job = r2[0].selectbox('Job', levels['job'], index=levels['job'].index('technician'), key='single_job')
        marital = r2[1].selectbox('Marital status', levels['marital'], index=levels['marital'].index('married'), key='single_marital')
        education = r2[2].selectbox('Education', levels['education'], index=levels['education'].index('secondary'), key='single_education')
        default = r2[3].selectbox('Credit in default?', levels['default'], key='single_default')

        r3 = st.columns(4)
        housing = r3[0].selectbox('Housing loan?', levels['housing'], key='single_housing')
        loan = r3[1].selectbox('Personal loan?', levels['loan'], key='single_loan')
        contact = r3[2].selectbox('Contact channel', levels['contact'], key='single_contact')
        poutcome = r3[3].selectbox('Previous campaign outcome', levels['poutcome'], key='single_poutcome')

        r4 = st.columns(4)
        campaign = r4[0].number_input('Contacts in this campaign', min_value=1, max_value=60, value=1, key='single_campaign',
                                      help='Data range 1-63; capped at 60 in the form.')
        pdays = r4[1].number_input('Days since last contact (-1 = never)', min_value=-1, max_value=900, key='single_pdays',
                                   value=-1)
        previous = r4[2].number_input('Contacts before this campaign', min_value=0, max_value=300, value=0, key='single_previous')
        clf_choice = r4[3].selectbox('Classifier', list(CLF_MODEL_LABELS), key='single_clf',
                                     format_func=lambda k: CLF_MODEL_LABELS[k],
                                     index=list(CLF_MODEL_LABELS).index(SELECTED_CLF))

        submitted = st.form_submit_button('Predict', type='primary', key='single_submit')

    if submitted:
        problems = []
        if not (18 <= age <= 95):
            problems.append('Age must be between 18 and 95.')
        if not (-9000 <= balance <= 110000):
            problems.append('Balance must be between -9,000 and 110,000 EUR.')
        if not (1 <= day <= 31):
            problems.append('Day of month must be between 1 and 31.')
        if pdays < -1:
            problems.append('pdays must be -1 (never contacted) or a positive number of days.')
        if problems:
            for p in problems:
                st.error(p)
        else:
            row = pd.DataFrame([{
                'age': age, 'job': job, 'marital': marital, 'education': education,
                'default': default, 'balance': balance, 'housing': housing, 'loan': loan,
                'contact': contact, 'day': day, 'month': month, 'duration': 0,
                'campaign': campaign, 'pdays': pdays, 'previous': previous,
                'poutcome': poutcome,
            }])
            clf = models[f'clf_{clf_choice}']
            proba = float(clf.predict_proba(build_features(row, 'clf'))[:, 1][0])
            pred_balance = float(models['reg_production'].predict(build_features(row, 'reg'))[0])
            cluster = int(models['cluster'].predict(build_features(row, 'clu'))[0])

            st.divider()
            k1, k2, k3 = st.columns(3)
            k1.metric('Term-deposit subscription', 'YES' if proba >= 0.5 else 'NO',
                      delta=f'p = {proba:.1%}', delta_color='off',
                      help='Probability from the selected classifier at the 0.50 threshold.')
            k2.metric('Estimated yearly balance', f'€{pred_balance:,.0f}',
                      help='Regression estimate of the balance snapshot, not a forecast.')
            k3.metric('Segment', f'Cluster {cluster}')

            left, right = st.columns([1, 1])
            with left:
                gauge = go.Figure(go.Indicator(
                    mode='gauge+number', value=proba * 100,
                    number={'suffix': '%'},
                    title={'text': 'Subscription probability'},
                    gauge={'axis': {'range': [0, 100]},
                           'bar': {'color': '#1f9d55' if proba >= 0.5 else '#9aa5b1'},
                           'threshold': {'line': {'color': 'red', 'width': 3},
                                         'thickness': 0.8, 'value': 50}}))
                gauge.update_layout(height=320, margin=dict(t=50, b=10, l=20, r=20))
                st.plotly_chart(gauge, key='single_gauge')
            with right:
                prof = cluster_profiles()
                row_prof = prof.loc[prof['cluster'] == cluster].iloc[0]
                st.markdown(f"**Segment {cluster} profile** (from the training data, n={int(row_prof['size']):,})")
                st.markdown(
                    f"- {row_prof['share_pct']:.1f}% of clients\n"
                    f"- mean age {row_prof['mean_age']:.1f}\n"
                    f"- {row_prof['pct_student']:.1f}% students, {row_prof['pct_retired']:.1f}% retired\n"
                    f"- {row_prof['pct_prior_success']:.1f}% had a successful previous campaign\n"
                    f"- {row_prof['pct_housing_loan']:.1f}% have a housing loan"
                )
                st.caption('Descriptive statistics of the segment. The historical subscribe rate of a '
                           'segment is a fact about the training data, not a prediction for this client.')


# --------------------------------------------------------------------------- #
# Tab 3 - Batch prediction
# --------------------------------------------------------------------------- #
with tab_batch:
    st.subheader('Score a CSV of clients')
    st.caption('Delimiter (`,` or `;`) is detected automatically. Columns are matched by name, so '
               'their order does not matter. Missing values, unknown categories and extreme values '
               'are handled instead of crashing the app.')

    models = load_models()
    bounds = training_bounds()
    levels = category_levels()

    c1, c2 = st.columns(2)
    clf_batch = c1.selectbox('Classifier for the batch', list(CLF_MODEL_LABELS),
                             format_func=lambda k: CLF_MODEL_LABELS[k],
                             index=list(CLF_MODEL_LABELS).index(SELECTED_CLF), key='batch_clf')
    reg_batch = c2.selectbox('Regressor for the batch', list(REG_MODEL_LABELS),
                             format_func=lambda k: REG_MODEL_LABELS[k],
                             index=list(REG_MODEL_LABELS).index(SELECTED_REG), key='batch_reg')

    upload = st.file_uploader('Upload a CSV file', type=['csv', 'txt'], key='batch_upload')
    st.caption('Try `sample_data/sample_clean.csv` (20 rows, comma) or `sample_data/sample_messy.csv` '
               '(20 rows, shuffled columns, blank cells, "unknown" values).')

    if upload is None:
        st.info('No file uploaded yet. The app accepts any CSV that contains the 15 raw client columns.')
    else:
        try:
            raw_df, sep = parse_upload(upload.getvalue())
        except Exception as exc:  # noqa: BLE001 - the point is to never crash
            st.error(f'Could not read the file as CSV: {exc}')
            raw_df = None
        if raw_df is not None:
            st.success(f'Read {len(raw_df):,} rows × {raw_df.shape[1]} columns '
                       f'(delimiter detected: "{sep}").')
            missing, extra = check_required_columns(raw_df)
            if missing:
                st.error('This file is missing required columns, so no predictions were produced. '
                         f'Missing: **{", ".join(missing)}**. '
                         'Every upload needs the 15 pre-call client columns.')
                with st.expander('Columns found in the file'):
                    st.write(list(raw_df.columns))
                st.stop()
            if extra:
                st.info(f'Ignored {len(extra)} column(s) that the models do not use: {", ".join(extra)}')

            clean, coerced = coerce_numeric(raw_df)
            clean, cat_changes = clean_categoricals(clean)
            clean, clipped = clip_extremes(clean, bounds)
            extreme = flag_extremes(clean, bounds)
            unseen = unseen_categories(clean, levels)

            n_nan = int(clean[NUMERIC_COLUMNS].isna().sum().sum()) + int(
                clean[CATEGORICAL_COLUMNS].isna().sum().sum())
            if coerced and any(coerced.values()):
                st.warning('Non-numeric text in numeric columns was treated as missing and imputed: '
                           + ', '.join(f'{k} ({v})' for k, v in coerced.items() if v))
            if clipped and any(clipped.values()):
                st.warning('Values outside the range seen in training were clipped to that range: '
                           + ', '.join(f'{k} ({v} rows)' for k, v in clipped.items() if v))
            if extreme and any(extreme.values()):
                st.info('Values outside the 0.5-99.5% band of the training data were kept as they are '
                        '(the pipelines handle them): '
                        + ', '.join(f'{k} ({v} rows)' for k, v in extreme.items() if v))
            if unseen and any(unseen.values()):
                st.warning('Values not seen in training were left for the encoder to ignore: '
                           + ', '.join(f'{k} ({v})' for k, v in unseen.items() if v))
            st.caption(f'Missing cells after cleaning: {n_nan:,}. They are imputed inside the '
                       'saved pipelines (median for numbers, most frequent for categories).')

            try:
                with st.spinner('Scoring ...'):
                    result = predict_frame(clean, models, clf_batch, reg_batch)
            except Exception as exc:  # noqa: BLE001
                st.error(f'Prediction failed on this file: {type(exc).__name__}: {exc}')
            else:
                n_yes = int((result['subscribed_prediction'] == 'yes').sum())
                m1, m2, m3, m4 = st.columns(4)
                m1.metric('Rows scored', f'{len(result):,}')
                m2.metric('Predicted YES', f'{n_yes:,}')
                m3.metric('Mean probability', f'{result["subscribe_probability"].mean():.1%}')
                m4.metric('Segments found', f'{result["segment_cluster"].nunique()}')

                preview_cols = [c for c in ['age', 'job', 'balance', 'subscribed_prediction',
                                            'subscribe_probability', 'predicted_balance_eur',
                                            'segment_cluster'] if c in result.columns]
                st.dataframe(result[preview_cols].head(50), width='stretch', hide_index=True)
                st.caption('First 50 rows shown. The download contains every row and every input column.')

                d1, d2 = st.columns(2)
                d1.download_button('Export predictions (CSV)', data=to_csv_bytes(result),
                                   file_name='bank_predictions.csv', mime='text/csv',
                                   type='primary', key='download_predictions')
                summary = (result.groupby('segment_cluster')
                           .agg(clients=('subscribe_probability', 'size'),
                                mean_probability=('subscribe_probability', 'mean'),
                                predicted_yes=('subscribed_prediction', lambda s: int((s == 'yes').sum())))
                           .reset_index())
                summary['mean_probability'] = summary['mean_probability'].round(4)
                d2.download_button('Export segment summary (CSV)', data=to_csv_bytes(summary),
                                   file_name='segment_summary.csv', mime='text/csv',
                                   key='download_summary')
                st.dataframe(summary, width='stretch', hide_index=True)


# --------------------------------------------------------------------------- #
# Tab 4 - Model comparison and the three bonus challenges
# --------------------------------------------------------------------------- #
with tab_compare:
    st.subheader('Models, the nine experiments and the bonus challenges')
    metrics_json = load_eval_metrics()
    eval_arrays = load_eval()

    st.markdown('#### Bonus 1 · Automatic model selection')
    st.markdown(
        'The selection rule is fixed in advance: fit every candidate with 5-fold cross-validation on '
        'the training split, rank by the task metric (**ROC-AUC** for classification, **RMSE** for '
        'regression), refit the winner on the whole training split and touch the 20% test split once. '
        'No test number is used to choose anything.'
    )
    b1, b2 = st.columns(2)
    with b1:
        st.markdown('**Regression leaderboard (validation)**')
        st.dataframe(read_table('t26_leaderboard_regression.csv')
                     .sort_values('rmse')[['variant', 'model', 'rmse', 'r2', 'fit_time_s']].head(8),
                     width='stretch', hide_index=True)
    with b2:
        st.markdown('**Classification leaderboard (validation)**')
        st.dataframe(read_table('t27_leaderboard_classification.csv')
                     .sort_values('roc_auc', ascending=False)[['variant', 'model', 'roc_auc', 'f1', 'pr_auc']].head(8),
                     width='stretch', hide_index=True)
    st.markdown('**Selected on validation, then evaluated once on the held-out split**')
    st.dataframe(read_table('t28_heldout_validation_vs_test.csv'), width='stretch', hide_index=True)

    st.divider()
    st.markdown('#### Bonus 2 · Robustness under missing values and numeric noise')
    st.markdown(
        'The selected classifier and regressor were re-scored on the test split after injecting '
        '10%, 20% and 30% missing cells and, separately, Gaussian noise scaled to each numeric '
        'feature. AUC falls gradually; the regression R² was already near zero, so its small '
        'movement is noise, not resilience.'
    )
    rob = read_table('t30_robustness.csv')
    r1, r2 = st.columns(2)
    with r1:
        fig = px.line(rob, x='level', y='roc_auc', color='scenario', markers=True,
                      title='ROC-AUC vs corruption level')
        fig.update_layout(height=360, margin=dict(t=60, b=10))
        st.plotly_chart(fig, key='rob_auc')
    with r2:
        fig = px.bar(rob, x='level', y='rmse', color='scenario', barmode='group',
                     title='RMSE (EUR) vs corruption level')
        fig.update_layout(height=360, margin=dict(t=60, b=10))
        st.plotly_chart(fig, key='rob_rmse')
    st.dataframe(rob, width='stretch', hide_index=True)

    st.divider()
    st.markdown('#### Bonus 3 · Dynamic decision threshold')
    st.markdown(
        'The slider recomputes precision, recall, F1, specificity and the confusion matrix at any '
        'cut-off. The **validation** view uses out-of-fold probabilities from the training split; '
        'that is the view a production threshold may be chosen on. The **held-out test** view is a '
        'reference for how the same cut-off would have behaved, not a place to pick it: choosing a '
        'threshold on the test split would leak it into the model selection.'
    )
    t1, t2, t3 = st.columns([1.2, 1.2, 1])
    model_key = t1.selectbox('Model', list(CLF_MODEL_LABELS),
                             format_func=lambda k: CLF_MODEL_LABELS[k],
                             index=list(CLF_MODEL_LABELS).index(SELECTED_CLF), key='thr_model')
    split = t2.selectbox('Evaluation data', ['Validation (out-of-fold, train split)',
                                             'Held-out test (reference only)'],
                         key='thr_split')
    thr = t3.slider('Decision threshold', 0.05, 0.95, 0.50, 0.01, key='thr_value')

    y_true = eval_arrays['y_val'] if split.startswith('Validation') else eval_arrays['y_test']
    prefix = 'val_' if split.startswith('Validation') else 'test_'
    proba = eval_arrays[prefix + model_key]
    m = metrics_at_threshold(y_true, proba, thr)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric('Precision', f'{m["precision"]:.3f}')
    k2.metric('Recall', f'{m["recall"]:.3f}')
    k3.metric('F1', f'{m["f1"]:.3f}')
    k4.metric('Specificity', f'{m["specificity"]:.3f}')
    k5.metric('Accuracy', f'{m["accuracy"]:.3f}')
    k6.metric('Flagged as YES', f'{m["predicted_positive"]:,}', help=f'out of {m["n"]:,} rows')

    left, right = st.columns([1, 1.25])
    with left:
        cm = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
        fig = go.Figure(go.Heatmap(
            z=cm, x=['predicted no', 'predicted yes'], y=['actual no', 'actual yes'],
            text=cm, texttemplate='%{text:,}', colorscale='Blues', showscale=False))
        fig.update_layout(title=f'Confusion matrix at threshold {thr:.2f}', height=360,
                          margin=dict(t=60, b=10))
        st.plotly_chart(fig, key='thr_cm')
    with right:
        rows = [dict(threshold=t, **metrics_at_threshold(y_true, proba, t))
                for t in np.arange(0.05, 0.96, 0.01)]
        curve = pd.DataFrame(rows)
        # precision is undefined once nothing is flagged; leave those points empty
        # instead of drawing a fake drop to zero
        empty = curve['predicted_positive'] == 0
        for col in ('precision', 'f1'):
            curve.loc[empty, col] = np.nan
        long = curve.melt('threshold', ['precision', 'recall', 'f1'], var_name='metric', value_name='value')
        fig = px.line(long, x='threshold', y='value', color='metric',
                      title='Metrics across every threshold (marker = current)')
        fig.add_vline(x=thr, line_dash='dash', line_color='#d62728')
        fig.update_layout(height=360, margin=dict(t=60, b=10), yaxis_range=[0, 1])
        st.plotly_chart(fig, key='thr_curve')

    base = metrics_at_threshold(y_true, proba, 0.50)
    st.caption(
        f'At the default 0.50 the same model gives precision {base["precision"]:.3f}, '
        f'recall {base["recall"]:.3f}, F1 {base["f1"]:.3f} on this view. '
        'Moving the threshold trades precision for recall; the right point is a business decision '
        '(call capacity vs missed subscribers), and it should be fixed on validation data.'
    )

    st.divider()
    st.markdown('#### All nine experiments (E01-E09)')
    exp_name = st.selectbox('Experiment', list(EXPERIMENTS), key='exp_select')
    st.caption('Every row below was produced by 5-fold cross-validation on the training split in '
               'the Phase 1/2 notebook; the files live in reports/tables/.')
    for fname in EXPERIMENTS[exp_name]:
        st.markdown(f'**{fname}**')
        st.dataframe(read_table(fname), width='stretch', hide_index=True)

    with st.expander('Full experiment summary (t25) and held-out comparison (t28)'):
        st.dataframe(read_table('t25_experiments_summary.csv'), width='stretch', hide_index=True)
        st.dataframe(read_table('t28_heldout_validation_vs_test.csv'), width='stretch', hide_index=True)

    st.caption('Per-model validation and test scores for the tuned model and the four baseline '
               'estimators are cached in reports/eval/model_metrics.json by '
               'scripts/build_eval_artifacts.py.')

st.sidebar.header('About')
st.sidebar.markdown(
    f"""
    **Dataset** · UCI Bank Marketing (`bank-full.csv`, 45,211 × 17, CC BY 4.0)

    **Selected models** · tuned XGBoost classifier (test ROC-AUC 0.805) and tuned XGBoost
    regressor (test RMSE €2,888)

    **Segmentation** · K-Means++, k = 4

    **Artifacts** · `saved_models/`, `reports/tables/`, `reports/figures/`
    """
)
st.sidebar.caption('Phase 3 app · the PDF report is at docs/Technical_Report.pdf')
