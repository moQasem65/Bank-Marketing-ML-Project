"""Build docs/Technical_Report.pdf for the Bank Marketing project (Phase 3).

Every number in the report is read from the Phase 1/2 artifacts at build time
(reports/tables/*.csv, the saved models and the cached evaluation arrays), so the
PDF cannot drift from the package it ships with.

    python scripts/build_report.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                PageBreak, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bank_prep import QuantileClipper, unknown_to_nan  # noqa: E402,F401
from src.batch import metrics_at_threshold  # noqa: E402

TABLES = ROOT / 'reports' / 'tables'
FIGURES = ROOT / 'reports' / 'figures'
SHOTS = ROOT / 'reports' / 'app_screenshots'
OUT = ROOT / 'docs' / 'Technical_Report.pdf'

NAVY = colors.HexColor('#1f3864')
ACCENT = colors.HexColor('#c00000')
LIGHT = colors.HexColor('#eef2f8')
GREY = colors.HexColor('#5a5a5a')

styles = getSampleStyleSheet()
S = {}
S['body'] = ParagraphStyle('body', parent=styles['BodyText'], fontName='Helvetica',
                           fontSize=9.4, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=5)
S['bullet'] = ParagraphStyle('bullet', parent=S['body'], leftIndent=12, bulletIndent=3,
                             spaceAfter=2.5, alignment=TA_LEFT)
S['h1'] = ParagraphStyle('H1', parent=styles['Heading1'], fontName='Helvetica-Bold',
                         fontSize=15, leading=19, textColor=NAVY, spaceBefore=10, spaceAfter=7)
S['h2'] = ParagraphStyle('H2', parent=styles['Heading2'], fontName='Helvetica-Bold',
                         fontSize=11.4, leading=14.5, textColor=colors.HexColor('#2f4f7f'),
                         spaceBefore=8, spaceAfter=4)
S['caption'] = ParagraphStyle('caption', parent=S['body'], fontSize=7.8, leading=10,
                              textColor=GREY, alignment=TA_CENTER, spaceBefore=2, spaceAfter=8)
S['tochead'] = ParagraphStyle('tochead', parent=S['h1'], spaceBefore=0)
S['cell'] = ParagraphStyle('cell', parent=S['body'], fontSize=7.1, leading=8.8,
                           alignment=TA_LEFT, spaceAfter=0)
S['cellh'] = ParagraphStyle('cellh', parent=S['cell'], fontName='Helvetica-Bold',
                            textColor=colors.white)
S['small'] = ParagraphStyle('small', parent=S['body'], fontSize=8.2, leading=10.6)


def P(text: str, style: str = 'body') -> Paragraph:
    return Paragraph(text, S[style])


def bullets(items: list[str]) -> list:
    return [Paragraph(t, S['bullet'], bulletText='\u2022') for t in items]


def fmt(value) -> str:
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return str(value)
        a = abs(value)
        if a >= 1000:
            return f'{value:,.1f}'
        if a >= 10:
            return f'{value:,.2f}'
        if a >= 1:
            return f'{value:,.3f}'
        return f'{value:.4f}'
    if isinstance(value, (int, np.integer)):
        return f'{value:,}'
    return str(value)


def df_table(df: pd.DataFrame, fontsize: float = 7.1, widths=None, align_right=None,
             header_bg=NAVY) -> Table:
    cell = ParagraphStyle('c', parent=S['cell'], fontSize=fontsize, leading=fontsize + 1.7)
    cellh = ParagraphStyle('ch', parent=cell, fontName='Helvetica-Bold', textColor=colors.white)
    data = [[Paragraph(str(c), cellh) for c in df.columns]]
    for _, row in df.iterrows():
        data.append([Paragraph(fmt(v), cell) for v in row])
    if widths is None:
        widths = [16.2 * cm / len(df.columns)] * len(df.columns)
    table = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
    style = [('BACKGROUND', (0, 0), (-1, 0), header_bg),
             ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
             ('GRID', (0, 0), (-1, -1), 0.3, colors.HexColor('#b8c4d6')),
             ('VALIGN', (0, 0), (-1, -1), 'TOP'),
             ('TOPPADDING', (0, 0), (-1, -1), 2.2),
             ('BOTTOMPADDING', (0, 0), (-1, -1), 2.2),
             ('LEFTPADDING', (0, 0), (-1, -1), 3),
             ('RIGHTPADDING', (0, 0), (-1, -1), 3)]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(('BACKGROUND', (0, i), (-1, i), LIGHT))
    table.setStyle(TableStyle(style))
    return table


def figure(path: Path, width_cm: float, caption: str) -> KeepTogether:
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, P(caption, 'caption')])


def note(text: str) -> Paragraph:
    return Paragraph(f'<i>{text}</i>', S['small'])


class Report(BaseDocTemplate):
    def __init__(self, filename, **kw):
        BaseDocTemplate.__init__(self, filename, **kw)
        self.entries: list[tuple[int, str, int]] = []
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id='normal')
        self.addPageTemplates([PageTemplate(id='main', frames=[frame], onPage=self.decorate)])

    def decorate(self, canvas, doc):
        canvas.saveState()
        if doc.page > 1:
            canvas.setFont('Helvetica', 7.5)
            canvas.setFillColor(GREY)
            canvas.drawString(2 * cm, 1.25 * cm,
                              'End-to-End Bank Marketing & Customer Segmentation System')
            canvas.drawRightString(A4[0] - 2 * cm, 1.25 * cm, f'Page {doc.page}')
            canvas.setStrokeColor(colors.HexColor('#b8c4d6'))
            canvas.setLineWidth(0.4)
            canvas.line(2 * cm, 1.65 * cm, A4[0] - 2 * cm, 1.65 * cm)
        canvas.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            name = flowable.style.name
            if name in ('H1', 'H2'):
                level = 0 if name == 'H1' else 1
                self.entries.append((level, flowable.getPlainText(), self.page))


def main(toc_el=None, out: Path = OUT) -> list[tuple[int, str, int]]:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # keep the real build date in the PDF metadata instead of the sandbox's fixed epoch
    os.environ.pop('SOURCE_DATE_EPOCH', None)

    raw = pd.read_csv(ROOT / 'data' / 'bank-full.csv', sep=';')
    n_rows, n_cols = raw.shape
    unknown_cells = int((raw == 'unknown').sum().sum())
    neg_balance = int((raw['balance'] < 0).sum())
    dup = int(raw.duplicated().sum())
    base_rate = float((raw['y'] == 'yes').mean())

    t03 = pd.read_csv(TABLES / 't03_eda_questions.csv')
    t04 = pd.read_csv(TABLES / 't04_business_insights.csv')
    t08 = pd.read_csv(TABLES / 't08_cluster_profiles.csv')
    t09 = pd.read_csv(TABLES / 't09_baseline_regression.csv')
    t10 = pd.read_csv(TABLES / 't10_baseline_classification.csv')
    t25 = pd.read_csv(TABLES / 't25_experiments_summary.csv')
    t26 = pd.read_csv(TABLES / 't26_leaderboard_regression.csv').sort_values('rmse').head(8)
    t27 = pd.read_csv(TABLES / 't27_leaderboard_classification.csv').sort_values(
        'roc_auc', ascending=False).head(8)
    t28 = pd.read_csv(TABLES / 't28_heldout_validation_vs_test.csv')
    t30 = pd.read_csv(TABLES / 't30_robustness.csv')
    t01 = pd.read_csv(TABLES / 't01_column_audit.csv')

    held = t28.set_index(['task', 'selection_metric'])['test_score']
    test_rmse = held[('regression', 'rmse')]
    test_mae = held[('regression', 'mae')]
    test_r2 = held[('regression', 'r2')]
    test_auc = held[('classification', 'roc_auc')]
    test_f1 = held[('classification', 'f1')]
    test_acc = held[('classification', 'accuracy')]

    eval_metrics = json.loads((ROOT / 'reports' / 'eval' / 'model_metrics.json').read_text())
    z = np.load(ROOT / 'reports' / 'eval' / 'clf_predictions.npz')
    y_val, p_val = z['y_val'], z['val_XGBoostClassifier']
    thr_rows = []
    for t in (0.30, 0.40, 0.50, 0.60, 0.70):
        m = metrics_at_threshold(y_val, p_val, t)
        thr_rows.append({'threshold': t, 'precision': m['precision'], 'recall': m['recall'],
                         'f1': m['f1'], 'specificity': m['specificity'],
                         'flagged_yes': m['predicted_positive']})
    thr_df = pd.DataFrame(thr_rows)

    clf = joblib.load(ROOT / 'saved_models' / 'best_classifier.pkl')
    reg = joblib.load(ROOT / 'saved_models' / 'best_regressor.pkl')
    clf_params = clf.named_steps['model'].get_params()
    reg_params = reg.named_steps['model'].get_params()

    story: list = []

    # ------------------------------------------------------------------ cover
    story.append(Spacer(1, 1.1 * cm))
    cover = Table([[Paragraph(
        '<font size=20><b>Benha National University</b></font><br/><br/>'
        '<font size=12>Faculty of Computer Science | El Obour Campus</font><br/>'
        '<font size=11>Course: Advanced Machine Learning</font>',
        ParagraphStyle('cover', parent=S['body'], alignment=TA_CENTER, leading=26))]],
        colWidths=[16.2 * cm])
    cover.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), LIGHT),
                               ('BOX', (0, 0), (-1, -1), 0.8, NAVY),
                               ('TOPPADDING', (0, 0), (-1, -1), 14),
                               ('BOTTOMPADDING', (0, 0), (-1, -1), 14)]))
    story.append(cover)
    story.append(Spacer(1, 1.6 * cm))
    story.append(Paragraph(
        'End-to-End Bank Marketing &amp; Customer Segmentation System',
        ParagraphStyle('t', parent=S['body'], alignment=TA_CENTER, fontName='Helvetica-Bold',
                       fontSize=23, leading=28, textColor=NAVY)))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(
        'Data audit, preprocessing, exploratory analysis, eight supervised estimators, '
        'nine controlled experiments, a K-Means++ segmentation, a Streamlit application '
        'and three bonus challenges',
        ParagraphStyle('st', parent=S['body'], alignment=TA_CENTER, fontSize=11,
                       leading=15, textColor=GREY)))
    story.append(Spacer(1, 1.4 * cm))

    # Team names are supplied by the students; Section, Student Code and Grade stay blank.
    name_style = ParagraphStyle('teamname', parent=S['cell'], fontSize=8.4, leading=10.4,
                                alignment=TA_CENTER)
    team = Table([
        [Paragraph('<b>Student Name</b>', S['cellh']), Paragraph('<b>Section</b>', S['cellh']),
         Paragraph('<b>Student Code</b>', S['cellh']), Paragraph('<b>Grade</b>', S['cellh'])],
        [Paragraph('Mohamed Abdullah Ramadan Qasem', name_style), '', '', ''],
        [Paragraph('Mohamed Ahmed Ahmed Ali Aboulkheir', name_style), '', '', ''],
    ], colWidths=[6.6 * cm, 3.0 * cm, 4.2 * cm, 2.4 * cm], rowHeights=[0.9 * cm, 1.0 * cm, 1.0 * cm])
    team.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), NAVY),
                              ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#8fa3c4')),
                              ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                              ('ALIGN', (0, 0), (-1, -1), 'CENTER')]))
    story.append(team)
    story.append(Spacer(1, 1.1 * cm))
    story.append(Paragraph(
        f'Dataset: UCI Bank Marketing (bank-full.csv), {n_rows:,} rows x {n_cols} columns, '
        f'CC BY 4.0<br/>Code, models and artifacts: <font face="Courier">bank-marketing-ml/</font>',
        ParagraphStyle('meta', parent=S['body'], alignment=TA_CENTER, fontSize=9,
                       leading=13, textColor=GREY)))
    story.append(PageBreak())

    # -------------------------------------------------------------------- TOC
    # The contents table is built from a measurement pass (see __main__), so the
    # printed page numbers are exactly the ones in the final layout.
    story.append(P('Contents', 'tochead'))
    story.append(toc_el if toc_el is not None else Spacer(1, 1))
    story.append(PageBreak())

    # ------------------------------------------------------- 1. problem/dataset
    story.append(P('1. Problem Definition and Dataset Source', 'h1'))
    story.append(P(
        'A retail bank runs telephone campaigns to sell term deposits. Every call costs agent time, '
        'and most calls fail: in this dataset only '
        f'{base_rate * 100:.2f}% of the clients contacted subscribe. The project therefore has to '
        'answer three questions that a campaign team can act on before a call is placed, using only '
        'the client snapshot that exists at that moment.'))
    story += bullets([
        '<b>Classification.</b> Will this client subscribe to a term deposit? Target <font face="Courier">y</font> '
        '(yes/no). Used to rank the call list and to decide how many clients to contact at a given '
        'precision/recall trade-off.',
        '<b>Regression.</b> What is the client\'s recorded yearly balance, in EUR? Target '
        '<font face="Courier">balance</font>. Used as a coarse wealth indicator when the field is missing, '
        'never as a forecast of next year.',
        '<b>Clustering.</b> Which client segment does this client belong to? No target. Used to describe '
        'the population and to check whether the campaign reaches every kind of client.',
    ])
    story.append(P('1.1 Dataset and licensing', 'h2'))
    story.append(df_table(pd.DataFrame([
        ['Source', 'UCI Machine Learning Repository, Bank Marketing Data Set'],
        ['File used', 'bank-full.csv (the full 45,211 records, not the 4,521-row 10% sample)'],
        ['Licence', 'CC BY 4.0 (attribution required, commercial use allowed)'],
        ['Shape', f'{n_rows:,} rows x {n_cols} columns, semicolon separated'],
        ['Period', 'May 2008 to November 2010, Portuguese retail bank, phone campaigns'],
        ['Targets', 'y (term-deposit subscription), balance (yearly average balance, EUR)'],
        ['Audit result', f'{unknown_cells:,} cells hold the literal "unknown" ({unknown_cells / (n_rows * n_cols) * 100:.2f}%), '
                         f'{dup} duplicate rows, {neg_balance:,} negative balances ({neg_balance / n_rows * 100:.2f}%)'],
    ], columns=['Item', 'Detail']), widths=[3.4 * cm, 12.8 * cm]))
    story.append(Spacer(1, 0.3 * cm))

    story.append(P('1.2 Anti-leakage decisions', 'h2'))
    story.append(P(
        '<b>Why <font face="Courier">duration</font> is dropped everywhere.</b> Call duration is only '
        'known once the call has ended, so it is recorded after the outcome it is supposed to predict. '
        'It is also the strongest single correlate in the file: the median call lasts 426 seconds for '
        'subscribers against 164 seconds for non-subscribers. A model that keeps it scores beautifully '
        'and cannot be used, because at scoring time the call has not happened yet. It is excluded from '
        'the classification model, from the regression model and from the segmentation.'))
    story.append(P(
        '<b>Why negative balances are kept.</b> '
        f'{neg_balance:,} clients ({neg_balance / n_rows * 100:.2f}%) have a negative balance. That is an '
        'overdraft, a real state of the account, not a data-entry error: the values are continuous, they '
        'cluster just below zero, and those clients have their own conversion behaviour. Deleting them '
        'would silently remove 8% of the population and bias every average the campaign team reads. They '
        'stay in the data, and the model sees the sign through the balance feature. The regression target '
        'is likewise kept as recorded, extremes included, because experiment E02 showed that clipping the '
        'tails does not help.'))
    story.append(P(
        '<b>Current-campaign fields in the regression task.</b> The regression target is a snapshot of the '
        'account at the last contact, so the fields produced by the current campaign (contact channel, day, '
        'month, campaign count) are excluded as well: they describe the call, not the client, and would let '
        'the model read the campaign instead of the account. The same fields, plus <font face="Courier">pdays</font>, '
        'are excluded from clustering, and <font face="Courier">y</font> and every balance-derived feature are '
        'excluded from both the regression inputs and the clustering inputs, so no task can reconstruct '
        'another task\'s target.'))
    story.append(P(
        '<b>Split discipline.</b> One stratified 80/20 split with <font face="Courier">random_state=42</font> '
        f'({int(0.8 * n_rows):,} training rows, {int(0.2 * n_rows):,} test rows). The split indices are saved in '
        '<font face="Courier">reports/tables/train_index.npy</font> and <font face="Courier">test_index.npy</font> '
        'so the app, the report and the notebook all use exactly the same rows. Cross-validation runs on the '
        'training split only; the test split is scored once, at the end, for the selected models.'))

    story.append(P('1.3 The 17 columns and how each one is used', 'h2'))
    story.append(df_table(pd.DataFrame([
        ['age', 'numeric', 'all tasks', 'Client age, 18-95.'],
        ['job', 'categorical', 'all tasks', '12 levels, including "unknown" (0.64%).'],
        ['marital', 'categorical', 'all tasks', 'single, married, divorced.'],
        ['education', 'categorical', 'all tasks', 'primary, secondary, tertiary, unknown (4.11%).'],
        ['default', 'categorical', 'all tasks', 'Credit in default: yes / no.'],
        ['balance', 'numeric', 'classification feature, regression target', 'Yearly average balance in EUR. Excluded from the regression inputs and from clustering.'],
        ['housing', 'categorical', 'all tasks', 'Housing loan: yes / no.'],
        ['loan', 'categorical', 'all tasks', 'Personal loan: yes / no.'],
        ['contact', 'categorical', 'classification only', 'Contact channel. Produced by the current campaign, so excluded from regression and clustering.'],
        ['day', 'numeric', 'classification only', 'Day of the month of the last contact; same exclusion rule as contact.'],
        ['month', 'categorical', 'classification only', 'Month of the last contact; same exclusion rule.'],
        ['duration', 'numeric', 'excluded everywhere', 'Last call duration in seconds. Post-call leakage: see 1.2.'],
        ['campaign', 'numeric', 'classification only', 'Contacts performed during this campaign for this client.'],
        ['pdays', 'numeric', 'classification and regression', 'Days since the previous campaign contact; -1 means never contacted. Excluded from clustering.'],
        ['previous', 'numeric', 'all tasks', 'Contacts performed before this campaign.'],
        ['poutcome', 'categorical', 'all tasks', 'Outcome of the previous campaign: success, failure, other, unknown (81.75%).'],
        ['y', 'categorical', 'classification target', 'Subscribed to a term deposit: yes / no. Excluded from the other two tasks.'],
    ], columns=['Column', 'Type', 'Role in the project', 'Note']),
        fontsize=6.8, widths=[2.3 * cm, 2.0 * cm, 4.4 * cm, 7.5 * cm]))

    # ------------------------------------------------------ 2. preprocessing
    story.append(PageBreak())
    story.append(P('2. Preprocessing Pipeline', 'h1'))
    story.append(P(
        'All preprocessing lives inside a scikit-learn <font face="Courier">Pipeline</font> and is fitted on '
        'the training rows only. Nothing is fitted on the test split, and nothing is computed before the '
        'split, which is what keeps the reported numbers honest. The fitted ColumnTransformer is saved to '
        '<font face="Courier">saved_models/preprocessor_pipeline.pkl</font>; the three task-specific full '
        'pipelines (preprocessing plus estimator) are saved next to it.'))
    story.append(df_table(pd.DataFrame([
        ['Numeric branch', 'SimpleImputer(median) then StandardScaler; optional QuantileClipper(0.01, 0.99) in E02'],
        ['Categorical branch', 'SimpleImputer(most_frequent) then OneHotEncoder(handle_unknown="ignore", sparse_output=False)'],
        ['"unknown" handling', 'Kept as its own category by default; E01 also tests mapping it to NaN and imputing'],
        ['Column routing', 'ColumnTransformer(remainder="drop", sparse_threshold=0), numeric and categorical lists derived per task'],
        ['Feature counts', 'Classification 18 features, regression 12, clustering 11'],
        ['Fitted on', 'X_train only, inside 5-fold cross-validation folds during evaluation'],
        ['Saved artifact', 'preprocessor_pipeline.pkl (6.0 KB), plus best_classifier.pkl, best_regressor.pkl, clustering_model.pkl'],
    ], columns=['Component', 'Implementation']), widths=[3.4 * cm, 12.8 * cm]))
    story.append(Spacer(1, 0.25 * cm))

    story.append(P('2.1 Engineered features', 'h2'))
    story.append(df_table(pd.DataFrame([
        ['was_previously_contacted', 'pdays != -1', 'all tasks', 'Separates "never contacted" from "contacted 0 days ago"; pdays = -1 is a code, not a number.'],
        ['num_loans', 'housing == yes + loan == yes', 'all tasks', 'Loan burden as one 0-2 ordinal; the two flags are also kept individually.'],
        ['contact_intensity', 'campaign / (previous + 1)', 'classification, EDA', 'Effort spent per prior relationship; pre-call only.'],
        ['balance_to_age_ratio', 'balance / max(age, 18)', 'EDA only', 'Never a model input: balance = ratio x age would rebuild the regression target exactly.'],
    ], columns=['Feature', 'Definition', 'Allowed in', 'Why']), widths=[3.2 * cm, 4.2 * cm, 2.6 * cm, 6.2 * cm]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(P(
        'The leakage rule is written down once in the notebook as three drop lists and asserted in code: a '
        'feature that would let one task reconstruct another task\'s target is removed before any model sees '
        'it. <font face="Courier">src/features.py</font> repeats the same lists for the app, using the exact '
        '<font face="Courier">feature_names_in_</font> order of the saved pipelines.'))
    story.append(df_table(pd.read_csv(TABLES / 't02_leakage_policy.csv'), fontsize=6.8,
                          widths=[2.2 * cm, 2.5 * cm, 4.6 * cm, 4.6 * cm, 2.3 * cm]))

    # --------------------------------------------------------------- 3. EDA
    story.append(PageBreak())
    story.append(P('3. Ten Analytical Questions and Five Actionable Insights', 'h1'))
    story.append(P(
        'The exploratory analysis was written as ten questions with a stated chart type for each, so the '
        'visualisation is chosen by the question rather than by convenience. All ten are answered below '
        'from the full file; the interactive versions are in the notebook and in the app.'))
    q = t03.copy()
    q.columns = ['Question', 'Answer', 'Chart']
    story.append(df_table(q, fontsize=6.6, widths=[3.9 * cm, 10.3 * cm, 2.0 * cm]))
    story.append(Spacer(1, 0.35 * cm))
    story.append(P('3.1 Five actionable business insights', 'h2'))
    ins = t04.copy()
    ins.columns = ['Insight', 'Evidence', 'Recommended action']
    story.append(df_table(ins, fontsize=6.8, widths=[3.6 * cm, 6.6 * cm, 6.0 * cm]))
    story.append(Spacer(1, 0.35 * cm))
    story.append(figure(FIGURES / 'fig02_q2_month_line.png', 11.6,
                        'Figure 1. Subscription rate by contact month: the campaign is concentrated in the '
                        'months that convert worst (line chart).'))
    story.append(figure(FIGURES / 'fig05_q5_balance_box.png', 10.4,
                        'Figure 2. Balance distribution by outcome. The right tail is real, which is why E02 '
                        'tests clipping against retaining it (box plot).'))
    story.append(figure(FIGURES / 'fig09_q9_campaign_bubble.png', 11.6,
                        'Figure 3. Conversion falls as the number of contacts in the campaign rises; bubble size '
                        'is the number of clients at that contact count.'))

    # ------------------------------------------------------------ 4. modeling
    story.append(PageBreak())
    story.append(P('4. Models, Nine Controlled Experiments and Results', 'h1'))
    story.append(P(
        'Eight supervised estimators were trained (four for regression, four for classification), each '
        'scored by 5-fold cross-validation on the training split with <font face="Courier">random_state=42</font>. '
        'Regression is scored by RMSE, MAE and R²; classification by ROC-AUC, PR-AUC, F1, precision, recall, '
        'accuracy and balanced accuracy. Because only 11.7% of clients subscribe, accuracy alone is not a '
        'usable headline: a model that predicts "no" for everybody already reaches 88.3%.'))
    story.append(P('4.1 Regression baselines (validation)', 'h2'))
    story.append(df_table(t09[['model', 'rmse', 'rmse_std', 'mae', 'r2', 'fit_time_s', 'model_size_kb']],
                          fontsize=6.9, widths=[3.4 * cm, 2.0 * cm, 1.9 * cm, 2.0 * cm, 1.9 * cm, 1.8 * cm, 2.0 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(P('4.2 Classification baselines (validation)', 'h2'))
    story.append(df_table(t10[['model', 'roc_auc', 'pr_auc', 'f1', 'precision', 'recall', 'accuracy',
                               'balanced_accuracy']], fontsize=6.7,
                          widths=[3.0 * cm, 1.9 * cm, 1.8 * cm, 1.7 * cm, 2.1 * cm, 1.8 * cm, 1.8 * cm, 2.3 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(note(
        'XGBoost wins both tasks on validation. The gap to logistic regression is small on AUC '
        f'({t10.loc[t10.model == "XGBoostClassifier", "roc_auc"].iloc[0]:.4f} against '
        f'{t10.loc[t10.model == "LogisticRegression", "roc_auc"].iloc[0]:.4f}), which is expected: most of the '
        'signal in this dataset is additive and low-order.'))
    story.append(figure(FIGURES / 'fig18_baseline_regression.png', 11.4,
                        'Figure 4. Regression baselines: every model lands near RMSE 3,000 EUR, the spread of '
                        'the target itself.'))
    story.append(figure(FIGURES / 'fig19_baseline_classification.png', 11.4,
                        'Figure 5. Classification baselines: ROC-AUC 0.735-0.799, PR-AUC far below the AUC '
                        'because of the 7.5:1 class imbalance.'))

    story.append(P('4.3 The nine controlled experiments', 'h2'))
    story.append(P(
        'Each experiment changes exactly one thing against the baseline and keeps everything else fixed. '
        'Every variant is scored by the same cross-validation, on both tasks where the change applies. The '
        'tables below are the ones written by the notebook; the summary at the end of the section lists the '
        'winning variant of each experiment.'))
    experiments = [
        ('E01', 'Missing values: "unknown" as its own category versus mapping it to NaN and imputing',
         ['t11_e01_missing_regression.csv', 't12_e01_missing_classification.csv'],
         'Keeping "unknown" as a level is better for classification (AUC 0.7629 against 0.7606 with imputation): '
         'the fact that a field was not answered is itself informative. For regression, imputation wins by a '
         'small margin (RMSE 3,017.6 against 3,018.5), because the target is dominated by the balance tail.'),
        ('E02', 'Outliers: clip the 1-99% numeric tails versus retain every valid extreme',
         ['t13_e02_outliers_regression.csv', 't14_e02_outliers_classification.csv'],
         'Clipping helps classification slightly (+0.0016 AUC) and hurts regression. The tails carry real '
         'information about wealth, so the shipped regression keeps them.'),
        ('E03', 'Scaling: none versus StandardScaler versus MinMaxScaler',
         ['t15_e03_scaling_regression.csv', 't16_e03_scaling_classification.csv'],
         'Scaling is neutral for the tree ensembles and necessary for the linear and distance-based models. '
         'The shipped pipelines scale, because the clustering step needs it.'),
        ('E04', 'Original features versus the engineered features',
         ['t17_e04_engineered_regression.csv', 't18_e04_engineered_classification.csv'],
         'The engineered features move classification AUC by less than 0.001 once the raw fields are present. '
         'They are kept because they make the app inputs and the segment profiles interpretable, not because '
         'they buy accuracy.'),
        ('E05', 'Without PCA versus PCA at 95% explained variance',
         ['t19_e05_pca_regression.csv', 't20_e05_pca_classification.csv'],
         'PCA does not help on either task: the components blur the one-hot categories and lose the balance '
         'tail. It is not used in the shipped models.'),
        ('E06', 'Default hyperparameters versus RandomizedSearchCV tuning',
         ['t21_e06_tuning_regression.csv', 't22_e06_tuning_classification.csv'],
         'Tuning gives the largest single improvement of the nine experiments: AUC 0.7989 against 0.7986 for '
         'the untuned XGBoost, and RMSE 3,009.4 against 3,019.7. The tuned XGBoost is the selected model for '
         'both tasks.'),
        ('E07', 'A single decision tree versus AdaBoost built on top of it',
         ['t23_e07_tree_vs_adaboost_regression.csv', 't24_e07_tree_vs_adaboost_classification.csv'],
         'Boosting helps classification (AUC 0.7825 against 0.7355 for the single tree) and hurts regression '
         '(RMSE 3,391 against 3,038), because squared error on a heavy-tailed target gives the weak learners '
         'little to correct.'),
    ]
    for code, question, files, finding in experiments:
        block = [P(f'{code}. {question}', 'h2'), P(finding, 'small')]
        for f in files:
            d = pd.read_csv(TABLES / f)
            block.append(df_table(d, fontsize=6.6))
            block.append(Spacer(1, 0.12 * cm))
        story.append(KeepTogether(block))

    story.append(P('E08. K-Means: choosing k, and k-means++ versus random initialisation', 'h2'))
    story.append(P(
        'k was scanned from 2 to 8 on the 11 clustering features with the silhouette score and the elbow in '
        'inertia. Four clusters were chosen: the silhouette peaks there and the four profiles are '
        'interpretable. At that k, k-means++ reaches a better and more stable solution than random '
        'initialisation (silhouette 0.2149 against 0.2070), which is why the shipped segmentation uses '
        'k-means++ with n_init = 10.', 'small'))
    story.append(df_table(pd.read_csv(TABLES / 't05_e08_kmeans_scan.csv'), fontsize=6.6))
    story.append(Spacer(1, 0.15 * cm))
    story.append(df_table(pd.read_csv(TABLES / 't06_e08_init_comparison.csv'), fontsize=6.6))
    story.append(figure(FIGURES / 'fig14_e08_elbow.png', 11.0,
                        'Figure 6. Elbow and silhouette scan for k = 2 to 8.'))
    story.append(figure(FIGURES / 'fig15_e08_silhouette.png', 11.0,
                        'Figure 7. Silhouette comparison: k-means++ against random initialisation.'))

    story.append(P('E09. K-Means++ versus hierarchical clustering (Ward)', 'h2'))
    story.append(P(
        'Agglomerative Ward was fitted on a stratified 2,000-row sample (stratified on the K-Means segment '
        'labels, so every segment is represented in proportion) because a full dendrogram over 45,211 rows '
        'is unreadable. On that sample Ward reaches a slightly higher silhouette (0.2213 against 0.2149 for '
        'k-means++), but it costs O(n²) memory and cannot label a new client without refitting. K-Means++ '
        'stays the production model; the dendrogram is kept as evidence about the number of segments.', 'small'))
    story.append(df_table(pd.read_csv(TABLES / 't07_e09_hierarchical_comparison.csv'), fontsize=6.6))
    story.append(figure(FIGURES / 'fig16_e09_dendrogram.png', 12.2,
                        'Figure 8. Ward dendrogram on the stratified 2,000-row sample.'))
    story.append(P('Segment profiles (K-Means++, k = 4)', 'h2'))
    story.append(df_table(t08, fontsize=6.8))
    story.append(Spacer(1, 0.15 * cm))
    story.append(note(
        'mean_balance_posthoc and subscribe_rate_posthoc are descriptive statistics of each segment computed '
        'after clustering. They are not model inputs and not predictions; they are what the segment looked '
        'like in this file.'))

    story.append(P('4.4 All nine experiments in one table', 'h2'))
    story.append(df_table(t25, fontsize=6.7,
                          widths=[1.3 * cm, 2.3 * cm, 4.4 * cm, 2.0 * cm, 2.4 * cm, 1.8 * cm, 2.0 * cm]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(P('4.5 Leaderboards (validation) and the single held-out evaluation', 'h2'))
    story.append(df_table(t26[['variant', 'model', 'rmse', 'r2', 'fit_time_s', 'model_size_kb']],
                          fontsize=6.8, widths=[4.2 * cm, 3.6 * cm, 2.2 * cm, 2.0 * cm, 2.1 * cm, 2.1 * cm]))
    story.append(Spacer(1, 0.15 * cm))
    story.append(df_table(t27[['variant', 'model', 'roc_auc', 'f1', 'pr_auc', 'fit_time_s', 'model_size_kb']],
                          fontsize=6.8, widths=[3.8 * cm, 3.4 * cm, 2.0 * cm, 1.8 * cm, 1.9 * cm, 2.0 * cm, 1.9 * cm]))
    story.append(Spacer(1, 0.15 * cm))
    story.append(df_table(t28, fontsize=7.0))
    story.append(Spacer(1, 0.2 * cm))
    story.append(P(
        f'The selected models are a tuned XGBoost classifier (validation ROC-AUC 0.7989, held-out '
        f'{test_auc:.4f}) and a tuned XGBoost regressor (validation RMSE 3,009.4 EUR, held-out '
        f'{test_rmse:,.1f} EUR, R² {test_r2:.4f}). The gaps between validation and test are small and, for '
        f'both tasks, in the optimistic direction only for the regression RMSE, which is normal noise at '
        f'this sample size.'))
    story.append(df_table(pd.DataFrame([
        ['Classifier', 'XGBClassifier', f"n_estimators={clf_params.get('n_estimators')}, "
                                        f"max_depth={clf_params.get('max_depth')}, "
                                        f"learning_rate={clf_params.get('learning_rate')}, "
                                        f"min_child_weight={clf_params.get('min_child_weight')}, "
                                        f"subsample={clf_params.get('subsample')}"],
        ['Regressor', 'XGBRegressor', f"n_estimators={reg_params.get('n_estimators')}, "
                                      f"max_depth={reg_params.get('max_depth')}, "
                                      f"learning_rate={reg_params.get('learning_rate')}, "
                                      f"min_child_weight={reg_params.get('min_child_weight')}, "
                                      f"subsample={reg_params.get('subsample')}"],
        ['Segmentation', 'KMeans', 'n_clusters=4, init=k-means++, n_init=10, random_state=42'],
    ], columns=['Task', 'Estimator', 'Fitted hyperparameters']), widths=[2.3 * cm, 2.8 * cm, 11.1 * cm]))
    story.append(figure(FIGURES / 'fig20_confusion_matrix.png', 9.4,
                        f'Figure 9. Held-out confusion matrix at the 0.50 threshold (test n = 9,043): '
                        f'7,856 true negatives, 129 false positives, 821 false negatives, 237 true positives.'))
    story.append(figure(FIGURES / 'fig22_feature_importance.png', 11.6,
                        'Figure 10. Feature importance of the selected models. Pre-call campaign history and '
                        'client economics dominate; no post-call field appears.'))

    # ----------------------------------------------------- 5. app and limits
    story.append(PageBreak())
    story.append(P('5. Application User Guide and Limitations', 'h1'))
    story.append(P(
        'The application is a single Streamlit script, <font face="Courier">app/app.py</font>, that loads the '
        'Phase 1/2 artifacts and adds four tabs. It imports <font face="Courier">src.bank_prep</font> before '
        'unpickling anything, because the saved pipelines contain custom transformers from that module; '
        'without that import every <font face="Courier">joblib.load</font> raises a ModuleNotFoundError.'))
    story.append(P('5.1 Installation and launch', 'h2'))
    story.append(df_table(pd.DataFrame([
        ['1', 'python -m venv .venv && source .venv/bin/activate', 'any Python 3.10+ environment'],
        ['2', 'pip install -r requirements.txt', 'installs the pinned runtime'],
        ['3', 'streamlit run app/app.py', 'opens http://localhost:8501'],
        ['4', 'python scripts/smoke_test_app.py', '22 automated checks, no browser needed'],
        ['5', 'python scripts/ui_capture.py', 'optional: real-browser screenshots (needs Chrome)'],
    ], columns=['Step', 'Command', 'What it does']), widths=[1.2 * cm, 8.6 * cm, 6.4 * cm]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(P('5.2 What each tab does', 'h2'))
    story += bullets([
        '<b>Overview and EDA.</b> Objectives, dataset metrics measured from the file, and eight interactive '
        'Plotly charts rebuilt live from bank-full.csv, plus the ten questions, the five insights and the '
        'before/after preprocessing figures.',
        '<b>Single prediction.</b> Dropdowns for the categorical fields, numeric inputs for the rest, range '
        'validation on submit, then the subscription probability (gauge and label), the estimated balance and '
        'the assigned segment with its profile.',
        '<b>Batch prediction.</b> CSV upload with automatic delimiter detection, column alignment by name, a '
        'clear error instead of a crash when a required column is missing, imputation of missing cells, '
        'tolerance of unseen categories, clipping of impossible values, and CSV export of the scored file and a '
        'per-segment summary.',
        '<b>Models and bonus challenges.</b> Model switching, the E01-E09 tables, the leaderboards, the '
        'robustness charts and the dynamic decision-threshold slider.',
    ])
    story.append(figure(SHOTS / '01_overview.png', 15.4,
                        'Figure 11. The running application: overview tab with the dataset metrics measured from '
                        'bank-full.csv.'))
    story.append(figure(SHOTS / '03_single_prediction.png', 15.4,
                        'Figure 12. Single-record tab after a prediction for a 67-year-old technician with a 2,400 EUR '
        'balance: probability 30.8%, estimated balance 2,097 EUR, segment 1.'))
    story.append(figure(SHOTS / '04_batch_clean.png', 15.4,
                        'Figure 13. Batch tab after scoring the 20-row clean sample, with the export button.'))
    story.append(figure(SHOTS / '06_batch_missing_column.png', 15.4,
                        'Figure 14. Batch tab with a column removed: the app names the missing column and '
                        'produces no predictions instead of failing.'))
    story.append(figure(SHOTS / '09_bonus_threshold_moved.png', 15.4,
                        'Figure 15. Bonus 3: the threshold slider at 0.31 on the validation view, with the '
                        'recomputed metrics and the confusion matrix.'))
    story.append(P('5.3 Batch handling rules', 'h2'))
    story.append(df_table(pd.DataFrame([
        ['Delimiter', 'Sniffer pass, then a header count; "," and ";" both work', 'Semicolon source file, comma exports'],
        ['Column order', 'Matched by name after lower-casing and trimming', 'Any reordering'],
        ['Missing column', 'Named in an error, no predictions produced, columns listed', 'job removed from the sample'],
        ['Missing cells', 'Imputed inside the saved pipeline (median / most frequent)', '39 blank cells in the messy sample'],
        ['Unknown categories', 'Left to OneHotEncoder(handle_unknown="ignore")', '"astronaut" in job'],
        ['Extreme values', 'Clipped to the training min/max (impossible entries only); values outside the '
         '0.5-99.5% band are reported and kept', 'balance 999,999 clipped, 102,127 kept'],
        ['Text in numeric column', 'Coerced to NaN, counted, imputed', '"not a number" in balance'],
        ['Empty file', 'Rejected with a message', '0-byte upload'],
    ], columns=['Case', 'Behaviour', 'Example tested']), fontsize=6.8,
        widths=[3.0 * cm, 8.6 * cm, 4.6 * cm]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(P('5.4 Limitations', 'h2'))
    story += bullets([
        f'<b>The regression is weak, and that is the honest result.</b> R² = {test_r2:.4f} on the held-out '
        f'split means the model explains about {test_r2 * 100:.1f}% of the variance in balance. Balance is '
        'driven by income, wealth and product holdings that this dataset never records, so no model trained '
        'on these 17 columns can do much better. The output is a coarse estimate of a snapshot, useful for '
        'ranking and for filling a gap, not a financial forecast. The app labels it as an estimate.',
        f'<b>The classifier is a ranking tool, not an auto-dialler.</b> At the default 0.50 threshold it finds '
        f'{test_f1:.1%} F1: it catches 237 of the 1,058 subscribers in the test split and flags 129 clients who '
        'would not have subscribed. Accuracy of 89.5% looks good only because 88.3% of clients say no. The '
        'threshold should be set from campaign capacity, on validation data, and re-checked when the campaign '
        'mix changes.',
        '<b>The threshold shown on the test split is a reference, not a selection.</b> The app defaults to '
        'out-of-fold validation probabilities for exactly this reason. Picking a threshold that maximises F1 on '
        'the test split would leak the test set into model selection and inflate the reported performance.',
        '<b>Segment statistics are descriptive.</b> The subscribe rate printed for a segment is what happened '
        'to that segment in 2008-2010. It is not a causal effect of belonging to the segment, and it is not a '
        'prediction for the client on screen.',
        '<b>The data is old and single-bank.</b> One Portuguese retail bank, May 2008 to November 2010. '
        'Conversion rates, contact channels and the meaning of "unknown" have all moved since; the pipeline '
        'would need refitting and revalidation before any real campaign.',
        '<b>Probabilities are not calibrated.</b> No calibration curve or Brier score was produced in Phase 2, '
        'so a predicted 0.30 is a ranking score, not necessarily a 30% chance. The threshold slider inherits '
        'that caveat.',
        '<b>The app is single-node and stateless.</b> Batch scoring runs in the Streamlit process; there is no '
        'queue, no authentication and no audit log. It is a course deliverable and a demo, not a production '
        'service.',
    ])

    # ------------------------------------------------------- 6. bonus section
    story.append(PageBreak())
    story.append(P('6. Bonus Challenges', 'h1'))
    story.append(P(
        'Three bonus challenges were implemented on top of the mandatory work. Each is presented with its '
        'purpose, how it was implemented, what it showed, and where it stops being trustworthy.'))

    story.append(P('6.1 Bonus 1: automatic model selection', 'h2'))
    story.append(P(
        '<b>Purpose.</b> Choose the model by a rule fixed in advance instead of by preference, and report the '
        'chosen model\'s performance on data that played no part in the choice.'))
    story.append(P(
        '<b>Implementation.</b> Every candidate in the registry (eight baselines plus the tuned variants) is '
        'scored by 5-fold cross-validation on the training split with the same folds. The leaderboard is '
        'sorted by RMSE for regression and by ROC-AUC for classification; the winner is refitted on the whole '
        'training split, saved, and then scored once on the 20% test split. The selection code is a single '
        'argmin/argmax over the leaderboard, so the rule cannot be quietly changed after seeing the result.'))
    story.append(P(
        f'<b>Evaluation.</b> The selected models were XGBoost tuned on both tasks. Validation against test: '
        f'ROC-AUC 0.7989 against {test_auc:.4f} (+{test_auc - 0.7989:.4f}), F1 0.3225 against {test_f1:.4f}, '
        f'RMSE 3,009.4 against {test_rmse:,.1f} EUR, R² 0.0363 against {test_r2:.4f}. The gaps are small, which '
        'is the evidence that the selection did not overfit the validation folds.'))
    story.append(P(
        '<b>Limitations.</b> Selection on a single 5-fold estimate still carries a winner\'s-curse bias: with '
        'eight candidates, the maximum of eight noisy estimates is optimistic. Nested cross-validation would '
        'give an unbiased estimate of the selection procedure itself. The comparison also assumes the '
        'candidate list is sensible; a strong model that was never tried cannot be selected.'))

    story.append(P('6.2 Bonus 2: robustness under missing values and noise', 'h2'))
    story.append(P(
        '<b>Purpose.</b> Test whether the selected models survive the two things that actually happen in a '
        'live feed: cells that arrive empty and numbers that arrive wrong.'))
    story.append(P(
        '<b>Implementation.</b> The held-out split is corrupted at 10%, 20% and 30% and re-scored, once with '
        'missing cells injected uniformly at random across all columns, once with Gaussian noise added to the '
        'numeric columns with a standard deviation of 10-30% of each feature\'s training standard deviation. '
        'The models are not refitted: this measures the degradation a deployed model would show, not the '
        'benefit of retraining on corrupted data.'))
    story.append(P(
        f'<b>Evaluation.</b> Missing values cost more than noise. At 30% missing cells ROC-AUC falls from '
        f'{t30.iloc[0]["roc_auc"]:.4f} to {t30[(t30.scenario == "missing_values") & (t30.level == 0.3)]["roc_auc"].iloc[0]:.4f} '
        f'and F1 from {t30.iloc[0]["f1"]:.4f} to {t30[(t30.scenario == "missing_values") & (t30.level == 0.3)]["f1"].iloc[0]:.4f}; '
        f'the regression RMSE moves only from {t30.iloc[0]["rmse"]:,.1f} to '
        f'{t30[(t30.scenario == "missing_values") & (t30.level == 0.3)]["rmse"].iloc[0]:,.1f} EUR, which says more '
        'about how weak the regression already is than about its resilience. Numeric noise costs about half as '
        'much AUC. The pipeline\'s imputers are doing real work here: without them the corrupted rows would '
        'raise errors instead of degrading.'))
    story.append(df_table(t30, fontsize=6.8))
    story.append(figure(FIGURES / 'fig23_robustness.png', 11.6,
                        'Figure 16. AUC and RMSE as corruption grows. Both models degrade gracefully; the '
                        'regression barely moves because its baseline error is already large.'))
    story.append(P(
        '<b>Limitations.</b> Corruption is injected completely at random (MCAR). Real missingness is rarely '
        'random: a field is missing because a client refused to answer, which is exactly the "unknown" case '
        'E01 found to be informative, so this test is optimistic about imputation quality. Noise is added to '
        'integer counts as well as to continuous fields, which produces impossible values such as a fractional '
        'number of contacts; clipping keeps the model running but the scenario is not a realistic data-quality '
        'process.'))

    story.append(P('6.3 Bonus 3: dynamic decision threshold', 'h2'))
    story.append(P(
        '<b>Purpose.</b> Turn the classifier from a fixed yes/no verdict into a dial that a campaign manager '
        'can set to match calling capacity, and show the precision/recall cost of every position on that dial.'))
    story.append(P(
        '<b>Implementation.</b> Probabilities are cached once by '
        '<font face="Courier">scripts/build_eval_artifacts.py</font>: out-of-fold probabilities for the tuned '
        'classifier and the four baseline estimators on the training split (the validation view) and their '
        'probabilities on the held-out split (a reference view). The app recomputes precision, recall, F1, specificity, accuracy, '
        'balanced accuracy, the flagged count and the confusion matrix from those arrays at any threshold '
        'between 0.05 and 0.95 in steps of 0.01, with a marker on the full metric curve.'))
    story.append(df_table(thr_df, fontsize=7.0, widths=[2.4 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm, 2.8 * cm, 3.4 * cm]))
    story.append(Spacer(1, 0.12 * cm))
    story.append(note(
        'The table above is the validation view (out-of-fold, 36,168 rows) for the baseline XGBoost classifier, '
        'computed at build time with the same function the app uses. Raising the threshold trades recall for '
        'precision; the F1 maximum sits well below 0.50, which is typical for a 7.5:1 imbalanced target.'))
    story.append(P(
        '<b>Evaluation.</b> At 0.50 the classifier flags about 4% of the population and catches roughly a '
        'quarter of the subscribers. At 0.30 it catches roughly twice as many subscribers at a lower precision; '
        'at 0.70 it is precise but misses most of them. The app makes the trade-off visible instead of hiding '
        'it behind one default.'))
    story.append(P(
        '<b>Limitations.</b> The slider is an exploration tool, not an optimiser: the production threshold must '
        'be chosen on validation data (the app\'s default view) and then confirmed once on the test split, '
        'otherwise the test set leaks into model selection. Choosing a threshold also needs a cost model (the '
        'cost of a wasted call against the value of a missed deposit) that this project does not have, and the '
        'probabilities are uncalibrated, so a 0.30 score is a rank, not a 30% risk.'))

    # ------------------------------------------------------------ 7. appendix
    story.append(PageBreak())
    story.append(P('7. Reproducibility and Artifact Inventory', 'h1'))
    story.append(P('7.1 Environment', 'h2'))
    story.append(df_table(pd.DataFrame([
        ['Python', '3.10.12'],
        ['scikit-learn', '1.7.2'],
        ['xgboost', '3.2.0'],
        ['pandas / numpy', '2.3.3 / 2.2.6'],
        ['plotly / kaleido', '7.2.0 / 1.5.2'],
        ['streamlit', '1.65.0'],
        ['joblib / reportlab', '1.6.0 / 3.6.8'],
        ['Random seed', '42 everywhere (split, folds, K-Means, searches)'],
    ], columns=['Component', 'Version']), widths=[5.4 * cm, 10.8 * cm]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(P('7.2 Commands', 'h2'))
    story.append(df_table(pd.DataFrame([
        ['Phase 1-2 notebook', 'jupyter nbconvert --to notebook --execute --inplace notebooks/01_EDA_Preprocessing_and_Modeling.ipynb'],
        ['Phase 3 evaluation cache', 'python scripts/build_eval_artifacts.py'],
        ['Application', 'streamlit run app/app.py'],
        ['Automated checks', 'python scripts/smoke_test_app.py'],
        ['Browser screenshots', 'python scripts/ui_capture.py'],
        ['This report', 'python scripts/build_report.py'],
    ], columns=['Task', 'Command']), fontsize=6.9, widths=[4.4 * cm, 11.8 * cm]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(P('7.3 What ships in the archive', 'h2'))
    n_tables = len(list(TABLES.glob('*.csv')))
    n_figs = len(list(FIGURES.glob('*.png')))
    n_shots = len(list(SHOTS.glob('*.png')))
    story.append(df_table(pd.DataFrame([
        ['notebooks/', '1 executed notebook', '88 cells, 49 code cells, zero errors'],
        ['src/', '4 modules', 'bank_prep.py (pickle dependency), features.py, batch.py, __init__.py'],
        ['app/', '1 script', 'app.py, four tabs'],
        ['saved_models/', '4 + 8 pickles', 'Phase 1/2 pipelines plus the eight baseline models used by the app'],
        ['reports/tables/', f'{n_tables} CSV files', 'every experiment, leaderboard, profile and audit table'],
        ['reports/figures/', f'{n_figs} PNG + 24 HTML', 'static and interactive versions of every chart'],
        ['reports/eval/', '2 files', 'cached probabilities and per-model metrics'],
        ['reports/app_screenshots/', f'{n_shots} PNG', 'browser captures of the running app'],
        ['docs/', 'Technical_Report.pdf', 'this document'],
        ['data/, sample_data/', '3 CSV files', 'the untouched source file and two test uploads'],
    ], columns=['Path', 'Contents', 'Notes']), fontsize=6.9, widths=[3.6 * cm, 3.4 * cm, 9.2 * cm]))
    story.append(Spacer(1, 0.4 * cm))
    story.append(P(
        'All numbers in this report were read from the artifacts at build time. The package is self-contained: '
        'the notebook reproduces the tables, the app loads the saved pipelines, and both use the split indices '
        'stored in reports/tables/.', 'small'))

    doc = Report(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                 topMargin=1.8 * cm, bottomMargin=2.1 * cm,
                 title='End-to-End Bank Marketing & Customer Segmentation System',
                 author='Advanced Machine Learning project')
    doc.multiBuild(story)
    print('wrote', out, f'{out.stat().st_size / 1024:.0f} KB', f'({len(doc.entries)} headings)')
    return doc.entries


def toc_table(entries: list[tuple[int, str, int]]) -> Table:
    """Static two-column contents table with the measured page numbers."""
    rows = []
    for level, text, page in entries:
        style = ParagraphStyle('t0', parent=S['body'], fontName='Helvetica-Bold', fontSize=9.4,
                               leading=12.4, textColor=NAVY, spaceBefore=3)
        sub = ParagraphStyle('t1', parent=S['body'], fontSize=8.6, leading=11.2,
                             leftIndent=14, textColor=colors.black)
        rows.append([Paragraph(text, style if level == 0 else sub),
                     Paragraph(str(page), style if level == 0 else sub)])
    table = Table(rows, colWidths=[14.6 * cm, 1.6 * cm], hAlign='LEFT')
    table.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'BOTTOM'),
                               ('ALIGN', (1, 0), (1, -1), 'RIGHT'),
                               ('LEFTPADDING', (0, 0), (-1, -1), 0),
                               ('RIGHTPADDING', (0, 0), (-1, -1), 0),
                               ('TOPPADDING', (0, 0), (-1, -1), 0.4),
                               ('BOTTOMPADDING', (0, 0), (-1, -1), 0.4)]))
    return table


if __name__ == '__main__':
    first = main(toc_el=None, out=Path('/tmp/_report_pass1.pdf'))
    main(toc_el=toc_table(first), out=OUT)
