# Bank Marketing - Phase 1, 2 and 3

End-to-end Advanced Machine Learning project on the UCI Bank Marketing dataset
(`bank-full.csv`, 45,211 rows x 17 columns, semicolon separated):

* **Phase 1** data audit, feature engineering and a leakage-safe preprocessing pipeline
* **Phase 2** exploratory analysis (10 questions, 5 insights), 8 supervised estimators, 9 controlled
  experiments, K-Means++ and hierarchical segmentation, 2 bonus challenges
* **Phase 3** the Streamlit application, the third bonus challenge (dynamic decision threshold) and
  the technical report PDF

## Team

| Student Name | Section | Student Code | Grade |
|---|---|---|---|
| Mohamed Abdullah Ramadan Qasem | | | |
| Mohamed Ahmed Ahmed Ali Aboulkheir | | | |

## Quick start

```bash
cd bank-marketing-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app/app.py          # the application, http://localhost:8501
```

`app/app.py` adds the project root to `sys.path` and imports `src.bank_prep` before it unpickles
anything. That import is mandatory: the saved pipelines contain custom transformers from that
module, so loading them without it raises `ModuleNotFoundError: No module named 'src'`.

## Layout

```
bank-marketing-ml/
  app/app.py                             Streamlit application (4 tabs)
  data/bank-full.csv                     raw source file, untouched
  docs/Technical_Report.pdf              final technical report (21 pages)
  notebooks/01_EDA_Preprocessing_and_Modeling.ipynb   executed end to end, zero errors
  requirements.txt                       pinned runtime
  scripts/
    build_eval_artifacts.py              caches per-model evaluation probabilities + baseline models
    build_report.py                      regenerates docs/Technical_Report.pdf from the artifacts
    smoke_test_app.py                    22 automated checks (batch paths + Streamlit AppTest)
    ui_capture.py                        optional: real-browser screenshots of the running app
  src/
    bank_prep.py                         custom transformers used by the saved pipelines
    features.py                          feature engineering shared by the app and the scripts
    batch.py                             crash-proof batch helpers (delimiter, alignment, cleaning)
  saved_models/
    preprocessor_pipeline.pkl            ColumnTransformer fitted on X_train only
    best_regressor.pkl                   full pipeline (preprocessing + model)
    best_classifier.pkl                  full pipeline (preprocessing + model)
    clustering_model.pkl                 full pipeline (preprocessing + K-Means++)
    phase3/clf_*.pkl, reg_*.pkl          the tuned classifier plus the four baseline estimators per task
  sample_data/
    sample_clean.csv                     20 held-out rows, as delivered
    sample_messy.csv                     20 rows with shuffled columns, missing cells, "unknown"
  reports/
    SUMMARY.md                           one-page summary of the Phase 1/2 results
    tables/*.csv                         30 evaluation tables (+ split indices)
    figures/*.png, *.html                every chart, static and interactive
    eval/clf_predictions.npz             out-of-fold and test probabilities per classifier
    eval/model_metrics.json              per-model validation and test scores
    app_screenshots/*.png                browser captures used in the report
```

## Running the notebook (Phase 1 and 2)

```bash
jupyter nbconvert --to notebook --execute --inplace \
    notebooks/01_EDA_Preprocessing_and_Modeling.ipynb
```

Run from the project root: every path in the notebook is relative to it. Set `FAST=1` in the
environment for a ~2-minute smoke run on a 6,000-row subsample with 2 CV folds. A full run takes
about 5 minutes and rewrites `reports/tables/`, `reports/figures/` and `saved_models/`.

## The application (Phase 3)

Four tabs:

1. **Overview & EDA** - objectives, dataset metrics measured from the file, and eight interactive
   Plotly charts (pie, line, area, histogram, box, bar, scatter, bubble) rebuilt live from
   `data/bank-full.csv`, plus the 10 questions, the 5 insights and the before/after preprocessing
   figures.
2. **Single prediction** - dropdowns for the categorical fields, validated numeric inputs, then the
   subscription probability (gauge + label), the estimated yearly balance in EUR and the assigned
   K-Means++ segment with its profile.
3. **Batch prediction** - CSV upload with automatic `,` / `;` detection, column alignment by name,
   a clear error (never a crash) when a required column is missing, imputation of missing cells,
   tolerance of unseen categories, clipping of extreme values, and CSV export of the scored file.
4. **Models & bonus challenges** - model switching, the E01-E09 tables, the leaderboards, the
   robustness charts, and the Bonus 3 threshold slider (0.05-0.95, default 0.50) that recomputes
   precision, recall, F1, specificity, accuracy and the confusion matrix live.

The threshold slider defaults to **out-of-fold validation probabilities** from the training split,
because that is the view a production threshold may be chosen on. The held-out test view is offered
as a reference only: picking a threshold that maximises F1 on the test split would leak it into
model selection.

### Batch input requirements

Any CSV containing the 15 pre-call client columns (`age`, `job`, `marital`, `education`, `default`,
`balance`, `housing`, `loan`, `contact`, `day`, `month`, `campaign`, `pdays`, `previous`,
`poutcome`). `y` and `duration` may be present and are ignored. Extra columns are ignored with a
notice; a missing required column stops the run with a message that names it.

## Verifying the build

```bash
python scripts/smoke_test_app.py     # 22 checks: batch edge cases + every app tab via AppTest
python scripts/build_report.py       # rebuilds docs/Technical_Report.pdf from the artifacts
```

`ui_capture.py` is optional and needs Chrome; it drives the running app and writes
`reports/app_screenshots/`.

## Leakage policy (the part markers check first)

| Task | Target | Excluded |
|---|---|---|
| Classification | `y` | the label itself, `duration` (only known after the call) |
| Regression | `balance` | `y`, `duration`, `contact`, `day`, `month`, `campaign`, `balance_to_age_ratio` |
| Clustering | none | `y`, `balance`, `balance_to_age_ratio`, `duration`, current-campaign fields, `pdays` |

`balance_to_age_ratio` is engineered for EDA only: `balance = ratio x age` would reconstruct the
regression target exactly. The notebook asserts this in code.

Negative balances (3,766 clients, 8.33%) are retained: an overdraft is a real account state, those
clients have their own conversion behaviour, and deleting them would remove 8% of the population
from every average the campaign team reads.

## Validation vs held-out

Every experiment and every model is scored by 5-fold cross-validation on the training split only
(`random_state=42`). Model selection uses those validation scores. The 20% test split is used
exactly once, at the end, to report the final numbers for the selected models.

## Using the saved models in your own code

```python
import sys, joblib, pandas as pd
sys.path.insert(0, '/path/to/bank-marketing-ml')     # src/ must be importable
from src.bank_prep import unknown_to_nan, QuantileClipper   # required by the pickles

clf = joblib.load('saved_models/best_classifier.pkl')
prep = joblib.load('saved_models/preprocessor_pipeline.pkl')

df = pd.read_csv('sample_data/sample_clean.csv', sep=',')
df['was_previously_contacted'] = (df['pdays'] != -1).astype(int)
df['num_loans'] = df['housing'].eq('yes').astype(int) + df['loan'].eq('yes').astype(int)
df['contact_intensity'] = df['campaign'] / (df['previous'] + 1)
proba = clf.predict_proba(df[clf.feature_names_in_])[:, 1]
```

`src/features.py` does the same feature building for all three tasks, using the exact
`feature_names_in_` order of each saved pipeline.
