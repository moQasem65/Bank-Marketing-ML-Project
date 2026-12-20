# Bank Marketing - Phase 1 & 2 summary

Dataset: bank-full.csv, 45,211 rows x 17 columns.

## Selected models (validation -> held-out)

| task | model | variant | validation | held-out |
|---|---|---|---|---|
| regression | XGBoost_tuned | E06_tuned | RMSE 3,009.4 | RMSE 2,887.5 |
| classification | XGBoost_tuned | E06_tuned | ROC-AUC 0.7989 | ROC-AUC 0.8046 |

## Experiments

- E01 (regression): best rmse = unknown_to_nan_imputed -> rmse = 3017.6006
- E01 (classification): best roc_auc = unknown_as_category -> roc_auc = 0.7629
- E02 (regression): best rmse = retain_extremes -> rmse = 3017.6215
- E02 (classification): best roc_auc = clip_1_99_pct -> roc_auc = 0.7645
- E03 (regression): best rmse = no_scaling -> rmse = 3017.6215
- E03 (classification): best roc_auc = standard_scaler -> roc_auc = 0.7629
- E04 (regression): best rmse = original_features -> rmse = 3017.6104
- E04 (classification): best roc_auc = plus_engineered_features -> roc_auc = 0.7629
- E05 (regression): best rmse = no_pca -> rmse = 3017.6215
- E05 (classification): best roc_auc = no_pca -> roc_auc = 0.7629
- E06 (regression): best rmse = tuned_randomizedsearch -> rmse = 3009.4295
- E06 (classification): best roc_auc = tuned_randomizedsearch -> roc_auc = 0.7989
- E07 (regression): best rmse = single_tree -> rmse = 3064.7324
- E07 (classification): best roc_auc = adaboost_80_trees -> roc_auc = 0.7825
- E08 (clustering): best silhouette = k-means++ (n_init=10) -> silhouette = 0.2149
- E09 (clustering): best silhouette = Agglomerative Ward (k=4) -> silhouette = 0.2213

## Artifacts

- saved_models/best_classifier.pkl (159.0 KB)
- saved_models/best_regressor.pkl (232.9 KB)
- saved_models/clustering_model.pkl (147.9 KB)
- saved_models/preprocessor_pipeline.pkl (6.0 KB)
- sample_data/sample_clean.csv (1.7 KB)
- sample_data/sample_messy.csv (1.8 KB)
- reports/tables: 30 CSV | reports/figures: 25 PNG + 24 HTML