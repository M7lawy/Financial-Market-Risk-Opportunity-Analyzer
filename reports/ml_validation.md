# ML Baseline and Time-Series Validation

**Omar Mohamed Marzouk · DEPI Final Project**

## Prediction task

The baseline uses two independent Logistic Regression models. Risk is a closing-price decline greater than 2% after five trading sessions. Opportunity is a closing-price increase greater than 2% over the same horizon. Each model uses information available at the current session's close.

## Dataset and validation

The notebook reads `data/features.csv`, which contains 18,828 rows for 15 symbols from November 29, 2021 to November 27, 2026. Each target has 75 missing labels because the last five sessions for each symbol lack subsequent observations. The pipeline retains these sessions while identifying each label's end date and excludes unlabeled rows from model fitting and scoring.

Inputs include the closing price, trailing returns, rolling volatility, moving averages, RSI, and relative volume. The baseline excludes the daily news count because the export does not establish whether each article was available by the closing bell.

I used the earliest 80% of unique trading dates for development and the latest 20% for the final holdout. Inside development, five expanding-window folds evaluated the model on successive date blocks. All symbols on the same date belong to the same time block. A training row is eligible only if its fifth future trading session is strictly before evaluation begins. Validation rows also need their label end dates to precede the holdout. The pipeline fits median imputation, standard scaling, and Logistic Regression on each training window.

## Results

The final holdout starts on December 2, 2025. Each model used 15,015 training rows and 3,663 labeled holdout rows.

| Target | Mean CV ROC-AUC ± SD | Holdout ROC-AUC | Average precision | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Risk | 0.593 ± 0.045 | 0.591 | 0.352 | 0.456 | 0.066 | 0.116 |
| Opportunity | 0.573 ± 0.045 | 0.578 | 0.374 | 0.633 | 0.017 | 0.033 |

The models showed modest ranking ability. At the default threshold of 0.50, the Risk model caught 68 of 1,026 positive cases and the Opportunity model caught 19 of 1,107. The latter's precision of 0.633 therefore reflects a small number of positive predictions. These results describe performance on the sampled symbols and historical period.

## Model comparison handoff

Use `load_features`, `make_splits`, and `evaluate_split` from `src/ml_pipeline.py`. Pass a fresh classifier with `estimator=` to evaluate a candidate on the same date blocks and metric definitions. Select settings from cross-validation and reserve the holdout for final reporting. Run `notebooks/ml_baseline_english.ipynb` for the split audit and complete fold results.
