# Validation summary — Logistic Regression V2

## Data used

- Labelled file: 11,155 rows, 10,504 unique order IDs after deduplication.
- Removed 651 partner-feed re-import rows. Duplicate groups agree on returned label and match on the other order fields apart from `source`.
- Deduplicated labels: 9,304 non-returns and 1,200 returns (11.42%).
- Unlabelled snapshot: 2,096 orders dated 1 July–30 September 2026.
- Customer and product lookup tables matched every training order.

## Model comparison

Logistic Regression (`C=0.08`) was selected after comparing Logistic Regression, CatBoost, LightGBM, XGBoost, Random Forest, Extra Trees, HistGradientBoosting and GradientBoosting on the latest chronological holdout. See `model_benchmark_latest_holdout.csv`.

## Latest forward holdout: 1 April–30 June 2026

| Metric | Result |
|---|---:|
| Orders | 2,126 |
| Returns | 245 (11.5%) |
| ROC-AUC | 0.788 |
| Average precision | 0.415 |
| Brier score | 0.085 |
| Accuracy at preselected threshold 0.40 | 89.60% |
| Majority-class accuracy | 88.48% |
| Precision at 0.40 | 65.0% |
| Recall at 0.40 | 21.2% |

The latest-holdout threshold search found 0.404 with 89.70% accuracy, but it was optimised on the same holdout and is exploratory. The 0.40 reporting threshold was determined from the two earlier windows.

## Operating-call backtest at score >= 0.12

| Measure | Result |
|---|---:|
| Calls in holdout | 595 |
| Returns in call group | 156 (26.2%) |
| Share of all returns in call group | 63.7% |
| Estimated returns prevented (35%) | 54.6 |
| Avoided handling cost (₹1,150 each) | ₹62,790 |
| Completed-call cost (₹45 each) | ₹26,775 |
| Estimated net benefit | **₹36,015** |

This is a policy-assumption backtest, not a causal or guaranteed saving figure. It excludes refunds and unmeasured service/customer-retention effects.

## Rolling chronological validation

| Window | Accuracy @ 0.40 | ROC-AUC | Average precision | Estimated call net benefit |
|---|---:|---:|---:|---:|
| Oct–Dec 2025 | 89.48% | 0.769 | 0.337 | ₹27,320 |
| Jan–Mar 2026 | 89.04% | 0.771 | 0.385 | ₹34,748 |
| Apr–Jun 2026 | 89.60% | 0.788 | 0.415 | ₹36,015 |

The 95% accuracy target was not achieved with valid pre-dispatch features. A simple post-return service-event rule gives 95.53% on the historical holdout, but it is leakage; see `leakage_demo.md`. Test labels are unavailable, so true performance on the 2,096 unlabelled orders is unknown.
