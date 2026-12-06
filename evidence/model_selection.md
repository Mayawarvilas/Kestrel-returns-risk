# Model selection notes

## Alternative models tried

The latest labelled window (1 April–30 June 2026; 2,126 orders) was held out chronologically after training on earlier orders. All models used the same leakage-safe feature set. The table below is in `model_benchmark_latest_holdout.csv`.

| Model | Exploratory best accuracy on holdout | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Logistic Regression | 89.70% | 0.788 | 0.415 |
| CatBoost | 89.56% | 0.778 | 0.402 |
| HistGradientBoosting | 89.46% | 0.770 | 0.378 |
| Random Forest | 89.32% | 0.764 | 0.370 |
| GradientBoosting | 89.32% | 0.778 | 0.393 |
| XGBoost | 89.28% | 0.756 | 0.372 |
| Extra Trees | 89.28% | 0.762 | 0.367 |
| LightGBM | 89.04% | 0.767 | 0.358 |

The best-accuracy threshold in this table is searched on the same holdout and is therefore an exploratory comparison only, not a clean estimate of future accuracy. Logistic Regression's best threshold on this holdout was 0.404. For the final report, threshold 0.40 was fixed from the earlier rolling windows, giving 89.60% on the latest holdout.

## Why Logistic Regression was selected

- It produced the strongest tested ROC-AUC, PR-AUC and exploratory accuracy on the latest holdout.
- It is lightweight, explainable by per-feature coefficient contributions, and runs locally with scikit-learn.
- It does not need an external inference API or paid key.

## Why not promise 95%

The strongest leakage-safe result is below 90% on the latest holdout. A 95.53% historical result is attainable only by reading the post-return `REVERSE_PICKUP` service event. The evidence pack documents why it is leakage and why it is absent from the most recent dispatch snapshot. It is excluded from production.
