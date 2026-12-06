# Evidence and failure analysis — Logistic Regression V2

## Validation design

- Deduplicated on `order_id`; 10,504 unique labelled orders remain after removing 651 partner-feed duplicate rows.
- Expanding chronological validation, with training data strictly earlier than each validation period.
- Latest holdout: 1 April–30 June 2026; 2,126 orders and 245 returns (11.5%).
- ROC-AUC 0.788; PR-AUC 0.415; Brier score 0.085.

## Accuracy result

- At the classification threshold of 0.40, fixed before the latest holdout: accuracy 89.6%; precision 65.0%; recall 21.2%; F1 0.320.
- Baseline (predict no return for every order): 88.5%.
- Confusion matrix: TN=1,853, FP=28, FN=193, TP=52.
- The 95% accuracy target was **not achieved**. It must not be reported as achieved.

## Model comparison

The same latest temporal holdout was used to benchmark Logistic Regression, CatBoost, LightGBM, XGBoost, Random Forest, Extra Trees, HistGradientBoosting and GradientBoosting. Logistic Regression ranked best on the tested probability metrics. See `model_benchmark_latest_holdout.csv` for all model results. Its best accuracy after threshold search on that holdout was 89.70%; the production threshold of 0.40 was fixed from the earlier rolling windows rather than tuned on the latest holdout.

## Confirmation-call economics at score >= 0.12

- Calls recommended: 595 of 2,126.
- Actual returns among the called group: 156 (26.2% precision).
- Estimated returns prevented at the policy's 35% pilot rate: 54.6.
- Estimated avoided handling cost: Rs 62,790; call cost: Rs 26,775; net: Rs 36,015.
- This is an assumption-based backtest, not a causal estimate. Run a controlled pilot.

## Leakage check: why a misleading 95% is possible

`last_service_event_type` is excluded. In the latest historical holdout, the simple rule `last_service_event_type == REVERSE_PICKUP` gives 95.53% accuracy. See `leakage_demo.md` for the exact calculation and confusion matrix. This result is invalid for pre-dispatch use because the service event is recorded after return approval. This field is created after a return request/approval and is not available at the dispatch decision point. The test snapshot has no non-null pickup timestamps and its event categories differ from the historical post-order categories. Using these columns would give a false historical score and fail at the actual prediction point.

## Known limits

1. The 95% request is not supported by leakage-safe, pre-dispatch features. The latest holdout is materially below the target.
2. Return recall remains limited at the accuracy threshold; high accuracy is not equivalent to capturing most returns.
3. October 2025 payment-gateway order values appear 100x the catalogue-based expected value and are normalised in the feature function. Finance should verify the source correction.
4. Shield and customer reference values have no effective-dated history in the pack. Verify that these values reflect the state at each order date.
5. The confirmation-call prevention rate is a pilot estimate. Validate it experimentally before scaling.
6. The policy cites 12% cancellation on dispatch holds longer than 24 hours but does not give the cost of a cancellation/lost sale; automatic holds are not recommended.
7. Test outcomes are unavailable. `predictions.csv` contains risk scores, not measured test accuracy.
