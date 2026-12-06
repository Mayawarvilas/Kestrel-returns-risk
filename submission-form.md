# Kestrel Home — Task 1 V1 Submission Form (completed working copy)

> The supplied pack did not include a separate `submission-form.md` template. This completed working copy answers each disclosure item in the assignment brief; transfer it into any official template if one is provided separately.

## 1. Expected score before submission

- **Expected hidden-set accuracy:** approximately 88–90% at a fixed classification threshold around 0.40. I do not expect 95% based on the time-based validation evidence.
- **Expected ranking quality:** ROC-AUC approximately 0.77–0.79 and PR-AUC approximately 0.37–0.42.
- **Why:** the three expanding chronological validation windows returned accuracy at 0.40 of 89.48%, 89.04% and 89.60%, with ROC-AUC of 0.769, 0.771 and 0.788. The latest holdout baseline from predicting no returns is already 88.48%. The data does not support a credible 95% claim using dispatch-time-safe information.
- **Uncertainty:** test outcomes are withheld. Hidden performance may differ because of time drift, customer/product mix and the timing of reference-table fields.

## 2. Deliverables

- [x] `predictions.csv` — 2,096 rows with exactly `order_id,score`; higher score means higher estimated return risk.
- [x] Working service — `POST /predict` accepts a single order JSON record and returns a score, reasons and recommended action.
- [x] Employee screen — `GET /` serves the browser interface and calls the API.
- [x] Evidence — chronological validation, model comparison, confusion matrix, cost simulation, leakage demonstration, score distribution and failure analysis.
- [x] One-page memo — `memo-to-ritu.md`.
- [ ] Screen recording — to be captured locally using `recording_script.md`; must be three minutes or less.

## 3. Model and validation

- Selected production model: Logistic Regression (`C=0.08`) with one-hot encoded categoricals and imputed/scaled numeric inputs.
- Compared alternatives: CatBoost, LightGBM, XGBoost, Random Forest, Extra Trees, HistGradientBoosting and GradientBoosting. Latest-holdout comparison is in `evidence/model_benchmark_latest_holdout.csv`.
- Training data: 10,504 unique order IDs after removing 651 partner-feed duplicate imports.
- Deduplicated historical return rate: 11.42% (1,200 / 10,504).
- Latest holdout: 2,126 orders / 245 returns; ROC-AUC 0.788; PR-AUC 0.415; Brier score 0.085.
- Accuracy at the fixed 0.40 threshold: 89.60%; precision 65.0%; recall 21.2%.
- Best threshold found by exploring the latest holdout was 0.404 with 89.70% accuracy; this exploratory number is not the unbiased production estimate. The deployed diagnostic threshold 0.40 was set using the two earlier folds.
- Confirmation-call threshold: 0.12. Latest holdout: 595 calls recommended, 156 actual returns in that group, estimated net handling-cost benefit ₹36,015 under policy assumptions.
- **95% target:** not achieved using leakage-safe pre-dispatch features. The 95.53% service-event rule is documented as invalid leakage and is not used by the model.

## 4. Decisions and assumptions

1. Deduplicate by `order_id`, retaining the CRM copy if a CRM and partner-feed copy exist. Duplicate groups had matching order details and agreeing labels.
2. Exclude `last_service_event_type` and `pickup_scheduled_at`: return approval precedes reverse pickup scheduling and the service event, and email notes say service/pickup values were pulled as of export day.
3. Do not use raw `delivery_note` text because it may contain gate/access or address details. The feature builder discards the text.
4. Normalize October 2025 `order_value_inr` by dividing by 100. Observed values were 100x catalogue price after discount; Finance should confirm the gateway issue.
5. Use expanding chronological validation rather than a random split.
6. Use ₹1,150 as return handling cost, not the email's ₹600 estimate; use ₹45 per completed call and the policy's 35% prevention estimate.
7. Use 0.12 as the call-review threshold because the policy-only break-even probability is ₹45 / (0.35 × ₹1,150) = 11.18%, rounded to 0.12.
8. Recommend calls/manual review, not automatic dispatch holds. The pack gives approximately 12% cancellation for holds longer than 24 hours but no rupee cost for lost sales/cancellations.
9. Shield membership is considered in the score, but Shield orders should receive retention-aware handling, not automatic holds.

## 5. Tools and AI disclosure

- AI assistant: ChatGPT (GPT-6) for analysis planning, code assistance, comparing results, reviewing the data-quality/leakage risks and drafting documentation.
- Local stack: Python, Pandas, NumPy, scikit-learn, Joblib, FastAPI, Pydantic, Uvicorn and Matplotlib.
- Optional model benchmark packages: CatBoost, LightGBM and XGBoost.
- External model APIs / paid inference: none. No paid API key is required by the service.
- Incremental API/cloud inference spend: ₹0. Local machine compute and any existing ChatGPT subscription costs are not allocated to this project.

## 6. What was discarded

- CatBoost V1 as production model: it was a strong baseline but Logistic Regression slightly outperformed it on latest-holdout ROC-AUC, PR-AUC and threshold-optimised accuracy.
- LightGBM, XGBoost, Random Forest, Extra Trees and the gradient-boosting alternatives: lower latest-holdout results in the benchmark run.
- Post-order service/pickup fields: they create an apparent >95% accuracy result but leak outcome information.
- Duplicate partner-feed copies: they over-weighted some orders.
- Uncorrected `order_value_inr`: October 2025 gateway values were 100x catalogue expectation.
- Random row-level validation: it does not reflect a future dispatch snapshot.
- Automatic dispatch hold: cancellation impact is not priced in the pack.
- 95% accuracy claim: it is not supported by the valid holdout evidence.

## 7. Limitations and outstanding checks

- Test outcomes are not available; the 2,096 scores are not verified classifications.
- Accuracy at the chosen threshold remains close to the majority-class baseline; return recall is limited. Use the separate call queue as a pilot, not an automated block.
- Confirm October gateway scaling with Finance.
- Confirm Shield status and customer reference attributes are time-valid as of order placement.
- Validate the 35% confirmation-call prevention assumption with a controlled pilot.
- Finance must quantify cancellation/lost-margin cost before any dispatch-hold policy is considered.
- Keep raw source data, predictions and model artefacts in a private, access-controlled engagement repository. Do not publish the data pack or predictions publicly.

## 8. Proposed operating action

Run a monitored confirmation-call pilot for scores ≥ 0.12, protect Shield customer experience with a retention-led script, report contact and return outcomes weekly, and do not automatically hold orders on this score alone.
