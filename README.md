# Kestrel Home — Returns Risk (Variant A), V2

Leakage-aware pre-dispatch return-risk scoring for the Kestrel Home assignment. This release benchmarks several model families and uses a scikit-learn Logistic Regression pipeline as the production model.

> **Accuracy outcome:** We did not achieve 95% on the leakage-safe chronological holdout. The best exploratory threshold result among tested models was 89.70% accuracy for Logistic Regression on the latest holdout; the fixed operating threshold of 0.40, selected from earlier folds, scored 89.60%. Do not claim 95%.

## Contents

```text
kestrel-returns-risk-v2/
├── app/
│   └── main.py                      # FastAPI endpoint and employee browser screen
├── data/
│   └── README_DATA.md               # How to place source files locally
├── evidence/
│   ├── data_audit.json
│   ├── failure_analysis.md
│   ├── leakage_demo.md              # Shows why a false 95.53% is leakage
│   ├── leakage_demo.json
│   ├── model_benchmark_latest_holdout.csv
│   ├── rolling_validation_metrics.csv
│   ├── validation_metrics.json
│   ├── latest_holdout_confusion_matrix.csv
│   ├── threshold_economics.csv
│   └── charts and score/feature diagnostics
├── models/
│   ├── returns_model.joblib         # Trained Logistic Regression pipeline
│   └── model_metadata.json
├── src/
│   ├── features.py                  # Dispatch-time-safe feature engineering
│   └── train.py                     # Validation, final fit and predictions.csv
├── predictions.csv                  # Required submission file (2,096 rows)
├── memo-to-ritu.md                  # One-page business memo
├── submission-form.md               # Completed from the assignment brief
├── recording_script.md              # Under-three-minute walkthrough
├── requirements.txt
└── requirements-benchmark.txt      # Optional packages for model comparison
```

## What the files showed

- `train.csv`: 11,155 rows, but 10,504 unique `order_id` values. There are 651 duplicate partner-feed re-import rows. Duplicates agree on the target and order details; training deduplicates them by `order_id`, preferring the CRM copy.
- Deduplicated target prevalence: 1,200 / 10,504 = 11.42% returned.
- Train covers 1 April 2025 to 30 June 2026. The latest labelled holdout is 1 April to 30 June 2026 (2,126 orders).
- Test contains 2,096 rows for 1 July to 30 September 2026. `predictions.csv` preserves the exact `sample_submission.csv` order and columns.
- `order_value_inr` in October 2025 is 100x the product-list-price-after-discount expectation. The feature builder divides those October values by 100; Finance should verify the source gateway issue.

## Why the tempting 95% result is rejected

The operations policy says a return is raised and approved before logistics schedules reverse pickup and the service system records `REVERSE_PICKUP`. The email thread says service/pickup fields were pulled as of export day. They are not safe pre-dispatch inputs.

A one-rule historical diagnostic (`last_service_event_type == REVERSE_PICKUP`) achieves **95.53% accuracy** on the latest historical holdout. It is post-return leakage, not prediction. The unlabelled dispatch snapshot has only `NONE` and `INSTALL_BOOKED` events and zero non-null pickup timestamps. See `evidence/leakage_demo.md`. The production model excludes `last_service_event_type` and `pickup_scheduled_at`.

## Model selection and validation

We compared Logistic Regression, CatBoost, LightGBM, XGBoost, Random Forest, Extra Trees, HistGradientBoosting and GradientBoosting on the same latest temporal holdout. The full results are in `evidence/model_benchmark_latest_holdout.csv`.

Logistic Regression (`C=0.08`, one-hot encoded categoricals, median-imputed and scaled numeric features) was selected for its best tested ranking metrics and marginally strongest accuracy result:

| Latest chronological holdout | Result |
|---|---:|
| Orders / returns | 2,126 / 245 |
| Accuracy at preselected 0.40 threshold | 89.60% |
| No-return baseline accuracy | 88.48% |
| Precision / recall at 0.40 | 65.0% / 21.2% |
| ROC-AUC | 0.788 |
| PR-AUC (average precision) | 0.415 |
| Brier score | 0.085 |

The fixed 0.40 classification threshold is derived from the first two temporal folds' accuracy-optimal thresholds (0.381 and 0.421), not tuned on the latest holdout. On the latest holdout its accuracy is 89.60%. Logistic Regression's best threshold found *on that holdout* was 0.404 and gave 89.70%; this is an exploratory upper estimate, not an unbiased test score.

The chronological folds use expanding training windows:

| Validation period | Accuracy @ 0.40 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Oct–Dec 2025 | 89.48% | 0.769 | 0.337 |
| Jan–Mar 2026 | 89.04% | 0.771 | 0.385 |
| Apr–Jun 2026 | 89.60% | 0.788 | 0.415 |

Accuracy is not the operational objective on its own. At threshold 0.40, recall is only 21.2%; the classification threshold misses many returns. The separate 0.12 confirmation-call threshold is derived from the policy cost arithmetic and is for call prioritisation, not binary classification.

## Business economics

Policy assumptions:

- Return handling cost: ₹1,150, excluding refund.
- Completed confirmation call: ₹45.
- Calls prevented about 35% of returns on called orders in the historical pilot.
- A dispatch hold longer than 24 hours is followed by customer cancellation about 12% of the time; the pack does not state the rupee cost of those cancellations.

Break-even probability for a call under those assumptions is ₹45 / (0.35 × ₹1,150) = 11.18%. We use a rounded 0.12 score threshold for the confirmation-call review queue, subject to a controlled pilot and Shield retention handling.

On the latest labelled holdout, 595 orders score at least 0.12; 156 of them were returns. Applying the 35% policy prevention estimate yields 54.6 expected prevented returns, ₹62,790 gross avoided handling cost less ₹26,775 call spend = **₹36,015 estimated net handling-cost benefit** for the cohort. This is not a causal estimate or guaranteed saving; validate with a controlled pilot.

**Recommendation:** do not automatically hold orders solely on this score. Start with a monitored confirmation-call pilot; manually review and protect high-lifetime-value Shield members.

## Setup on Windows

Use Python 3.11. Extract the ZIP and open the project directory in VS Code.

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The trained model is included, so the service can start immediately without paid API keys or source CSV files:

```cmd
uvicorn app.main:app --reload
```

Open:

- Employee screen: http://127.0.0.1:8000/
- Health: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

`POST /predict` accepts one order as JSON and returns `return_risk_score`, `risk_level`, employee-readable positive model contributions, and a recommendation. If lookup CSVs are absent, the API still runs but reports that lookup-derived features may be missing. Add the local customer and product lookups for full feature coverage.

## Re-training and regenerating predictions

Put the five original CSVs from the assignment pack in `data/` using these exact names:

```text
data/train.csv
data/test_unlabelled.csv
data/customers.csv
data/products.csv
data/sample_submission.csv
```

Then run:

```cmd
python src/train.py
```

This deduplicates orders, validates chronologically, writes the model to `models/returns_model.joblib`, refreshes the evidence folder, and regenerates root `predictions.csv` in sample-submission order.

Optional: to reproduce the comparison with the tree model families, install `requirements-benchmark.txt` in addition to the base requirements. The benchmark output in `evidence/model_benchmark_latest_holdout.csv` is already included.

## Data privacy

The source pack contains customer and operational data. The operations policy says the data may be shared with approved vendors for analysis but must not be published or shared beyond the engagement team. Raw source CSVs are excluded from this ZIP. Keep any repository containing `predictions.csv`, the trained model or customer-linked artefacts private and access-controlled. Do not upload the data pack to a public GitHub repository.

## Important limitations

1. The requested 95% accuracy is not supported by leakage-safe pre-dispatch evidence.
2. Test labels are unavailable; 2,096 scores are predictions, not verified outcomes.
3. Customer/Shield reference fields have no effective-dated history in the supplied pack; verify they represent the state at each order date.
4. Finance should verify the October 2025 value correction.
5. The 35% call-prevention rate is a pilot assumption; evaluate it with a controlled experiment.
6. The cost of a cancelled/held order is not specified, so no automatic hold policy is recommended.


## Score consistency check (V2.1)

The batch prediction generator and the single-order API now call the same `src.inference.score_orders()` function. This prevents preprocessing drift. To reproduce a row from `predictions.csv`, the single-order API must receive exactly the same order fields and must load both reference tables (`customers.csv` and `products.csv`). The API now refuses to score if either lookup table is unavailable rather than silently producing a different probability.

Keep all original assignment data private and put the following files in the project's `data/` directory: `train.csv`, `test_unlabelled.csv`, `customers.csv`, `products.csv`, and `sample_submission.csv`. Then run:

```powershell
python src/check_prediction_parity.py
```

The parity check should report zero rows differing from `predictions.csv` by more than `1e-7`. The API's `/health` response shows whether both lookups were loaded and their full paths. It also checks the parent project's `data/` folder to support a nested extraction layout.

The employee screen opens with the real first test row (`KO2610504`) as a known comparison example. With the original reference files loaded, it should score about 11.737% (shown as 11.74%). The saved CSV stores eight decimal places, while the screen displays two decimal places. Small rounding differences are expected; several percentage points are not.

After putting `test_unlabelled.csv` in `data/`, compare an exact test order against the saved CSV by opening `/compare-test-order/KO2610504` (replace the ID as needed). This route returns the recomputed batch-equivalent score, the stored CSV score, and their absolute difference.
