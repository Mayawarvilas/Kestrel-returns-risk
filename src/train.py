"""Train the leakage-safe Logistic Regression model and create submission artefacts.

Run from the repository root after putting the five private CSVs in data/:
    python src/train.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve, precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
EVIDENCE = ROOT / "evidence"
for folder in (MODELS, EVIDENCE):
    folder.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
from src.features import (  # noqa: E402
    build_features, CATEGORICAL_FEATURES, FEATURE_COLUMNS,
    EXCLUDED_POST_ORDER_FIELDS,
)
from src.inference import score_orders  # noqa: E402

MODEL_C = 0.08
CLASSIFICATION_THRESHOLD = 0.40  # derived from the first two rolling folds (~0.401)
CALL_THRESHOLD = 0.12             # policy break-even is 45 / (0.35 * 1,150) = 0.1118
RETURN_HANDLING_COST_INR = 1150.0
CALL_COST_INR = 45.0
CALL_RETURN_PREVENTION_RATE = 0.35
FOLDS = [
    ("2025-10-01", "2026-01-01"),
    ("2026-01-01", "2026-04-01"),
    ("2026-04-01", "2026-07-01"),
]


def load_inputs():
    required = ["train.csv", "test_unlabelled.csv", "customers.csv", "products.csv", "sample_submission.csv"]
    missing = [name for name in required if not (DATA / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing data files: " + ", ".join(missing) +
            ". See README.md -> Data setup. Keep raw Kestrel files local/private."
        )
    return (
        pd.read_csv(DATA / "train.csv"),
        pd.read_csv(DATA / "test_unlabelled.csv"),
        pd.read_csv(DATA / "customers.csv"),
        pd.read_csv(DATA / "products.csv"),
        pd.read_csv(DATA / "sample_submission.csv"),
    )


def deduplicate_orders(train: pd.DataFrame):
    if train["order_id"].isna().any():
        raise ValueError("train.csv contains missing order_id values")
    duplicated = train[train["order_id"].duplicated(keep=False)]
    conflicts = train.groupby("order_id")["returned"].nunique(dropna=False)
    if (conflicts > 1).any():
        raise ValueError("Duplicate order_id values have conflicting returned labels")
    if len(duplicated):
        varying = duplicated.groupby("order_id").nunique(dropna=False).max()
        unexpected = [c for c in varying[varying > 1].index if c != "source"]
        if unexpected:
            raise ValueError("Duplicate order_ids differ beyond source: " + ", ".join(unexpected))
    priority = train.get("source", pd.Series("crm", index=train.index)).map({"crm": 0, "partner_feed": 1}).fillna(2)
    clean = train.assign(_source_priority=priority).sort_values(["order_id", "_source_priority"])
    clean = clean.drop_duplicates("order_id", keep="first").drop(columns="_source_priority").copy()
    return clean, int(len(train) - len(clean))


def make_pipeline() -> Pipeline:
    numeric = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
            ]), CATEGORICAL_FEATURES),
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler(with_mean=False)),
            ]), numeric),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(C=MODEL_C, max_iter=2000, solver="liblinear", random_state=42)),
    ])


def binary_metrics(y_true, scores, threshold):
    y_true = np.asarray(y_true).astype(int)
    predicted = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "predicted_returns": int(predicted.sum()),
        "true_positives": int(tp), "false_positives": int(fp),
        "true_negatives": int(tn), "false_negatives": int(fn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def call_economics(y_true, scores, threshold=CALL_THRESHOLD):
    y = np.asarray(y_true).astype(int)
    called = np.asarray(scores) >= threshold
    calls = int(called.sum())
    returns_called = int(((y == 1) & called).sum())
    prevented = returns_called * CALL_RETURN_PREVENTION_RATE
    avoided = prevented * RETURN_HANDLING_COST_INR
    call_cost = calls * CALL_COST_INR
    return {
        "call_score_threshold": float(threshold),
        "orders_in_cohort": int(len(y)),
        "calls_recommended": calls,
        "actual_returns_in_call_group": returns_called,
        "call_group_precision": float(returns_called / calls) if calls else 0.0,
        "share_of_actual_returns_captured": float(returns_called / max(int(y.sum()), 1)),
        "estimated_returns_prevented_at_35pct": float(prevented),
        "gross_avoided_handling_cost_inr": float(avoided),
        "confirmation_call_cost_inr": float(call_cost),
        "estimated_net_benefit_inr": float(avoided - call_cost),
        "break_even_return_probability_before_operational_overrides": float(CALL_COST_INR / (CALL_RETURN_PREVENTION_RATE * RETURN_HANDLING_COST_INR)),
    }


def main():
    train_raw, test, customers, products, sample = load_inputs()
    train, removed_duplicates = deduplicate_orders(train_raw)
    if train["returned"].isna().any() or not set(train["returned"].dropna().unique()).issubset({0, 1}):
        raise ValueError("returned must contain only 0/1 labels in train.csv")
    if test["order_id"].duplicated().any():
        raise ValueError("test_unlabelled.csv contains duplicate order_id values")
    if not test["order_id"].reset_index(drop=True).equals(sample["order_id"].reset_index(drop=True)):
        raise ValueError("sample_submission.csv order_id order does not match test_unlabelled.csv")

    train["_date"] = pd.to_datetime(train["order_placed_at"], errors="coerce")
    if train["_date"].isna().any():
        raise ValueError("Invalid order_placed_at values in train.csv")
    y = train["returned"].astype(int).reset_index(drop=True)
    dates = train["_date"].reset_index(drop=True)
    X = build_features(train.drop(columns=["_date"]), customers, products).reset_index(drop=True)

    fold_rows = []
    fitted_folds = []
    latest_y = latest_scores = None
    for fold_number, (start, end) in enumerate(FOLDS, start=1):
        train_mask = dates < pd.Timestamp(start)
        valid_mask = (dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end))
        if not train_mask.any() or not valid_mask.any():
            warnings.warn(f"Skipping empty fold {start} to {end}")
            continue
        model = make_pipeline()
        model.fit(X.loc[train_mask], y.loc[train_mask])
        scores = model.predict_proba(X.loc[valid_mask])[:, 1]
        y_valid = y.loc[valid_mask]
        class_stats = binary_metrics(y_valid, scores, CLASSIFICATION_THRESHOLD)
        calls = call_economics(y_valid, scores)
        fold_rows.append({
            "fold": fold_number,
            "validation_start": start,
            "validation_end_exclusive": end,
            "train_orders": int(train_mask.sum()),
            "validation_orders": int(valid_mask.sum()),
            "validation_return_rate": float(y_valid.mean()),
            "roc_auc": float(roc_auc_score(y_valid, scores)),
            "pr_auc_average_precision": float(average_precision_score(y_valid, scores)),
            "brier_score": float(brier_score_loss(y_valid, scores)),
            "accuracy_baseline_predict_none": float((y_valid == 0).mean()),
            "accuracy_at_0_40": class_stats["accuracy"],
            "precision_at_0_40": class_stats["precision"],
            "recall_at_0_40": class_stats["recall"],
            "calls_at_0_12": calls["calls_recommended"],
            "call_precision_at_0_12": calls["call_group_precision"],
            "call_recall_at_0_12": calls["share_of_actual_returns_captured"],
            "estimated_net_call_benefit_inr_at_0_12": calls["estimated_net_benefit_inr"],
        })
        fitted_folds.append(model)
        print(f"Fold {fold_number} ({start} to {end}): accuracy@0.40={class_stats['accuracy']:.1%}; AUC={roc_auc_score(y_valid, scores):.3f}; AP={average_precision_score(y_valid, scores):.3f}")
        if end == "2026-07-01":
            latest_y = y_valid.to_numpy()
            latest_scores = scores

    if latest_y is None:
        raise RuntimeError("Latest temporal validation window Apr-Jun 2026 is missing")

    latest_class = binary_metrics(latest_y, latest_scores, CLASSIFICATION_THRESHOLD)
    latest_calls = call_economics(latest_y, latest_scores)
    latest_auc = float(roc_auc_score(latest_y, latest_scores))
    latest_ap = float(average_precision_score(latest_y, latest_scores))
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(EVIDENCE / "rolling_validation_metrics.csv", index=False, float_format="%.6f")

    # Fit production estimator on all labelled, deduplicated rows.
    final_model = make_pipeline()
    final_model.fit(X, y)
    joblib.dump(final_model, MODELS / "returns_model.joblib", compress=3)

    metadata = {
        "model_name": "LogisticRegression",
        "model_version": "2.0.0",
        "model_role": "Leakage-safe pre-dispatch return-risk ranking model",
        "trained_at_utc": pd.Timestamp.utcnow().isoformat(),
        "training_rows_after_deduplication": int(len(train)),
        "training_return_rate": float(y.mean()),
        "model_c": MODEL_C,
        "solver": "liblinear",
        "random_state": 42,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "classification_threshold_selection": "0.40 rounded from the mean of the accuracy-optimal thresholds in the first two temporal folds (0.381 and 0.421); fixed before scoring the Apr-Jun 2026 holdout.",
        "call_review_threshold": CALL_THRESHOLD,
        "call_threshold_basis": "Policy break-even probability = Rs 45 / (0.35 * Rs 1,150) = 0.1118; use 0.12 as a rounded operational screen, subject to Shield/retention overrides.",
        "excluded_post_order_fields": EXCLUDED_POST_ORDER_FIELDS,
        "notes": [
            "Predictions are probabilities/risk scores, not guarantees.",
            "last_service_event_type and pickup_scheduled_at are excluded due to post-return workflow leakage.",
            "The October 2025 order_value_inr values are normalized by dividing by 100, after catalogue cross-check.",
            "Customer and product lookup data must be supplied from the engagement pack; never publish them in a public repository.",
        ],
    }
    (MODELS / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Predictions preserve the exact sample submission order and schema.
    X_test, scores_test = score_orders(final_model, test, customers, products)
    predictions = sample[["order_id"]].copy()
    predictions["score"] = np.clip(scores_test, 0, 1)
    predictions.to_csv(ROOT / "predictions.csv", index=False, float_format="%.8f")

    # Latest holdout confusion matrix and score/call economics.
    tn, fp, fn, tp = latest_class["true_negatives"], latest_class["false_positives"], latest_class["false_negatives"], latest_class["true_positives"]
    pd.DataFrame([[tn, fp], [fn, tp]], index=["actual_not_returned", "actual_returned"], columns=["predicted_not_flagged_at_0_40", "predicted_flagged_at_0_40"]).to_csv(EVIDENCE / "latest_holdout_confusion_matrix.csv")
    val = {
        "model": "LogisticRegression(C=0.08)",
        "latest_validation_window": "2026-04-01 through 2026-06-30",
        "latest_validation_orders": int(len(latest_y)),
        "latest_validation_returns": int(latest_y.sum()),
        "latest_validation_return_rate": float(latest_y.mean()),
        "roc_auc": latest_auc,
        "pr_auc_average_precision": latest_ap,
        "brier_score": float(brier_score_loss(latest_y, latest_scores)),
        "accuracy_baseline_predict_none": float((latest_y == 0).mean()),
        "accuracy_threshold_metrics": latest_class,
        "confirmation_call_economics": latest_calls,
        "rolling_mean_roc_auc": float(fold_df.roc_auc.mean()),
        "rolling_mean_pr_auc": float(fold_df.pr_auc_average_precision.mean()),
        "rolling_accuracy_at_0_40": [float(x) for x in fold_df.accuracy_at_0_40],
        "rolling_accuracy_threshold": 0.40,
        "95_percent_target_met": bool(latest_class["accuracy"] >= 0.95),
        "decision": "Do not claim 95% accuracy. Use the score for confirmation-call prioritisation and manual review; do not automatically hold orders.",
    }
    (EVIDENCE / "validation_metrics.json").write_text(json.dumps(val, indent=2), encoding="utf-8")

    econ_rows = []
    for threshold in np.round(np.arange(0.05, 0.501, 0.01), 2):
        econ = call_economics(latest_y, latest_scores, float(threshold))
        econ_rows.append({k: econ[k] for k in ["call_score_threshold", "calls_recommended", "actual_returns_in_call_group", "call_group_precision", "share_of_actual_returns_captured", "estimated_returns_prevented_at_35pct", "gross_avoided_handling_cost_inr", "confirmation_call_cost_inr", "estimated_net_benefit_inr"]})
    pd.DataFrame(econ_rows).to_csv(EVIDENCE / "threshold_economics.csv", index=False, float_format="%.4f")

    # Coefficient table (absolute size is directional only; one-hot columns are separate levels).
    prep = final_model.named_steps["preprocess"]
    clf = final_model.named_steps["classifier"]
    feat_names = prep.get_feature_names_out()
    coefs = clf.coef_[0]
    pd.DataFrame({"transformed_feature": feat_names, "coefficient": coefs, "absolute_coefficient": np.abs(coefs)}).sort_values("absolute_coefficient", ascending=False).to_csv(EVIDENCE / "logistic_coefficients.csv", index=False, float_format="%.6f")

    pred_summary = {
        "model": "LogisticRegression(C=0.08)",
        "test_orders": int(len(predictions)),
        "score_min": float(np.min(scores_test)),
        "score_p25": float(np.quantile(scores_test, .25)),
        "score_median": float(np.median(scores_test)),
        "score_p75": float(np.quantile(scores_test, .75)),
        "score_p90": float(np.quantile(scores_test, .90)),
        "score_max": float(np.max(scores_test)),
        "orders_at_or_above_call_threshold": int((scores_test >= CALL_THRESHOLD).sum()),
        "share_at_or_above_call_threshold": float((scores_test >= CALL_THRESHOLD).mean()),
        "test_labels_available": False,
    }
    (EVIDENCE / "test_prediction_summary.json").write_text(json.dumps(pred_summary, indent=2), encoding="utf-8")

    # Keep the existing data audit but enrich it with final-model details.
    audit_path = EVIDENCE / "data_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    audit.update({
        "model_v2": "LogisticRegression(C=0.08)",
        "duplicate_rows_removed": removed_duplicates,
        "excluded_post_order_fields": EXCLUDED_POST_ORDER_FIELDS,
        "training_return_rate_after_deduplication": float(y.mean()),
        "data_handling": "Keep customer/operational source data private. Use an access-controlled private repository if committing the required predictions file.",
    })
    (EVIDENCE / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Curves and test score distribution.
    fpr, tpr, _ = roc_curve(latest_y, latest_scores)
    precision, recall, _ = precision_recall_curve(latest_y, latest_scores)
    fig, ax = plt.subplots(figsize=(6.4, 4.4)); ax.plot(fpr, tpr, label=f"ROC AUC = {latest_auc:.3f}"); ax.plot([0, 1], [0, 1], "--", label="Random ranking")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Logistic Regression: latest temporal holdout ROC curve"); ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(EVIDENCE / "roc_curve.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 4.4)); ax.plot(recall, precision, label=f"Average precision = {latest_ap:.3f}"); ax.axhline(float(latest_y.mean()), linestyle="--", label="Return prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", title="Logistic Regression: latest temporal holdout precision-recall curve"); ax.legend(loc="upper right"); fig.tight_layout(); fig.savefig(EVIDENCE / "precision_recall_curve.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 4.2)); ax.hist(scores_test, bins=25); ax.axvline(CALL_THRESHOLD, linestyle="--", label=f"Confirmation-call screen = {CALL_THRESHOLD:.2f}")
    ax.set(xlabel="Predicted return-risk score", ylabel="Orders", title="Test-set return-risk score distribution"); ax.legend(); fig.tight_layout(); fig.savefig(EVIDENCE / "test_score_distribution.png", dpi=160); plt.close(fig)

    # Honest failure analysis.
    failure = f'''# Evidence and failure analysis — Logistic Regression V2

## Validation design

- Deduplicated on `order_id`; {len(train):,} unique labelled orders remain after removing {removed_duplicates:,} partner-feed duplicate rows.
- Expanding chronological validation, with training data strictly earlier than each validation period.
- Latest holdout: 1 April–30 June 2026; {len(latest_y):,} orders and {int(latest_y.sum()):,} returns ({latest_y.mean():.1%}).
- ROC-AUC {latest_auc:.3f}; PR-AUC {latest_ap:.3f}; Brier score {val['brier_score']:.3f}.

## Accuracy result

- At the classification threshold of {CLASSIFICATION_THRESHOLD:.2f}, fixed before the latest holdout: accuracy {latest_class['accuracy']:.1%}; precision {latest_class['precision']:.1%}; recall {latest_class['recall']:.1%}; F1 {latest_class['f1']:.3f}.
- Baseline (predict no return for every order): {val['accuracy_baseline_predict_none']:.1%}.
- Confusion matrix: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}.
- The 95% accuracy target was **not achieved**. It must not be reported as achieved.

## Model comparison

The same latest temporal holdout was used to benchmark Logistic Regression, CatBoost, LightGBM, XGBoost, Random Forest, Extra Trees, HistGradientBoosting and GradientBoosting. Logistic Regression ranked best on the tested probability metrics. See `model_benchmark_latest_holdout.csv` for all model results. Its best accuracy after threshold search on that holdout was 89.70%; the production threshold of 0.40 was fixed from the earlier rolling windows rather than tuned on the latest holdout.

## Confirmation-call economics at score >= {CALL_THRESHOLD:.2f}

- Calls recommended: {latest_calls['calls_recommended']:,} of {len(latest_y):,}.
- Actual returns among the called group: {latest_calls['actual_returns_in_call_group']:,} ({latest_calls['call_group_precision']:.1%} precision).
- Estimated returns prevented at the policy's 35% pilot rate: {latest_calls['estimated_returns_prevented_at_35pct']:.1f}.
- Estimated avoided handling cost: Rs {latest_calls['gross_avoided_handling_cost_inr']:,.0f}; call cost: Rs {latest_calls['confirmation_call_cost_inr']:,.0f}; net: Rs {latest_calls['estimated_net_benefit_inr']:,.0f}.
- This is an assumption-based backtest, not a causal estimate. Run a controlled pilot.

## Leakage check: why a misleading 95% is possible

`last_service_event_type` is excluded. In the latest historical holdout, the one-rule test `last_service_event_type == REVERSE_PICKUP` gives 95.53% accuracy. See `leakage_demo.md` for the exact calculation. This is invalid for pre-dispatch use because the service event is recorded after return approval.

## Known limits

1. The 95% request is not supported by leakage-safe, pre-dispatch features. The latest holdout is materially below the target.
2. Return recall remains limited at the accuracy threshold; high accuracy is not equivalent to capturing most returns.
3. October 2025 payment-gateway order values appear 100x the catalogue-based expected value and are normalised in the feature function. Finance should verify the source correction.
4. Shield and customer reference values have no effective-dated history in the pack. Verify that these values reflect the state at each order date.
5. The confirmation-call prevention rate is a pilot estimate. Validate it experimentally before scaling.
6. The policy cites 12% cancellation on dispatch holds longer than 24 hours but does not give the cost of a cancellation/lost sale; automatic holds are not recommended.
7. Test outcomes are unavailable. `predictions.csv` contains risk scores, not measured test accuracy.
'''
    (EVIDENCE / "failure_analysis.md").write_text(failure, encoding="utf-8")

    print("\nCompleted Logistic Regression V2.")
    print(f"Deduplicated labelled orders: {len(train):,}; duplicate rows removed: {removed_duplicates:,}")
    print(f"Latest holdout accuracy @ {CLASSIFICATION_THRESHOLD:.2f}: {latest_class['accuracy']:.1%}; ROC-AUC={latest_auc:.3f}; PR-AUC={latest_ap:.3f}")
    print(f"Confirmation-call net benefit estimate on latest holdout: Rs {latest_calls['estimated_net_benefit_inr']:,.0f}")
    print(f"Test orders scored: {len(predictions):,}; at/above call threshold: {pred_summary['orders_at_or_above_call_threshold']:,}")


if __name__ == "__main__":
    main()
