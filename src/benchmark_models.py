"""Optional comparison of alternative classifiers on the latest labelled window.

Install requirements-benchmark.txt first. Run from the project root:
    python src/benchmark_models.py

Threshold-optimal accuracy is exploratory because this script searches thresholds
on the same holdout. Do not use that column as an unbiased estimate.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EVIDENCE = ROOT / "evidence"
sys.path.insert(0, str(ROOT))
from src.train import deduplicate_orders
from src.features import build_features, FEATURE_COLUMNS, CATEGORICAL_FEATURES


def main():
    train = pd.read_csv(DATA / "train.csv")
    customers = pd.read_csv(DATA / "customers.csv")
    products = pd.read_csv(DATA / "products.csv")
    train, _ = deduplicate_orders(train)
    dates = pd.to_datetime(train.order_placed_at)
    y = train.returned.astype(int).to_numpy()
    X = build_features(train, customers, products)
    train_mask = (dates < pd.Timestamp("2026-04-01")).to_numpy()
    valid_mask = ((dates >= pd.Timestamp("2026-04-01")) & (dates < pd.Timestamp("2026-07-01"))).to_numpy()
    X_train, X_valid = X.loc[train_mask], X.loc[valid_mask]
    y_train, y_valid = y[train_mask], y[valid_mask]
    categorical = CATEGORICAL_FEATURES
    numeric = [c for c in FEATURE_COLUMNS if c not in categorical]

    preprocess = ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=2))]), categorical),
        ("num", SimpleImputer(strategy="median"), numeric),
    ])
    preprocess_scaled = ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=2))]), categorical),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler(with_mean=False))]), numeric),
    ])
    X_lgb_train, X_lgb_valid = X_train.copy(), X_valid.copy()
    for col in categorical:
        categories = sorted(set(X_lgb_train[col].astype(str)) | set(X_lgb_valid[col].astype(str)))
        X_lgb_train[col] = pd.Categorical(X_lgb_train[col].astype(str), categories=categories)
        X_lgb_valid[col] = pd.Categorical(X_lgb_valid[col].astype(str), categories=categories)

    models = {
        "LogisticRegression": ("scaled", LogisticRegression(C=0.08, max_iter=1500, solver="liblinear")),
        "CatBoost": ("cat", CatBoostClassifier(iterations=1800, depth=5, learning_rate=0.025, loss_function="Logloss", eval_metric="AUC", l2_leaf_reg=7, random_seed=42, verbose=False, allow_writing_files=False, thread_count=6)),
        "LightGBM": ("lgb", LGBMClassifier(n_estimators=1800, learning_rate=0.025, num_leaves=15, min_child_samples=40, subsample=0.85, colsample_bytree=0.85, reg_lambda=5, reg_alpha=0.5, objective="binary", verbosity=-1, n_jobs=6, random_state=42)),
        "XGBoost": ("xgb", XGBClassifier(n_estimators=1800, max_depth=3, learning_rate=0.025, min_child_weight=10, subsample=0.85, colsample_bytree=0.85, reg_lambda=8, reg_alpha=0.5, gamma=0.1, objective="binary:logistic", eval_metric="auc", tree_method="hist", n_jobs=6, random_state=42)),
        "RandomForest": ("ohe", RandomForestClassifier(n_estimators=400, max_depth=7, min_samples_leaf=20, max_features=0.8, n_jobs=6, random_state=42)),
        "ExtraTrees": ("ohe", ExtraTreesClassifier(n_estimators=400, max_depth=8, min_samples_leaf=20, max_features=0.8, n_jobs=6, random_state=42)),
        "HistGradientBoosting": ("ohe", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=8, min_samples_leaf=35, early_stopping=True, random_state=42)),
        "GradientBoosting": ("ohe", GradientBoostingClassifier(n_estimators=250, learning_rate=0.035, max_depth=2, min_samples_leaf=35, subsample=0.85, random_state=42)),
    }
    rows = []
    for name, (kind, estimator) in models.items():
        if kind == "cat":
            estimator.fit(X_train, y_train, cat_features=categorical, eval_set=(X_valid, y_valid), early_stopping_rounds=150, verbose=False)
            score = estimator.predict_proba(X_valid)[:, 1]
        elif kind == "lgb":
            estimator.fit(X_lgb_train, y_train, categorical_feature=categorical, eval_set=[(X_lgb_valid, y_valid)], callbacks=[early_stopping(150, verbose=False), log_evaluation(0)])
            score = estimator.predict_proba(X_lgb_valid)[:, 1]
        elif kind == "xgb":
            x_train, x_valid = X_train.copy(), X_valid.copy()
            for col in categorical:
                vals = pd.concat([x_train[col], x_valid[col]]).astype(str).unique().tolist()
                mapping = {value: idx for idx, value in enumerate(vals)}
                x_train[col] = x_train[col].astype(str).map(mapping).astype("int32")
                x_valid[col] = x_valid[col].astype(str).map(mapping).astype("int32")
            estimator.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
            score = estimator.predict_proba(x_valid)[:, 1]
        else:
            prep = preprocess_scaled if kind == "scaled" else preprocess
            estimator = Pipeline([("prep", prep), ("model", estimator)])
            estimator.fit(X_train, y_train)
            score = estimator.predict_proba(X_valid)[:, 1]

        thresholds = np.unique(np.r_[np.linspace(0, 1, 1001), score])
        accuracies = np.asarray([accuracy_score(y_valid, score >= threshold) for threshold in thresholds])
        best_idx = int(accuracies.argmax())
        best_threshold = float(thresholds[best_idx])
        pred = score >= best_threshold
        rows.append({
            "model": name,
            "best_acc_threshold_optimised_on_holdout": float(accuracies[best_idx]),
            "best_threshold_holdout_exploratory": best_threshold,
            "accuracy_at_0_50": float(accuracy_score(y_valid, score >= 0.5)),
            "precision_at_best_threshold": float(precision_score(y_valid, pred, zero_division=0)),
            "recall_at_best_threshold": float(recall_score(y_valid, pred, zero_division=0)),
            "f1_at_best_threshold": float(f1_score(y_valid, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_valid, score)),
            "pr_auc_average_precision": float(average_precision_score(y_valid, score)),
            "brier_score": float(brier_score_loss(y_valid, score)),
        })
        print(f"{name}: best accuracy {accuracies[best_idx]:.2%} (threshold {best_threshold:.3f}); ROC-AUC {roc_auc_score(y_valid, score):.3f}; PR-AUC {average_precision_score(y_valid, score):.3f}")

    result = pd.DataFrame(rows).sort_values("best_acc_threshold_optimised_on_holdout", ascending=False)
    EVIDENCE.mkdir(exist_ok=True)
    result.to_csv(EVIDENCE / "model_benchmark_latest_holdout.csv", index=False)
    print(f"Saved {EVIDENCE / 'model_benchmark_latest_holdout.csv'}")


if __name__ == "__main__":
    main()
