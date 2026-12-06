"""Verify online-equivalent batch scoring reproduces predictions.csv exactly.

Run from the project root after placing the original private CSVs in data/:
    python src/check_prediction_parity.py
"""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
for name in ("train.csv", "test_unlabelled.csv", "customers.csv", "products.csv", "sample_submission.csv"):
    if not (DATA / name).exists():
        raise FileNotFoundError(f"Missing data/{name}; copy the original assignment file locally first")
if not (ROOT / "models/returns_model.joblib").exists():
    raise FileNotFoundError("Missing models/returns_model.joblib")
if not (ROOT / "predictions.csv").exists():
    raise FileNotFoundError("Missing repository-root predictions.csv")

sys.path.insert(0, str(ROOT))
from src.inference import score_orders

model = joblib.load(ROOT / "models/returns_model.joblib")
clf = getattr(model, "named_steps", {}).get("classifier")
if clf is not None and not hasattr(clf, "multi_class"):
    clf.multi_class = "ovr"

test = pd.read_csv(DATA / "test_unlabelled.csv")
customers = pd.read_csv(DATA / "customers.csv")
products = pd.read_csv(DATA / "products.csv")
sample = pd.read_csv(DATA / "sample_submission.csv")
pred = pd.read_csv(ROOT / "predictions.csv")
if not test["order_id"].reset_index(drop=True).equals(sample["order_id"].reset_index(drop=True)):
    raise ValueError("test_unlabelled.csv order differs from sample_submission.csv")
if not sample["order_id"].reset_index(drop=True).equals(pred["order_id"].reset_index(drop=True)):
    raise ValueError("predictions.csv order_id sequence differs from sample_submission.csv")
_, live_scores = score_orders(model, test, customers, products)
diff = np.abs(live_scores - pred["score"].to_numpy(dtype=float))
print(f"Rows compared: {len(test):,}")
print(f"Maximum absolute probability difference: {diff.max():.12f}")
print(f"Mean absolute probability difference: {diff.mean():.12f}")
print(f"Rows differing by more than 1e-7: {(diff > 1e-7).sum()}")
if (diff > 1e-7).any():
    bad_mask = diff > 1e-7
    bad = pd.DataFrame({"order_id": test.loc[bad_mask, "order_id"].to_numpy(), "live_score": live_scores[bad_mask], "csv_score": pred.loc[bad_mask, "score"].to_numpy(), "abs_diff": diff[bad_mask]})
    print(bad.head(20).to_string(index=False))
    raise SystemExit("FAIL: scoring parity check did not pass")
print("PASS: all batch scores reproduce predictions.csv within 1e-7")
