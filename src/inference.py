"""Single source of truth for Kestrel return-risk inference."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .features import build_features


def score_orders(model, orders: pd.DataFrame, customers: pd.DataFrame, products: pd.DataFrame):
    """Build the canonical feature matrix and return P(returned=1) per row."""
    features = build_features(orders, customers, products)
    scores = np.asarray(model.predict_proba(features)[:, 1], dtype=float)
    if len(scores) != len(orders):
        raise RuntimeError("Scorer returned a different number of predictions than input orders")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise RuntimeError("Model returned invalid probability values")
    return features, scores
