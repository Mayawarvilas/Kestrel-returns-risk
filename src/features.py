"""Leakage-safe feature engineering for Kestrel Home returns risk.

Only fields available at order placement / dispatch are used. In particular,
last_service_event_type and pickup_scheduled_at are deliberately excluded:
the source pack says they are exported as of extraction day and may record a
return workflow that started after dispatch.
"""
from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd

CATEGORICAL_FEATURES = [
    "sales_channel",
    "payment_mode",
    "pincode_region",
    "is_gift",
    "shield_member",
    "state",
    "city",
    "family",
    "sku",
]

FEATURE_COLUMNS = [
    "sales_channel",
    "payment_mode",
    "discount_pct",
    "qty",
    "order_value_norm",
    "promised_delivery_days",
    "is_default_pincode",
    "pincode_region",
    "is_gift",
    "customer_prior_orders",
    "customer_prior_returns",
    "prior_return_rate",
    "prior_returns_per_order",
    "shield_member",
    "state",
    "city",
    "customer_tenure_days",
    "family",
    "sku",
    "warranty_months",
    "list_price_inr",
    "product_age_days",
    "order_hour",
    "order_dow",
    "order_month",
    "order_day",
    "is_weekend",
    "value_ratio",
    "discount_amt",
]

# These fields are intentionally never model inputs.
EXCLUDED_POST_ORDER_FIELDS = ["last_service_event_type", "pickup_scheduled_at"]
EXCLUDED_IDENTIFIERS = ["order_id", "customer_id", "source"]


def _empty_lookup(columns: list[str], key: str) -> pd.DataFrame:
    return pd.DataFrame(columns=[key] + columns)


def build_features(
    orders: pd.DataFrame,
    customers: Optional[pd.DataFrame] = None,
    products: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Return model features in fixed order; lookup tables may be absent at serving.

    When lookup tables are not supplied, unknown categorical values and NaN
    numeric reference values are used. The API can still start and predict,
    but the README recommends providing both local lookup files for full fidelity.
    """
    if not isinstance(orders, pd.DataFrame):
        orders = pd.DataFrame(orders)
    d = orders.copy()

    if "order_placed_at" not in d:
        raise ValueError("order_placed_at is required")

    if customers is None:
        customers = _empty_lookup(["city", "state", "signup_date", "shield_member"], "customer_id")
    if products is None:
        products = _empty_lookup(["family", "model_name", "list_price_inr", "warranty_months", "launch_date"], "sku")

    customer_cols = [c for c in ["customer_id", "city", "state", "signup_date", "shield_member"] if c in customers.columns]
    product_cols = [c for c in ["sku", "family", "model_name", "list_price_inr", "warranty_months", "launch_date"] if c in products.columns]
    if "customer_id" in d.columns and "customer_id" in customer_cols:
        d = d.merge(customers[customer_cols].drop_duplicates("customer_id"), on="customer_id", how="left", validate="many_to_one")
    else:
        for col in ["city", "state", "signup_date", "shield_member"]:
            if col not in d:
                d[col] = np.nan
    if "sku" in d.columns and "sku" in product_cols:
        d = d.merge(products[product_cols].drop_duplicates("sku"), on="sku", how="left", validate="many_to_one")
    else:
        for col in ["family", "model_name", "list_price_inr", "warranty_months", "launch_date"]:
            if col not in d:
                d[col] = np.nan

    dt = pd.to_datetime(d["order_placed_at"], errors="coerce")
    signup = pd.to_datetime(d.get("signup_date"), errors="coerce")
    launch = pd.to_datetime(d.get("launch_date"), errors="coerce")

    d["order_hour"] = dt.dt.hour
    d["order_dow"] = dt.dt.dayofweek
    d["order_month"] = dt.dt.month
    d["order_day"] = dt.dt.day
    d["is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype("int64")
    d["customer_tenure_days"] = (dt - signup).dt.days.clip(lower=0)
    d["product_age_days"] = (dt - launch).dt.days.clip(lower=0)

    prior_orders = pd.to_numeric(d.get("customer_prior_orders", pd.Series(0, index=d.index)), errors="coerce")
    prior_returns = pd.to_numeric(d.get("customer_prior_returns", pd.Series(0, index=d.index)), errors="coerce")
    d["customer_prior_orders"] = prior_orders
    d["customer_prior_returns"] = prior_returns
    d["prior_return_rate"] = (prior_returns + 0.5) / (prior_orders + 5.0)
    d["prior_returns_per_order"] = (prior_returns / prior_orders.replace(0, np.nan)).fillna(0)
    # Do not retain raw free text: it may contain gate codes or address details.
    note = d.get("delivery_note", pd.Series(index=d.index, dtype=object))
    d["delivery_note_present"] = note.notna() & note.astype(str).str.strip().ne("")
    d["delivery_note_present"] = d["delivery_note_present"].astype("int64")

    discount = pd.to_numeric(d.get("discount_pct", pd.Series(0, index=d.index)), errors="coerce")
    qty = pd.to_numeric(d.get("qty", pd.Series(1, index=d.index)), errors="coerce")
    list_price = pd.to_numeric(d.get("list_price_inr"), errors="coerce")
    raw_value = pd.to_numeric(d.get("order_value_inr", pd.Series(np.nan, index=d.index)), errors="coerce")
    # Verified gateway issue: every October-2025 order value is exactly 100x
    # the expected list-price-after-discount amount. Normalize those rows.
    october_2025 = dt.dt.to_period("M").astype(str).eq("2025-10")
    d["order_value_norm"] = raw_value.where(~october_2025, raw_value / 100.0)
    d["expected_value"] = list_price * qty * (1.0 - discount / 100.0)
    d["value_ratio"] = d["order_value_norm"] / d["expected_value"].replace(0, np.nan)
    d["discount_amt"] = list_price * qty * discount / 100.0

    pin = pd.to_numeric(d.get("delivery_pincode", pd.Series(0, index=d.index)), errors="coerce")
    d["is_default_pincode"] = pin.eq(0).astype("int64")
    d["pincode_region"] = pin.fillna(0).astype("int64").astype(str).str.zfill(6).str[:3]

    # Normalize booleans / missing text for CatBoost categorical features.
    for c in ["sales_channel", "payment_mode", "is_gift", "shield_member", "state", "city", "family", "sku"]:
        if c not in d:
            d[c] = np.nan
        d[c] = d[c].fillna("__MISSING__").astype(str)
    for c in FEATURE_COLUMNS:
        if c not in d:
            d[c] = np.nan
    for c in FEATURE_COLUMNS:
        if c not in CATEGORICAL_FEATURES:
            d[c] = pd.to_numeric(d[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return d[FEATURE_COLUMNS].copy()
