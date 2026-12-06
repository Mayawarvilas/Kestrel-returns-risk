"""FastAPI single-order prediction endpoint and employee screen (V2.1)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
# Also check the parent folder to support users who extracted the ZIP into an
# already-named project folder, producing project/project/app.
DATA_DIRS = [ROOT / "data", ROOT.parent / "data"]
MODEL_PATH = ROOT / "models" / "returns_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"

app = FastAPI(title="Kestrel Returns Risk", version="2.1.0")
model = None
metadata: dict = {}
customers = pd.DataFrame(columns=["customer_id", "city", "state", "signup_date", "shield_member"])
products = pd.DataFrame(columns=["sku", "family", "model_name", "list_price_inr", "warranty_months", "launch_date"])
lookup_paths: dict[str, Optional[str]] = {"customers": None, "products": None}
load_error: Optional[str] = None
lookup_error: Optional[str] = None


def _find_local_file(name: str) -> Optional[Path]:
    for folder in DATA_DIRS:
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


class OrderRecord(BaseModel):
    """Require the raw dispatch-time fields; do not silently substitute defaults."""
    model_config = ConfigDict(extra="ignore")
    order_id: str = Field(..., min_length=1)
    order_placed_at: str
    customer_id: str
    sku: str
    sales_channel: str
    payment_mode: str
    discount_pct: float
    qty: int = Field(..., ge=1)
    order_value_inr: float = Field(..., ge=0)
    promised_delivery_days: int = Field(..., ge=1)
    delivery_pincode: Union[str, int]
    is_gift: str
    customer_prior_orders: int = Field(..., ge=0)
    customer_prior_returns: int = Field(..., ge=0)
    delivery_note: Optional[str] = None
    source: Optional[str] = None
    # Accepted for input compatibility but excluded from all model features.
    last_service_event_type: Optional[str] = None
    pickup_scheduled_at: Optional[str] = None


def _load_lookups():
    global customers, products, lookup_paths, lookup_error
    errors = []
    customer_path = _find_local_file("customers.csv")
    product_path = _find_local_file("products.csv")

    if customer_path is None:
        errors.append("customers.csv not found in project data/ or parent project data/")
    else:
        customers = pd.read_csv(customer_path)
        required = {"customer_id", "city", "state", "signup_date", "shield_member"}
        missing = sorted(required - set(customers.columns))
        if missing:
            errors.append("customers.csv missing columns: " + ", ".join(missing))
        elif customers["customer_id"].duplicated().any():
            errors.append("customers.csv contains duplicate customer_id keys")
        lookup_paths["customers"] = str(customer_path)

    if product_path is None:
        errors.append("products.csv not found in project data/ or parent project data/")
    else:
        products = pd.read_csv(product_path)
        required = {"sku", "family", "model_name", "list_price_inr", "warranty_months", "launch_date"}
        missing = sorted(required - set(products.columns))
        if missing:
            errors.append("products.csv missing columns: " + ", ".join(missing))
        elif products["sku"].duplicated().any():
            errors.append("products.csv contains duplicate sku keys")
        lookup_paths["products"] = str(product_path)

    lookup_error = "; ".join(errors) if errors else None


def _load_model():
    global model, metadata, load_error
    if not MODEL_PATH.exists():
        load_error = f"Model file missing: {MODEL_PATH}"
        return
    try:
        model = joblib.load(MODEL_PATH)
        classifier = getattr(model, "named_steps", {}).get("classifier")
        # Compatibility for sklearn versions where LogisticRegression.multi_class
        # was removed while older versions still expect the attribute at predict time.
        if classifier is not None and not hasattr(classifier, "multi_class"):
            classifier.multi_class = "ovr"
        if META_PATH.exists():
            metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
        load_error = None
    except Exception as exc:
        model = None
        load_error = f"Model could not be loaded: {type(exc).__name__}: {exc}"


@app.on_event("startup")
def startup_event():
    _load_lookups()
    _load_model()


@app.get("/health")
def health():
    ready = model is not None and lookup_error is None and not customers.empty and not products.empty
    return {
        "status": "ok" if ready else "degraded",
        "model_loaded": model is not None,
        "model_name": metadata.get("model_name"),
        "model_version": metadata.get("model_version"),
        "customer_lookup_loaded": not customers.empty and "customer_id" in customers.columns,
        "product_lookup_loaded": not products.empty and "sku" in products.columns,
        "customer_rows": int(len(customers)),
        "product_rows": int(len(products)),
        "lookup_paths": lookup_paths,
        "lookup_error": lookup_error,
        "message": load_error or lookup_error or "Ready",
    }


def _require_ready():
    if model is None:
        raise HTTPException(status_code=503, detail=load_error or "Model is not available")
    if lookup_error is not None or customers.empty or products.empty:
        raise HTTPException(
            status_code=503,
            detail=("Prediction blocked to prevent score mismatch: both original lookup files are required. "
                    "Place customers.csv and products.csv in the project's data/ folder. " + (lookup_error or "")),
        )


def _score_dataframe(orders: pd.DataFrame):
    # Same function used by train.py when generating predictions.csv.
    from src.inference import score_orders
    return score_orders(model, orders, customers, products)


def _feature_contributions(feature_row: pd.DataFrame) -> list[tuple[str, float]]:
    """Return positive per-feature logistic contributions for this order."""
    from src.features import CATEGORICAL_FEATURES
    if model is None or not hasattr(model, "named_steps"):
        return []
    try:
        preprocess = model.named_steps["preprocess"]
        classifier = model.named_steps["classifier"]
        transformed = preprocess.transform(feature_row)
        coef = classifier.coef_[0]
        if hasattr(transformed, "multiply"):
            contributions = np.asarray(transformed.multiply(coef).toarray()).ravel()
        else:
            contributions = (np.asarray(transformed) * coef).ravel()
        encoded_names = preprocess.get_feature_names_out()
        grouped: dict[str, float] = {}
        for encoded_name, contribution in zip(encoded_names, contributions):
            if contribution <= 0:
                continue
            if "__" in encoded_name:
                prefix, raw_name = encoded_name.split("__", 1)
            else:
                prefix, raw_name = "", encoded_name
            if prefix == "cat":
                feature = next((c for c in sorted(CATEGORICAL_FEATURES, key=len, reverse=True)
                                if raw_name == c or raw_name.startswith(c + "_")), raw_name)
            else:
                feature = raw_name
            grouped[feature] = grouped.get(feature, 0.0) + float(contribution)
        return sorted(grouped.items(), key=lambda pair: pair[1], reverse=True)
    except Exception:
        return []


def _reason_for_feature(feature: str, record: dict, feature_row: pd.DataFrame) -> Optional[str]:
    value = feature_row.iloc[0].get(feature)
    prior_returns = int(record.get("customer_prior_returns") or 0)
    prior_orders = int(record.get("customer_prior_orders") or 0)
    if feature in {"prior_return_rate", "prior_returns_per_order", "customer_prior_returns"}:
        return (f"Customer history: {prior_returns} previous return(s) across {prior_orders} prior order(s) contributed to the risk score." if prior_returns > 0 else None)
    if feature == "payment_mode":
        return f"Payment mode is {record.get('payment_mode', 'unknown')}; similar orders showed a different return pattern."
    if feature == "promised_delivery_days":
        return f"The promised delivery window is {record.get('promised_delivery_days')} day(s); this delivery commitment contributed to the score."
    if feature == "shield_member":
        return ("The customer is a Kestrel Shield member. Apply retention-aware handling; do not automatically hold this Shield order." if str(value).upper() == "Y" else None)
    if feature == "family" and str(value) not in {"__MISSING__", "nan", "None"}:
        return f"Product family is {value}; historical product-family patterns contributed to the estimate."
    if feature == "discount_pct" and float(record.get("discount_pct") or 0) > 0:
        return f"Checkout discount is {float(record.get('discount_pct')):g}%; discount level contributed to the estimated risk."
    if feature == "is_default_pincode" and int(value or 0) == 1:
        return "Pincode 000000 is the data-pack marker for a walk-in order without a captured delivery address; verify contact and address details."
    if feature == "sales_channel":
        return f"Sales channel is {record.get('sales_channel', 'unknown')}; channel history contributed to the estimate."
    if feature == "is_gift" and str(record.get("is_gift", "N")).upper() == "Y":
        return "This order is marked as a gift; gift orders showed a different historical pattern."
    if feature == "order_value_norm":
        return f"Order value is approximately Rs {float(record.get('order_value_inr') or 0):,.0f}; order value contributed to the score."
    if feature == "warranty_months" and pd.notna(value):
        return f"The product carries a {float(value):g}-month warranty; warranty history contributed to the estimate."
    if feature == "customer_tenure_days" and pd.notna(value):
        return "Customer tenure contributed to the estimated risk pattern."
    if feature in {"order_hour", "order_dow", "order_month", "order_day", "is_weekend"}:
        return "Order timing contributed to the historical risk pattern."
    if feature in {"value_ratio", "discount_amt"}:
        return "The order’s price/discount relationship to catalogue value contributed to the estimate."
    if feature in {"state", "city", "pincode_region"} and str(value) not in {"__MISSING__", "nan", "None"}:
        return "The order’s delivery geography contributed to the historical risk pattern."
    if feature == "sku" and str(value) not in {"__MISSING__", "nan", "None"}:
        return "The selected product model’s historical pattern contributed to the estimate."
    return None


def _explain(record: dict, feature_row: pd.DataFrame) -> list[str]:
    reasons, seen = [], set()
    for feature, _ in _feature_contributions(feature_row):
        reason = _reason_for_feature(feature, record, feature_row)
        if reason and reason not in seen:
            reasons.append(reason)
            seen.add(reason)
        if len(reasons) >= 3:
            break
    return reasons or ["No single dominant positive driver was identified; use the score to prioritise a conversation, not as a definitive outcome."]


@app.post("/predict")
def predict(order: OrderRecord):
    _require_ready()
    record = order.model_dump()
    try:
        feature_row, scores = _score_dataframe(pd.DataFrame([record]))
        score = float(scores[0])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not process this order: {type(exc).__name__}: {exc}") from exc
    call_threshold = float(metadata.get("call_review_threshold", 0.12))
    classification_threshold = float(metadata.get("classification_threshold", 0.40))
    if score >= max(0.25, classification_threshold):
        risk_level = "High"
    elif score >= call_threshold:
        risk_level = "Review"
    else:
        risk_level = "Lower"
    shield = str(feature_row.iloc[0].get("shield_member", "__MISSING__")).upper() == "Y"
    if score >= call_threshold and shield:
        recommendation = "Retention-aware pre-dispatch confirmation call. Do not automatically hold this Shield order."
    elif score >= call_threshold:
        recommendation = "Pre-dispatch confirmation call and manual review. Do not automatically hold solely on this score."
    else:
        recommendation = "Proceed through the normal dispatch process; retain standard checks."
    return {
        "order_id": record["order_id"],
        "return_risk_score": round(score, 8),
        "risk_level": risk_level,
        "call_review_threshold": call_threshold,
        "classification_threshold": classification_threshold,
        "call_review_recommended": score >= call_threshold,
        "reasons": _explain(record, feature_row),
        "recommendation": recommendation,
        "explanation_note": "Reasons are positive contributions in the logistic model. They show learned associations, not causes or guarantees.",
        "lookup_data_status": "complete",
        "excluded_fields": ["last_service_event_type", "pickup_scheduled_at", "source", "order_id", "customer_id"],
    }


@app.get("/compare-test-order/{order_id}")
def compare_test_order(order_id: str):
    """Compare API-equivalent score with predictions.csv for an exact test row."""
    _require_ready()
    test_path = _find_local_file("test_unlabelled.csv")
    pred_path = ROOT / "predictions.csv"
    if test_path is None or not pred_path.exists():
        raise HTTPException(status_code=404, detail="For a parity check, put test_unlabelled.csv in data/ and keep predictions.csv in the project root.")
    test = pd.read_csv(test_path)
    matches = test.loc[test["order_id"].astype(str).eq(str(order_id))]
    if len(matches) != 1:
        raise HTTPException(status_code=404, detail=f"Expected exactly one matching test order; found {len(matches)}")
    _, scores = _score_dataframe(matches)
    pred = pd.read_csv(pred_path)
    saved = pred.loc[pred["order_id"].astype(str).eq(str(order_id)), "score"]
    if len(saved) != 1:
        raise HTTPException(status_code=404, detail="Order ID is not present exactly once in predictions.csv")
    live = float(scores[0])
    batch = float(saved.iloc[0])
    diff = abs(live - batch)
    return {
        "order_id": str(order_id),
        "api_equivalent_score": round(live, 10),
        "predictions_csv_score": round(batch, 10),
        "absolute_difference": round(diff, 12),
        "parity_passed": diff <= 1e-7,
        "note": "This compares the exact source test record, not manually retyped values.",
    }


SCREEN_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kestrel Home | Returns Risk</title>
<style>
:root{font-family:Inter,Segoe UI,Arial,sans-serif;color:#17212b;background:#f3f6f8}body{margin:0;padding:30px}.wrap{max-width:920px;margin:auto}.header{margin-bottom:22px}.eyebrow{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:#587080;font-weight:700}.card{background:#fff;border:1px solid #dbe3e8;border-radius:14px;padding:22px;box-shadow:0 8px 26px rgba(20,40,55,.05)}h1{margin:5px 0 8px;font-size:28px}p{color:#536574;line-height:1.5}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.field{display:flex;flex-direction:column;gap:6px}.field label{font-size:13px;font-weight:650;color:#344554}.field input,.field select{border:1px solid #cbd6de;border-radius:8px;padding:10px 11px;font-size:14px;background:white;min-width:0}.wide{grid-column:1/-1}.actions{display:flex;gap:12px;align-items:center;margin-top:18px;flex-wrap:wrap}button{background:#123e53;color:white;border:0;padding:12px 18px;border-radius:9px;font-weight:700;cursor:pointer}button:disabled{opacity:.6;cursor:wait}.hint{font-size:12px;color:#6b7b86}.result{margin-top:20px;display:none}.score{font-size:34px;font-weight:750}.pill{display:inline-block;padding:5px 10px;border-radius:999px;background:#e8eef2;font-size:12px;font-weight:700}.reasons{padding-left:20px;line-height:1.55}.recommend{background:#f3f7f9;border-left:4px solid #547486;padding:12px 14px;border-radius:6px;line-height:1.45}.error{color:#a22b2b;white-space:pre-wrap}.footer{margin-top:15px;font-size:12px;color:#71818c}@media(max-width:650px){body{padding:14px}.grid{grid-template-columns:1fr}.wide{grid-column:auto}}
</style></head><body><div class="wrap">
<div class="header"><div class="eyebrow">Kestrel Home Appliances · D2C Operations</div><h1>Returns risk check</h1><p>Enter the exact order information available before dispatch. The supplied first test order is loaded as a comparison example. Scores should match predictions.csv when the same test record and both reference files are used.</p></div>
<div class="card"><form id="form"><div class="grid">
<div class="field"><label>Order ID</label><input name="order_id" required value="KO2610504"></div>
<div class="field"><label>Order date/time (IST)</label><input name="order_placed_at" required value="2026-07-01 00:51"></div>
<div class="field"><label>Customer ID</label><input name="customer_id" required value="KC105196"></div>
<div class="field"><label>SKU</label><input name="sku" required value="KH-IC-03"></div>
<div class="field"><label>Sales channel</label><select name="sales_channel"><option>app</option><option selected>web</option><option>marketplace</option><option>partner_outlet</option></select></div>
<div class="field"><label>Payment mode</label><select name="payment_mode"><option selected>prepaid_upi</option><option>prepaid_card</option><option>cod</option><option>emi</option></select></div>
<div class="field"><label>Discount (%)</label><input name="discount_pct" type="number" min="0" max="100" value="13" required></div>
<div class="field"><label>Quantity</label><input name="qty" type="number" min="1" value="1" required></div>
<div class="field"><label>Order value (Rs)</label><input name="order_value_inr" type="number" min="0" step="0.01" value="3521.76" required></div>
<div class="field"><label>Promised delivery (days)</label><input name="promised_delivery_days" type="number" min="1" max="60" value="7" required></div>
<div class="field"><label>Delivery pincode</label><input name="delivery_pincode" value="440378" required></div>
<div class="field"><label>Gift order?</label><select name="is_gift"><option selected>N</option><option>Y</option></select></div>
<div class="field"><label>Customer prior orders</label><input name="customer_prior_orders" type="number" min="0" value="2" required></div>
<div class="field"><label>Customer prior returns</label><input name="customer_prior_returns" type="number" min="0" value="1" required></div>
<div class="field wide"><label>Delivery note (optional)</label><input name="delivery_note" value="Office address, weekdays only"></div>
</div><div class="actions"><button id="submit" type="submit">Check return risk</button><span class="hint">Example order KO2610504 · expected batch score approximately 11.74%</span></div></form></div>
<div class="card result" id="result"><div class="eyebrow">Prediction result</div><div><span class="score" id="score">—</span> <span class="pill" id="level">—</span></div><p id="order"></p><div class="recommend" id="recommend"></div><h3>Why this score?</h3><ul class="reasons" id="reasons"></ul><p class="hint" id="note"></p></div>
<div class="footer">Decision support only. Do not automatically hold an order solely on this score. Follow current Kestrel operations policy.</div></div>
<script>
const form=document.getElementById('form');const button=document.getElementById('submit');const result=document.getElementById('result');
form.addEventListener('submit',async(e)=>{e.preventDefault();button.disabled=true;button.textContent='Scoring…';result.style.display='none';
const f=new FormData(form);const d=Object.fromEntries(f.entries());['discount_pct','qty','order_value_inr','promised_delivery_days','customer_prior_orders','customer_prior_returns'].forEach(k=>d[k]=Number(d[k]||0));
try{const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});const data=await res.json();if(!res.ok)throw new Error(data.detail||'Prediction failed');
document.getElementById('score').textContent=(data.return_risk_score*100).toFixed(2)+'%';document.getElementById('level').textContent=data.risk_level+' risk';document.getElementById('order').textContent='Order '+data.order_id;
document.getElementById('recommend').textContent=data.recommendation;const ul=document.getElementById('reasons');ul.innerHTML='';(data.reasons||[]).forEach(r=>{const li=document.createElement('li');li.textContent=r;ul.appendChild(li)});document.getElementById('note').textContent=data.explanation_note;result.style.display='block';}
catch(err){result.style.display='block';result.innerHTML='<div class="error">'+String(err.message).replaceAll('<','&lt;')+'</div>';}
finally{button.disabled=false;button.textContent='Check return risk';}});
</script></body></html>'''


@app.get("/", response_class=HTMLResponse)
def screen():
    return HTMLResponse(SCREEN_HTML)
