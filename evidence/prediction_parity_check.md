# Prediction parity check — V2.1

## Finding

The prior V2 service accepted a single order even when customer/product lookup files were absent. Batch `predictions.csv` had been generated using both reference tables. This created two scoring paths with different feature availability. Because `shield_member`, geography, tenure, product family, warranty, launch date, catalogue price and related derived features come from those lookup tables, a score from the service could differ materially from the saved batch score.

The prior browser screen also opened with a synthetic `DEMO-ORDER-001`, dated 2026-12-05. That is not an order in `test_unlabelled.csv`; comparing its prediction to a test-order score is not a valid parity check.

## Correction

- Added `src/inference.py` as the shared scoring function used by both batch generation and the live API.
- API checks that both reference tables loaded, and returns HTTP 503 with an actionable explanation instead of silently scoring with missing features.
- `/health` reports row counts, exact lookup paths and lookup errors.
- Lookup discovery checks the project `data/` folder and its parent `data/` folder to handle double-extracted project folders.
- Prediction input now requires the dispatch-time numeric fields instead of silently replacing missing values with defaults.
- The screen starts with a real test record, `KO2610504`, for a reproducible check.
- Added `/compare-test-order/{order_id}` for exact comparison of one test row against `predictions.csv`.
- Added `src/check_prediction_parity.py` to compare every batch score with the saved file.

## Verification performed against the supplied files

| Check | Result |
|---|---:|
| Test rows compared | 2,096 |
| Maximum absolute probability difference | 0.000000004982 |
| Mean absolute probability difference | 0.000000002493 |
| Rows differing by more than 1e-7 | 0 |
| Overall result | PASS |

The remaining difference is only CSV decimal serialization: `predictions.csv` stores eight decimal places.

### Exact example

For test order `KO2610504`:

- `predictions.csv`: `0.11737352` (11.737352%)
- Recomputed/API-equivalent score: `0.1173735227` (11.73735227%)
- Absolute difference: `0.000000002678`

### Reproducible impact of missing lookup files

For the same raw test row `KO2610504`, using the same fitted model:

- With both customer and product reference tables: **11.737%**
- With both lookup tables missing: **29.496%**

This confirms that missing lookups can create a large difference even when the order fields appear identical.

## Local verification commands

```powershell
python -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/health`. Both lookup flags must be `true`. Then run:

```powershell
python src/check_prediction_parity.py
```

The script must finish with `PASS: all batch scores reproduce predictions.csv within 1e-7`.

For the sample order, open `http://127.0.0.1:8000/compare-test-order/KO2610504` after placing `test_unlabelled.csv` in `data/`.
