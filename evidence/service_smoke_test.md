# Service smoke-test evidence — Logistic Regression V2

Tested locally with FastAPI `TestClient` against the included `models/returns_model.joblib` artefact.

| Check | Result |
|---|---|
| `GET /health` with both customer and product lookups present | HTTP 200; model loaded; both lookup files reported loaded |
| `GET /` employee screen | HTTP 200; page includes the Returns risk check form |
| `POST /predict` with demo order and lookups present | HTTP 200; returned risk score, risk level, 3 employee-readable positive contribution reasons and recommendation |
| `GET /health` with customer and product lookup files temporarily removed | HTTP 200; model loaded; lookup flags false; service reported ready |
| `POST /predict` with lookup files absent | HTTP 200; returned score and readable data-quality note explaining missing lookup features |
| Paid API credentials | Not used |

Demo order returned risk score 0.162301 with the local lookup files present. The missing-lookup smoke test returned score 0.049089; these are demo inputs, not real Kestrel customer recommendations.

Final clean-package test (after excluding all source CSVs from the project bundle):

- `GET /health`: HTTP 200; model loaded; customer and product lookup flags false; service status `ok`.
- `POST /predict` with the sample demo record: HTTP 200; score 0.207771; returned review recommendation and a data-quality note that local lookup-derived features are not loaded.
- This verifies the included model/API can start and fail politely without the source files or a paid API key. Full-feature retraining still requires the original local data pack.
