# Three-minute screen-recording script — V2

Record this locally. Maximum duration: 3:00. No slides.

## Before recording

1. Open the private project folder in VS Code.
2. Start the service: `uvicorn app.main:app --reload`.
3. Open `http://127.0.0.1:8000/` in a browser.
4. Keep the project tree or terminal visible where practical.
5. Use the demo record only. Do not show real customer data, credentials, or raw CSV contents.

## Walkthrough (target 2:50)

**0:00–0:35 — What I found**

Show `evidence/data_audit.json`. Say: “I started by reconciling the datasets and reading the operations policy and email. The training export had 651 duplicate partner-feed re-imports. October 2025 order values were scaled 100 times above catalogue expectation. I also found service and pickup fields that are recorded after a return workflow begins.”

**0:35–1:15 — What I tried and changed**

Show `evidence/model_benchmark_latest_holdout.csv` and `evidence/leakage_demo.md`. Say: “I benchmarked Logistic Regression, CatBoost, LightGBM, XGBoost, Random Forest and other tree models. Logistic Regression was strongest on the leakage-safe holdout. There is a simple service-event rule that scores 95.53% historically, but it uses `REVERSE_PICKUP` after return approval, so I deliberately excluded it. It is not a valid pre-dispatch model.”

**1:15–2:15 — Working service**

Show the employee screen, enter the non-sensitive demo order and click **Check return risk**. Say: “The screen submits one order to FastAPI. The trained Logistic Regression pipeline returns a risk score and the strongest positive model contributions as employee-readable reasons. The score prioritises confirmation calls; it does not automatically block dispatch.”

**2:15–2:50 — Evidence and decision**

Show `evidence/validation_metrics.json` and `memo-to-ritu.md`. Say: “On the latest chronological holdout, the fixed-threshold accuracy was 89.60%, not 95%. The 0.12 call queue would have selected 595 orders, including 156 that returned. Applying the policy's 35% prevention assumption produces an estimated ₹36,015 net handling-cost benefit after calls. This is a backtest assumption to test in a controlled pilot, not a guaranteed saving. I recommend monitored calls and no automatic holds until cancellation costs are known.”

## Final checklist

- [ ] Video is 3:00 or shorter.
- [ ] No slides.
- [ ] Shows what was tried, changed and discarded.
- [ ] Shows the working screen and API result.
- [ ] Explicitly states the 95% target was not achieved with valid pre-dispatch data.
- [ ] Does not show customer data or credentials.
