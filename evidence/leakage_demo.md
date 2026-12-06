# Leakage diagnostic: the apparent 95% route is invalid

A one-condition rule on `last_service_event_type` produces **95.53% accuracy** on the latest historical holdout. This is not a valid dispatch-time model.

Rule: `returned = 1` when `last_service_event_type == REVERSE_PICKUP`, otherwise `0`.

| Metric | Result |
|---|---:|
| Validation orders | 2,126 |
| Actual returns | 245 |
| Accuracy | 95.53% |
| Precision | 100.00% |
| Recall | 61.22% |

Confusion matrix (rows = actual [not returned, returned]; columns = predicted [not returned, returned]):

```text
[[1881, 0],
 [95, 150]]
```

The reason this is invalid: the policy says a return is raised by the customer and, once approved, logistics books reverse pickup and the service system records `REVERSE_PICKUP`. The email thread says service/pickup columns were extracted from the service system as of export day, not necessarily at dispatch. The field therefore exposes a downstream event from the return workflow.

The latest unlabelled snapshot contains NONE=1,553, INSTALL_BOOKED=543; non-null pickup timestamps: **0**. The `REVERSE_PICKUP` value is absent from the test snapshot, so this rule would simply classify every test order as not returned. Test labels are unavailable; test accuracy cannot be inferred.

**Decision:** exclude `last_service_event_type` and `pickup_scheduled_at`. Never present this 95.53% retrospective result as model performance.
