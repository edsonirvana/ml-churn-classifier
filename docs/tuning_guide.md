# Tuning Guide

How to adapt the churn classifier to your business context.

---

## 1. Redefining the churn label

The default label assumes churn = no transaction for N days after `reference_date`. Adjust N based on your typical transaction frequency:

| Business type | Suggested N |
|---|---|
| Daily transactions (POS, venues) | 30–45 days |
| Weekly transactions (B2B SaaS usage) | 60–90 days |
| Monthly transactions (subscriptions) | 90–120 days |
| Irregular / seasonal | Use a percentile of inter-transaction gaps |

For seasonal businesses, consider defining churn relative to the same period last year rather than a fixed window.

---

## 2. Adjusting the probability threshold

The default threshold is 0.55. This controls the tradeoff between precision (fewer false alarms) and recall (fewer missed churners).

```python
# Lower threshold = higher recall, more interventions
model.set_probability_threshold(0.45)

# Higher threshold = higher precision, fewer interventions
model.set_probability_threshold(0.65)
```

**When to lower the threshold:**
- Your retention team has capacity to contact many accounts
- The cost of missing a churner (lost revenue) is high
- You're early-stage and want broad coverage

**When to raise the threshold:**
- Your retention resources are limited
- You want high-confidence signals only
- False positives have a meaningful cost (discount offers, account manager time)

---

## 3. Removing feature groups you don't need

Each feature group is a separate function — remove any group from the merge step in `generate_all_features()` if your data doesn't support it:

```python
# Remove revenue features if you don't have margin/revenue data
all_feature_dfs = [
    features,
    operation_days_feature,
    transaction_features,
    monthly_features,
    # take_rate_features,        ← comment out
    # take_rate_lag_features,    ← comment out
    # tpv_lag_features,          ← comment out
    recency_decline_features,
    activity_pattern_features,
    lifecycle_volatility_features,
]
```

The correlation filter will also automatically drop low-signal features regardless.

---

## 4. Handling seasonal businesses

For entities with strong seasonality (e.g., event venues, summer-only merchants), the trend-based features can generate false positives in off-season. Two approaches:

**Option A:** Add a seasonality flag as a categorical feature and let CatBoost learn the interaction.

**Option B:** Train separate models for peak-season and off-season entities.

**Option C:** Adjust `reference_date` logic to compare against the same month last year instead of trailing windows.

---

## 5. Scaling to large datasets

For millions of entities, wrap the feature engineering in batches:

```python
BATCH_SIZE = 10_000
entity_ids = transactions["entity_id"].unique()
batches = [entity_ids[i:i+BATCH_SIZE] for i in range(0, len(entity_ids), BATCH_SIZE)]

all_features = []
for batch in batches:
    batch_tx = transactions[transactions["entity_id"].isin(batch)]
    batch_features = generate_all_features(batch_tx, reference_date)
    all_features.append(batch_features)

features = pd.concat(all_features, ignore_index=True)
```

---

## 6. Retraining cadence

The model should be retrained when:
- Class distribution shifts (churn rate changes significantly)
- New entity cohorts with different behavior are onboarded
- Business rule changes affect what "churn" means
- MDAPE or AUC on a holdout set degrades > 5% from baseline

A monthly retraining cadence worked well in production. The KNNImputer should always be retrained alongside the model.

---

## 7. Adapting the health_score composite

The `health_score` is a weighted composite of three signals:

```python
health_score = (
    0.35 * trend_component +     # tpv_l30d_vs_l90d_ratio, capped at 1.0
    0.35 * recency_component +   # 1 - (days_since_last_tx / 30), capped at 1.0
    0.30 * peak_component        # tpv_current_vs_peak_ratio, capped at 1.0
)
```

Adjust the weights based on which signal is most predictive in your business. For daily-transaction businesses, recency tends to dominate. For lower-frequency businesses, the peak ratio matters more.

---

## 8. Calibrating the early_warning_score

The default scoring:
- Sustained decline (≥3 weeks): **3 points**
- Dormant (>30 days): **2 points**
- Mildly inactive (>14 days): **1 point**
- TPV dropped >50% vs prior period: **2 points**

Adjust the weights based on which signals are most correlated with actual churn in your data. Run a feature importance analysis after training and realign the scoring.
