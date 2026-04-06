# 📉 churn-classifier

> Binary churn prediction for transactional businesses — built and validated at production scale.

A classification pipeline to predict which customers (venues, merchants, accounts, or any transactional entity) are at risk of churning, based exclusively on their behavioral and financial history. No proprietary data required — only timestamps and transaction values.

---

## Why this exists

Most churn models in tutorials use demographic data, CRM fields, or subscription flags. Real transactional businesses — payment processors, marketplaces, SaaS with usage-based billing, food & beverage venues — don't have clean churn labels or structured CRM data. What they have is a ledger: who transacted, when, and how much.

This pipeline was built to answer the question: **can you predict churn using only transaction history?**

The answer, validated in a large-scale production environment, is yes — and with high recall, which is the metric that matters when the cost of missing a churner is higher than the cost of a false alarm.

---

## What it solves

| Problem | How this pipeline addresses it |
|---|---|
| No explicit churn label | Churn is defined as absence of transactions after a configurable `reference_date` window |
| Highly imbalanced classes | SMOTE applied inside each CV fold — no leakage between train and validation |
| Missing values in behavioral features | KNNImputer fitted on training data and versioned separately for inference |
| Features that mean different things at different time points | All features are computed relative to `reference_date`, enabling point-in-time correctness |
| Threshold tuned for business tradeoff | Custom probability threshold (default: 0.55) adjustable without retraining |
| Model drift over time | MLflow experiment tracking with full parameter, metric, and artifact logging |

---

## Use cases

This pipeline generalizes to any business where customers transact over time:

- **Payment processors / acquirers** — predict which merchants will stop processing
- **Marketplaces** — predict which sellers will become inactive
- **Food & beverage venues** — predict which locations will stop operating
- **B2B SaaS with usage data** — predict which accounts are disengaging before cancellation
- **Loyalty programs** — predict which members are about to go dormant
- **Subscription boxes / recurring commerce** — predict churn before the cancellation window

The only requirement: a table with `entity_id`, `transaction_date`, and `transaction_value`.

---

## Feature engineering

Over **80 features** are engineered from raw transaction history, organized in 9 groups:

### 1. Temporal
How long has the entity been active and are they new or established?
- `operation_days` — days from first to reference date
- `recent_operation` — flag for entities < 30 days old
- `operation_6m_to_1y` — flag for the 6–12 month lifecycle window (critical churn zone)

### 2. Transactional
Volume and value patterns across the full history
- Total count, frequency per day, TPV stats (sum, mean, min, max, median)
- Last-30-day metrics: count, TPV sum, TPV average
- Binary flags: `low_transaction_frequency`, `high_transaction_frequency`

### 3. Monthly aggregations
Stability and consistency of behavior over months
- Monthly mean and std of transaction count, TPV, and average ticket
- `transaction_consistency` — inverse of monthly count std; higher = more regular

### 4. Revenue (configurable)
Take rate and revenue patterns — replace with your own margin/revenue signal
- Monthly take rate (revenue / TPV): mean, std, min, max, range, coefficient of variation
- Take rate lags: 1, 2, and 3 months prior to reference date
- TPV lags: absolute and relative to historical median

### 5. Recency & decline signals
Early warning indicators of disengagement
- `days_since_last_transaction`
- `is_dormant` — no transaction in 30+ days
- `tpv_l7d_vs_l30d_ratio` — normalized daily TPV, last 7d vs 30d
- `tpv_l30d_vs_l90d_ratio` — recent 30d vs previous 60d
- `tpv_current_vs_peak_ratio` — current month vs all-time peak

### 6. Activity patterns
Behavioral momentum over the recent 90-day window
- `consecutive_declining_weeks` — weeks in a row with TPV below prior week
- `is_in_sustained_decline` — 3+ consecutive declining weeks
- `max_days_inactive_l90d` — longest gap between transactions
- `transaction_frequency_change` — recent 30d vs historical average
- `avg_ticket_decline_rate` — ticket value change: 30d vs 90d
- `health_score` (0–1) — composite of trend + recency + peak ratio
- `early_warning_score` (0–8) — weighted sum of risk signals

### 7. Lifecycle & volatility
Long-term trajectory and stability of the entity
- `days_since_peak_tpv` — how long since the entity's best month
- `growth_trajectory` — current month TPV / first month TPV
- `early_stage_decline` — entity < 90 days old with TPV below 50% of first month
- `tpv_shock_l7d` — TPV dropped >50% vs prior week
- `sudden_inactivity` — active entity (>3 tx/week) with 14+ days of silence
- `tpv_volatility_l30d` — daily TPV standard deviation
- `cv_tpv_l30d_vs_l90d` — volatility ratio: increasing = risk
- `tpv_trend_slope_l90d` — linear regression slope of daily TPV
- `is_accelerating_decline` — 30d slope more negative than 90d slope

### 8. Categorical (optional)
- Entity size categories (XS/S/M/L/XL) — one-hot encoded as booleans
- Acquisition type (Field / Inside / Self-serve) — one-hot encoded

---

## Model

**Algorithm:** CatBoostClassifier
**Validation:** StratifiedKFold (10 folds) with SMOTE applied inside each fold
**Threshold:** 0.55 (configurable — lower for higher recall, higher for higher precision)
**Imputation:** KNNImputer (5 neighbors, versioned separately in MLflow)
**Feature selection:** Correlation filter — features with |corr| < 0.04 with target are dropped

### Key training decisions and why

**SMOTE inside the fold, not before splitting**
Applying SMOTE to the full dataset before cross-validation leaks synthetic minority samples from train into validation. By applying it inside each fold on the training split only, validation metrics reflect real-world class distribution.

**Probability threshold at 0.55, not 0.50**
In churn contexts, the cost of missing a churner (false negative) is typically higher than the cost of a false alarm (false positive). Shifting the threshold above 0.50 increases recall at the cost of some precision — tunable per business context.

**Separate KNNImputer versioning**
The imputer is fitted on training data and saved separately in MLflow. At inference time, it is loaded from the model registry and applied before prediction — preventing distribution shift between training and production imputation.

**Correlation-based feature selection**
After engineering 80+ features, a correlation filter (|corr| < 0.04 with `churned`) removes low-signal features. This reduces dimensionality without manual feature selection and improves generalization.

---

## Tunable parameters

All key parameters are exposed as constants at the top of each module:

```python
# training.py
MODEL_THRESHOLD = 0.55          # Adjust for precision/recall tradeoff
VALIDATION_SIZE = 0.2           # Train/validation split ratio
USE_SMOTE = True                # Toggle SMOTE on/off
SMOTE_K_NEIGHBORS = 5           # SMOTE neighborhood size
N_CV_FOLDS = 10                 # Cross-validation folds

# features.py
DORMANT_DAYS_THRESHOLD = 30         # Days without tx to flag as dormant
SUSTAINED_DECLINE_WEEKS = 3         # Weeks of consecutive decline for flag
WINDOW_SIZE_DAYS = 90               # Lookback window for activity features
CORRELATION_THRESHOLD = 0.04        # Minimum |corr| to keep a feature
KNN_IMPUTER_NEIGHBORS = 5           # Neighbors for missing value imputation
```

---

## Metrics tracked (MLflow)

| Metric | Description |
|---|---|
| `auc_mean / auc_std` | AUC-ROC across 10 CV folds |
| `precision_mean / precision_std` | Precision across folds |
| `recall_mean / recall_std` | Recall across folds |
| `f1_mean / f1_std` | F1-score across folds |
| `val_auc` | AUC on final holdout validation set |
| `val_f1` | F1 on final holdout |
| `n_features` | Number of features after correlation filter |
| `class_0_ratio / class_1_ratio` | Class balance before SMOTE |
| `best_iteration` | CatBoost early stopping iteration |

---

## Project structure

```
churn-classifier/
│
├── README.md
│
├── src/
│   ├── features.py          ← Feature engineering pipeline (80+ features)
│   ├── training.py          ← Model training with StratifiedKFold + SMOTE
│   ├── predict.py           ← Inference pipeline (loads model from MLflow)
│   └── utils.py             ← Shared helpers (imputer, correlation filter)
│
├── examples/
│   ├── example_usage.py     ← End-to-end example with synthetic data
│   └── sample_data.csv      ← Sample input schema
│
└── docs/
    ├── feature_dictionary.md ← Full description of all 80+ features
    └── tuning_guide.md       ← How to adapt the pipeline to your business
```

---

## Input schema

Minimum required columns:

```
entity_id        string    Unique identifier for the entity (merchant, venue, account)
transaction_date date      Date of the transaction
total_value      float     Transaction amount
```

Optional columns (enable additional feature groups):
```
revenue          float     Revenue generated from the transaction (for take rate features)
revenue_type     string    Revenue category (to filter specific revenue types)
entity_size      string    Size category: XS / S / M / L / XL
acquisition_type string    How the entity was acquired: Field / Inside / Other
```

---

## Quick start

```python
import pandas as pd
from src.features import generate_all_features
from src.training import train_churn_model
from src.predict import predict_churn

# 1. Load your transaction data
transactions = pd.read_csv("your_transactions.csv", parse_dates=["transaction_date"])

# 2. Define the reference date (point-in-time cutoff)
reference_date = pd.Timestamp("2024-06-01")

# 3. Generate features
features = generate_all_features(
    transactions=transactions,
    reference_date=reference_date,
    entity_col="entity_id",
    date_col="transaction_date",
    value_col="total_value"
)

# 4. Train (if you have labels)
model = train_churn_model(features, target_col="churned")

# 5. Predict
probabilities = predict_churn(model, features)
```

---

## Adapting to your business

**Redefining churn:**
Change what constitutes churn in your context by adjusting the label generation logic. The default is: no transaction for N days after `reference_date`. Set N based on your typical transaction frequency.

**Replacing take rate features:**
If you don't have revenue data, remove the take rate feature group or replace it with your own margin or engagement signal (e.g., login frequency, feature usage, support tickets).

**Scaling to millions of entities:**
The pipeline processes features in memory. For very large datasets, wrap each feature group in batches by `entity_id` and write intermediate results to Parquet before merging.

**Integrating with your orchestrator:**
The pipeline is framework-agnostic. The Dagster-specific decorators (`@asset`) can be removed — each function is a pure Python function that takes a DataFrame and returns a DataFrame.

---

## Production-validated insights

After running this pipeline at scale across thousands of entities over multiple months, a few findings are worth noting:

**The most predictive signals:**
1. `consecutive_declining_weeks` — behavioral momentum is the strongest leading indicator
2. `tpv_current_vs_peak_ratio` — entities far from their peak rarely recover without intervention
3. `days_since_last_transaction` — recency is a simple but powerful signal
4. `health_score` — the composite score outperforms any single metric

**What doesn't work as expected:**
- Raw TPV level is a weak predictor on its own — growth trajectory matters more than size
- Monthly averages without trend direction can be misleading for seasonal businesses
- New entities (<30 days) should be treated as a separate cohort or excluded from scoring

**Threshold guidance:**
- Set threshold to **0.45–0.50** if your retention team can handle more leads (higher recall)
- Set threshold to **0.60–0.65** if you want fewer, higher-confidence interventions (higher precision)
- Recalibrate monthly against actual churn outcomes

---

## Requirements

```
catboost>=1.2
scikit-learn>=1.3
imbalanced-learn>=0.11
pandas>=2.0
numpy>=1.26
mlflow>=2.9
```

---

## License

MIT
