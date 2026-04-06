"""
End-to-end example using synthetic transaction data.

This script demonstrates the full pipeline:
1. Generate synthetic transactional data
2. Compute the churn label
3. Run feature engineering
4. Train the model
5. Evaluate and inspect results

No external dependencies beyond the requirements.txt.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ── 1. Generate synthetic data ────────────────────────────────────────────────

np.random.seed(42)

N_ENTITIES = 500
N_DAYS = 365
REFERENCE_DATE = pd.Timestamp("2024-06-01")
CHURN_WINDOW_DAYS = 45  # No transaction for 45 days after reference = churned

entity_ids = [f"entity_{i:04d}" for i in range(N_ENTITIES)]
start_date = REFERENCE_DATE - timedelta(days=N_DAYS)

transactions = []

for entity_id in entity_ids:
    # Randomly assign churn status (30% churn rate)
    will_churn = np.random.random() < 0.30

    # Generate transaction history
    n_transactions = np.random.poisson(lam=50 if not will_churn else 30)
    if n_transactions == 0:
        continue

    # Churning entities have their last transaction before the reference date
    if will_churn:
        max_tx_date = REFERENCE_DATE - timedelta(days=np.random.randint(46, 120))
    else:
        max_tx_date = REFERENCE_DATE + timedelta(days=np.random.randint(1, 30))

    tx_dates = pd.to_datetime(
        np.sort(np.random.choice(
            pd.date_range(start_date, max_tx_date, freq="D"),
            size=min(n_transactions, len(pd.date_range(start_date, max_tx_date, freq="D"))),
            replace=False
        ))
    )

    for tx_date in tx_dates:
        # Declining value for churning entities over time
        if will_churn:
            days_to_churn = (max_tx_date - tx_date).days
            decay = max(0.2, days_to_churn / 120)
            value = np.random.lognormal(mean=4.5, sigma=0.8) * decay
        else:
            value = np.random.lognormal(mean=4.5, sigma=0.6)

        transactions.append({
            "entity_id": entity_id,
            "transaction_date": tx_date,
            "total_value": round(value, 2),
        })

transactions = pd.DataFrame(transactions)
print(f"Generated {len(transactions):,} transactions for {N_ENTITIES} entities")
print(transactions.head())


# ── 2. Compute churn label ────────────────────────────────────────────────────

# Churned = no transaction in CHURN_WINDOW_DAYS after reference date
last_tx = transactions.groupby("entity_id")["transaction_date"].max().reset_index()
last_tx.columns = ["entity_id", "last_transaction_date"]
last_tx["churned"] = (
    (REFERENCE_DATE - last_tx["last_transaction_date"]).dt.days > CHURN_WINDOW_DAYS
).astype(int)

print(f"\nChurn rate: {last_tx['churned'].mean():.1%}")
print(last_tx["churned"].value_counts())


# ── 3. Feature engineering (simplified) ──────────────────────────────────────
# In the full pipeline, import generate_all_features from src/features.py
# This example shows the logic inline for clarity

def compute_basic_features(transactions, reference_date):
    """Simplified feature set for illustration."""
    df = transactions[transactions["transaction_date"] < reference_date].copy()

    # Temporal
    first_last = df.groupby("entity_id")["transaction_date"].agg(["min", "max"]).reset_index()
    first_last.columns = ["entity_id", "first_tx", "last_tx"]
    first_last["operation_days"] = (reference_date - first_last["first_tx"]).dt.days
    first_last["days_since_last_transaction"] = (reference_date - first_last["last_tx"]).dt.days
    first_last["is_dormant"] = (first_last["days_since_last_transaction"] > 30).astype(int)

    # Transactional
    tx_agg = df.groupby("entity_id").agg(
        total_transaction_count=("transaction_date", "count"),
        transaction_tpv_sum=("total_value", "sum"),
        transaction_tpv_avg=("total_value", "mean"),
        transaction_tpv_std=("total_value", "std"),
    ).reset_index()

    # Last 30 days
    last_30d = df[df["transaction_date"] >= (reference_date - pd.Timedelta(days=30))]
    last_30d_agg = last_30d.groupby("entity_id").agg(
        last_30d_transaction_count=("transaction_date", "count"),
        last_30d_tpv_sum=("total_value", "sum"),
    ).reset_index()

    # Last 90 days
    last_90d = df[df["transaction_date"] >= (reference_date - pd.Timedelta(days=90))]
    last_90d_agg = last_90d.groupby("entity_id").agg(
        last_90d_tpv_sum=("total_value", "sum"),
    ).reset_index()

    # Recency ratio
    features = first_last.merge(tx_agg, on="entity_id", how="left")
    features = features.merge(last_30d_agg, on="entity_id", how="left")
    features = features.merge(last_90d_agg, on="entity_id", how="left")
    features["tpv_l30d_vs_l90d_ratio"] = (
        features["last_30d_tpv_sum"] / features["last_90d_tpv_sum"]
    ).fillna(0)

    # Transaction frequency
    features["transaction_frequency"] = (
        features["total_transaction_count"] / features["operation_days"].replace(0, np.nan)
    ).fillna(0)

    return features.drop(columns=["first_tx", "last_tx"])


features = compute_basic_features(transactions, REFERENCE_DATE)
features = features.merge(last_tx[["entity_id", "churned"]], on="entity_id", how="left")
features["churned"] = features["churned"].fillna(0).astype(int)

print(f"\nFeature matrix shape: {features.shape}")
print(features.describe().T[["mean", "std", "min", "max"]].round(2))


# ── 4. Train the model ────────────────────────────────────────────────────────

from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, f1_score, classification_report
from sklearn.impute import KNNImputer
import warnings
warnings.filterwarnings("ignore")

feature_cols = [c for c in features.columns if c not in ["entity_id", "churned"]]

X = features[feature_cols].copy()
y = features["churned"]

# Impute missing values
imputer = KNNImputer(n_neighbors=5)
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Cross-validation with SMOTE inside each fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
auc_scores = []
f1_scores = []

print("\nRunning 5-fold cross-validation with SMOTE...")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_imputed, y), 1):
    X_train_fold = X_imputed.iloc[train_idx]
    X_val_fold = X_imputed.iloc[val_idx]
    y_train_fold = y.iloc[train_idx]
    y_val_fold = y.iloc[val_idx]

    # Apply SMOTE only on training fold
    smote = SMOTE(k_neighbors=5, random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_fold, y_train_fold)

    model = CatBoostClassifier(
        iterations=200,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        random_seed=42,
        verbose=False,
    )
    model.fit(X_train_resampled, y_train_resampled, eval_set=(X_val_fold, y_val_fold))
    model.set_probability_threshold(0.55)

    y_pred_proba = model.predict_proba(X_val_fold)[:, 1]
    y_pred = model.predict(X_val_fold)

    auc = roc_auc_score(y_val_fold, y_pred_proba)
    f1 = f1_score(y_val_fold, y_pred)
    auc_scores.append(auc)
    f1_scores.append(f1)
    print(f"  Fold {fold}: AUC={auc:.4f}  F1={f1:.4f}")

print(f"\nCV Summary:")
print(f"  AUC: {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}")
print(f"  F1:  {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")


# ── 5. Final model on train/validation split ──────────────────────────────────

X_train, X_val, y_train, y_val = train_test_split(
    X_imputed, y, test_size=0.2, random_state=42, stratify=y
)

smote = SMOTE(k_neighbors=5, random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

final_model = CatBoostClassifier(
    iterations=300,
    learning_rate=0.05,
    depth=6,
    loss_function="Logloss",
    random_seed=42,
    verbose=False,
    early_stopping_rounds=20,
)
final_model.fit(X_train_resampled, y_train_resampled, eval_set=(X_val, y_val))
final_model.set_probability_threshold(0.55)

y_pred = final_model.predict(X_val)
y_proba = final_model.predict_proba(X_val)[:, 1]

print("\n=== Final Model — Validation Results ===")
print(classification_report(y_val, y_pred, target_names=["Active", "Churned"]))
print(f"AUC-ROC: {roc_auc_score(y_val, y_proba):.4f}")


# ── 6. Inspect predictions ────────────────────────────────────────────────────

val_entities = features.iloc[X_val.index].copy()
val_entities["churn_probability"] = y_proba
val_entities["predicted_churn"] = y_pred

print("\n=== Top 10 Highest-Risk Entities ===")
high_risk = val_entities.sort_values("churn_probability", ascending=False).head(10)
print(high_risk[["entity_id", "churn_probability", "days_since_last_transaction",
                  "is_dormant", "tpv_l30d_vs_l90d_ratio", "churned"]].to_string())

print("\n=== Feature Importance (Top 10) ===")
importance = pd.DataFrame({
    "feature": feature_cols,
    "importance": final_model.feature_importances_
}).sort_values("importance", ascending=False).head(10)
print(importance.to_string(index=False))
