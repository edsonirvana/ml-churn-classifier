"""
Shared utilities for the churn classification pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


def select_features_by_correlation(
    features: pd.DataFrame,
    target_col: str = "churned",
    threshold: float = 0.04
) -> pd.DataFrame:
    """
    Drop features with absolute correlation below threshold with the target.

    Always retains the target column and any non-numeric columns.

    Parameters
    ----------
    features : pd.DataFrame
    target_col : str
        Column name of the binary target variable.
    threshold : float
        Minimum |correlation| to keep a feature. Default: 0.04.

    Returns
    -------
    pd.DataFrame with low-signal features removed.
    """
    correlations = features.corr(numeric_only=True)[target_col].abs()
    selected = correlations[correlations >= threshold].index.tolist()

    for col in [target_col, "entity_id"]:
        if col in features.columns and col not in selected:
            selected.append(col)

    dropped = [c for c in features.select_dtypes("number").columns if c not in selected]
    if dropped:
        print(f"[feature_selection] Dropped {len(dropped)} low-correlation features: {dropped}")

    return features[selected]


def impute_features(
    features: pd.DataFrame,
    exclude_cols: list = None,
    n_neighbors: int = 5,
    fitted_imputer=None,
    save_to_mlflow: bool = False,
    mlflow_model_name: str = "churn_feature_imputer"
) -> tuple:
    """
    Impute missing values using KNNImputer.

    In training mode (fitted_imputer=None), fits a new imputer and returns it.
    In inference mode, applies the provided fitted imputer.

    Parameters
    ----------
    features : pd.DataFrame
    exclude_cols : list
        Columns to skip during imputation (IDs, targets, categoricals).
    n_neighbors : int
        KNN neighbors for imputation.
    fitted_imputer : KNNImputer or None
        If None, fit a new imputer (training mode).
        If provided, apply it (inference mode).
    save_to_mlflow : bool
        Whether to log the imputer to MLflow model registry.
    mlflow_model_name : str
        MLflow registered model name for the imputer.

    Returns
    -------
    tuple : (imputed_features DataFrame, fitted KNNImputer)
    """
    if exclude_cols is None:
        exclude_cols = ["entity_id", "churned"]

    impute_cols = [
        c for c in features.columns
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(features[c])
    ]

    result = features.copy()
    result[impute_cols] = result[impute_cols].replace([np.inf, -np.inf], np.nan)

    if fitted_imputer is None:
        imputer = KNNImputer(n_neighbors=n_neighbors)
        result[impute_cols] = imputer.fit_transform(result[impute_cols])

        if save_to_mlflow and MLFLOW_AVAILABLE:
            with mlflow.start_run(run_name="feature_imputer", nested=True):
                mlflow.log_params({"n_neighbors": n_neighbors, "n_features": len(impute_cols)})
                mlflow.sklearn.log_model(
                    imputer,
                    name="model",
                    registered_model_name=mlflow_model_name
                )
    else:
        result[impute_cols] = fitted_imputer.transform(result[impute_cols])
        imputer = fitted_imputer

    return result, imputer


def compute_mdape(y_true: pd.Series, y_pred: pd.Series) -> float:
    """
    Median Absolute Percentage Error.

    Robust alternative to MAPE for datasets with low-volume entries.
    """
    mask = y_pred != 0
    pct_errors = np.abs((y_true[mask] - y_pred[mask]) / y_pred[mask]) * 100
    return float(pct_errors.median())


def print_cv_summary(cv_results: dict, feature_names: list) -> None:
    """Print a formatted cross-validation summary."""
    print("\n" + "=" * 50)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 50)

    for metric in ["auc_scores", "precision_scores", "recall_scores", "f1_scores"]:
        if metric not in cv_results:
            continue
        scores = cv_results[metric]
        label = metric.replace("_scores", "").upper()
        print(f"\n{label}:")
        print(f"  Mean: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
        print(f"  Min:  {np.min(scores):.4f}")
        print(f"  Max:  {np.max(scores):.4f}")

    if "feature_importance" in cv_results and feature_names:
        avg_importance = np.mean(cv_results["feature_importance"], axis=0)
        top_features = (
            pd.DataFrame({"feature": feature_names, "importance": avg_importance})
            .sort_values("importance", ascending=False)
            .head(10)
        )
        print("\nTop 10 Features (avg importance across folds):")
        for _, row in top_features.iterrows():
            print(f"  {row['feature']:<40} {row['importance']:.2f}")
