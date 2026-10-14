"""
ShopSense AI - Feature Engineering Module
Transforms transactional purchase history into customer-level RFM features,
evaluates statistical skewness, applies log-transforms, and scales features for clustering.
"""

from __future__ import annotations
from typing import Tuple, Dict, Any, Optional, List
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def calculate_rfm(
    customer_purchases_df: pd.DataFrame,
    reference_date: Optional[pd.Timestamp] = None
) -> pd.DataFrame:
    """
    Computes Customer-level Recency, Frequency, Monetary (RFM) and behavioral features.
    
    Parameters:
        customer_purchases_df: Cleaned dataframe of valid purchases with non-null CustomerID.
        reference_date: Cutoff date for recency calculation. Defaults to max(InvoiceDate) + 1 day.
        
    Returns:
        DataFrame with one row per CustomerID containing:
        - Recency (days)
        - Frequency (distinct invoices)
        - Monetary (total spend)
        - AvgOrderValue (Monetary / Frequency)
        - UniqueProducts (distinct StockCodes)
        - TotalUnits (sum of Quantity)
        - TenureDays (days between reference_date and first transaction)
    """
    if customer_purchases_df.empty:
        return pd.DataFrame(columns=[
            "CustomerID", "Recency", "Frequency", "Monetary",
            "AvgOrderValue", "UniqueProducts", "TotalUnits", "TenureDays"
        ])

    df = customer_purchases_df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["InvoiceDate"]):
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    if reference_date is None:
        reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    # Customer level aggregation
    rfm = df.groupby("CustomerID").agg(
        LastPurchaseDate=("InvoiceDate", "max"),
        FirstPurchaseDate=("InvoiceDate", "min"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
        UniqueProducts=("StockCode", "nunique"),
        TotalUnits=("Quantity", "sum")
    ).reset_index()

    # Calculate Recency in days
    rfm["Recency"] = (reference_date - rfm["LastPurchaseDate"]).dt.total_seconds() / (24 * 3600.0)
    rfm["Recency"] = rfm["Recency"].round(1)

    # Calculate Tenure in days
    rfm["TenureDays"] = (reference_date - rfm["FirstPurchaseDate"]).dt.total_seconds() / (24 * 3600.0)
    rfm["TenureDays"] = rfm["TenureDays"].round(1)

    # Calculate Average Order Value (AOV)
    rfm["AvgOrderValue"] = (rfm["Monetary"] / rfm["Frequency"]).round(2)
    rfm["Monetary"] = rfm["Monetary"].round(2)

    return rfm


def check_skewness(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, float]:
    """Computes Fisher-Pearson skewness for specified numerical columns."""
    return {col: float(df[col].skew()) for col in feature_cols if col in df.columns}


def prepare_clustering_features(
    rfm_df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    apply_log_transform: bool = True
) -> Tuple[np.ndarray, StandardScaler, pd.DataFrame, Dict[str, Any]]:
    """
    Applies statistical transformations (log1p) and z-score scaling (StandardScaler)
    to RFM features for distance-based clustering algorithms.
    
    Returns:
        scaled_features_array: 2D numpy array ready for K-Means.
        scaler: Fitted StandardScaler instance.
        transformed_df: DataFrame of processed features with CustomerID.
        audit_metadata: Skewness before/after and parameter records.
    """
    if feature_cols is None:
        feature_cols = ["Recency", "Frequency", "Monetary"]

    if rfm_df.empty:
        empty_df = pd.DataFrame(columns=["CustomerID"] + feature_cols)
        scaler = StandardScaler()
        return np.empty((0, len(feature_cols))), scaler, empty_df, {}

    transformed_df = rfm_df[["CustomerID"] + feature_cols].copy()
    raw_skew = check_skewness(rfm_df, feature_cols)

    # Apply log1p transform to reduce heavy right-tail skewness
    # (Since Recency, Frequency, Monetary are >= 0, log1p is well-defined)
    if apply_log_transform:
        for col in feature_cols:
            transformed_df[col] = np.log1p(np.maximum(0, transformed_df[col].values))

    post_transform_skew = check_skewness(transformed_df, feature_cols)

    # Standardize to zero mean and unit variance
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(transformed_df[feature_cols].values)

    audit_metadata = {
        "features_used": feature_cols,
        "raw_skewness": raw_skew,
        "transformed_skewness": post_transform_skew,
        "apply_log_transform": apply_log_transform,
        "n_samples": len(rfm_df),
        "scaler_means": {col: float(m) for col, m in zip(feature_cols, scaler.mean_)},
        "scaler_scales": {col: float(s) for col, s in zip(feature_cols, scaler.scale_)}
    }

    return scaled_array, scaler, transformed_df, audit_metadata
