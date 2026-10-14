"""
ShopSense AI - Data Preprocessing & Quality Management Module
Implements deterministic, auditable preprocessing pipelines for e-commerce transactions:
- Safe numeric and date conversion
- Deduplication under documented policy
- Separation of cancellations and returns from valid purchases
- Handling of missing customer IDs and descriptions
- Revenue calculation policy
- Comprehensive before-and-after data quality audit report
"""

from __future__ import annotations
from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd


PREPROCESSING_POLICY_DOC = """
### Data Preprocessing & Quality Management Policy

1. **Deduplication Policy**: Exact duplicate rows across all core fields (InvoiceNo, StockCode, Quantity, InvoiceDate, UnitPrice, CustomerID) are detected and removed, keeping the first occurrence.
2. **Cancellation & Return Policy**: Transactions with `InvoiceNo` starting with 'C' or 'c' and records with `Quantity < 0` are flagged as cancellations/returns. These are strictly excluded from normal purchase modeling and isolated for returns audit.
3. **Price & Quantity Validity Policy**: Only transactions with `Quantity > 0` and `UnitPrice > 0` are admitted as valid purchases. Zero-quantity adjustments, postage fees with 0 price, and bad-debt write-offs are tracked in the exclusion audit.
4. **Customer ID Policy**: Records with missing `CustomerID` are retained for aggregate market-basket and product-level analysis (as genuine guest checkouts), but are strictly excluded from customer segmentation (RFM) and personalized customer recommendation engines.
5. **Revenue Policy**: Net line revenue is computed strictly as: `Revenue = Quantity * UnitPrice`.
"""


def clean_description(val: Any) -> str:
    """Cleans product description text: strips whitespace, standardizes to uppercase."""
    if pd.isna(val):
        return "UNKNOWN PRODUCT"
    s = str(val).strip().upper()
    return s if s else "UNKNOWN PRODUCT"


def clean_customer_id(val: Any) -> Optional[str]:
    """
    Cleans customer ID: formats as an integer string (e.g., '12345') or returns None for missing.
    Prevents CustomerID from being treated as a continuous float.
    """
    if pd.isna(val):
        return None
    try:
        # Convert float like 12345.0 to 12345
        f_val = float(val)
        if np.isnan(f_val):
            return None
        return str(int(f_val))
    except (ValueError, TypeError):
        s = str(val).strip()
        return s if s else None


def preprocess_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Executes the full preprocessing pipeline on raw e-commerce transaction data.
    
    Parameters:
        df: Raw DataFrame with standardized columns.
        
    Returns:
        valid_purchases_df: Cleaned positive purchase transactions.
        customer_purchases_df: Cleaned purchases with verified CustomerID (for RFM & CF).
        returns_df: Isolated cancellation and return transactions.
        quality_report: Comprehensive audit dictionary of records and stages.
    """
    raw_rows_count = len(df)
    
    # Work on a copy
    working = df.copy()

    # 1. Safe Date Parsing
    working["InvoiceDate"] = pd.to_datetime(working["InvoiceDate"], errors="coerce")
    invalid_dates_count = int(working["InvoiceDate"].isna().sum())

    # 2. Safe Numeric Conversion
    working["Quantity"] = pd.to_numeric(working["Quantity"], errors="coerce")
    working["UnitPrice"] = pd.to_numeric(working["UnitPrice"], errors="coerce")
    
    # 3. Clean string columns
    working["InvoiceNo"] = working["InvoiceNo"].astype(str).str.strip()
    working["StockCode"] = working["StockCode"].astype(str).str.strip().str.upper()
    working["Description"] = working["Description"].apply(clean_description)
    working["Country"] = working["Country"].fillna("Unspecified").astype(str).str.strip()

    # Clean CustomerID
    working["CleanCustomerID"] = working["CustomerID"].apply(clean_customer_id)
    missing_cust_id_count = int(working["CleanCustomerID"].isna().sum())
    missing_desc_count = int((working["Description"] == "UNKNOWN PRODUCT").sum())

    # 4. Duplicate Detection & Removal
    dup_mask = working.duplicated(subset=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CleanCustomerID"], keep="first")
    duplicate_rows_count = int(dup_mask.sum())
    deduped = working[~dup_mask].copy()

    # 5. Cancellation & Return Identification
    is_c_invoice = deduped["InvoiceNo"].str.startswith("C", na=False)
    is_neg_qty = deduped["Quantity"] < 0
    cancellation_mask = is_c_invoice | is_neg_qty
    cancellations_count = int(cancellation_mask.sum())

    returns_df = deduped[cancellation_mask].copy()
    if not returns_df.empty:
        returns_df["ReturnAmount"] = (returns_df["Quantity"].abs() * returns_df["UnitPrice"].fillna(0.0)).round(2)

    # 6. Non-positive price / zero quantity filtering on non-cancellations
    non_cancellations = deduped[~cancellation_mask].copy()
    invalid_price_mask = (non_cancellations["UnitPrice"] <= 0) | (non_cancellations["UnitPrice"].isna())
    zero_qty_mask = (non_cancellations["Quantity"] <= 0) | (non_cancellations["Quantity"].isna())

    invalid_price_count = int(invalid_price_mask.sum())
    zero_qty_count = int(zero_qty_mask.sum())

    # 7. Valid purchases selection
    valid_mask = (~invalid_price_mask) & (~zero_qty_mask) & (non_cancellations["InvoiceDate"].notna())
    valid_purchases_df = non_cancellations[valid_mask].copy()

    # Compute Revenue under documented policy
    valid_purchases_df["Revenue"] = (valid_purchases_df["Quantity"] * valid_purchases_df["UnitPrice"]).round(2)
    valid_purchases_df["HasCustomerID"] = valid_purchases_df["CleanCustomerID"].notna()
    
    # Overwrite CustomerID with cleaned string version
    valid_purchases_df["CustomerID"] = valid_purchases_df["CleanCustomerID"]
    valid_purchases_df.drop(columns=["CleanCustomerID"], inplace=True)

    # 8. Customer-specific purchases (records with known customer ID)
    customer_purchases_df = valid_purchases_df[valid_purchases_df["HasCustomerID"]].copy()

    # Metrics for audit report
    total_revenue = float(valid_purchases_df["Revenue"].sum())
    customer_revenue = float(customer_purchases_df["Revenue"].sum())
    unique_customers = int(customer_purchases_df["CustomerID"].nunique())
    unique_products = int(valid_purchases_df["StockCode"].nunique())
    unique_invoices = int(valid_purchases_df["InvoiceNo"].nunique())
    
    min_date = valid_purchases_df["InvoiceDate"].min() if not valid_purchases_df.empty else None
    max_date = valid_purchases_df["InvoiceDate"].max() if not valid_purchases_df.empty else None

    quality_report = {
        "raw_rows_count": raw_rows_count,
        "invalid_dates_count": invalid_dates_count,
        "duplicate_rows_count": duplicate_rows_count,
        "cancellations_count": cancellations_count,
        "invalid_price_count": invalid_price_count,
        "zero_qty_count": zero_qty_count,
        "missing_customer_id_count": missing_cust_id_count,
        "missing_description_count": missing_desc_count,
        "valid_purchases_count": len(valid_purchases_df),
        "customer_eligible_purchases_count": len(customer_purchases_df),
        "guest_purchases_count": len(valid_purchases_df) - len(customer_purchases_df),
        "unique_customers_count": unique_customers,
        "unique_products_count": unique_products,
        "unique_invoices_count": unique_invoices,
        "total_valid_revenue": round(total_revenue, 2),
        "customer_eligible_revenue": round(customer_revenue, 2),
        "date_min": str(min_date) if min_date is not None else None,
        "date_max": str(max_date) if max_date is not None else None,
        "retention_rate_pct": round((len(valid_purchases_df) / raw_rows_count) * 100, 2) if raw_rows_count > 0 else 0.0,
        "policy_documentation": PREPROCESSING_POLICY_DOC
    }

    return valid_purchases_df, customer_purchases_df, returns_df, quality_report
