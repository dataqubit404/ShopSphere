import pytest
import pandas as pd
import numpy as np
from src.data_loader import (
    normalize_column_names,
    validate_columns,
    generate_synthetic_demo_data,
    get_data,
    REQUIRED_COLUMNS
)

def test_normalize_column_names():
    raw_df = pd.DataFrame({
        "invoice_no": ["101"],
        "stock code": ["A1"],
        "Description": ["Test Item"],
        "Qty": [2],
        "invoice-date": ["2023-01-01"],
        "unit_price": [5.5],
        "cust_id": [12345],
        "country": ["UK"]
    })
    norm_df = normalize_column_names(raw_df)
    for col in REQUIRED_COLUMNS:
        assert col in norm_df.columns, f"Expected {col} in normalized columns"

def test_validate_columns():
    valid_df = pd.DataFrame({col: [1] for col in REQUIRED_COLUMNS})
    is_valid, missing = validate_columns(valid_df)
    assert is_valid is True
    assert len(missing) == 0

    invalid_df = pd.DataFrame({"InvoiceNo": [1], "StockCode": ["A"]})
    is_valid, missing = validate_columns(invalid_df)
    assert is_valid is False
    assert "CustomerID" in missing

def test_synthetic_data_generation():
    df = generate_synthetic_demo_data(num_customers=20, num_invoices=50, seed=123)
    assert len(df) > 0
    is_valid, missing = validate_columns(df)
    assert is_valid is True
    # Verify presence of cancellations in synthetic data
    cancellations = df[df["InvoiceNo"].str.startswith("C", na=False)]
    assert len(cancellations) > 0, "Synthetic dataset should contain cancellation invoices"

def test_get_data_fallback(tmp_path):
    df, meta = get_data(raw_dir=tmp_path)
    assert meta["is_demo"] is True
    assert len(df) > 0
