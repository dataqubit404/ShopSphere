import pytest
import pandas as pd
import numpy as np
from src.preprocessing import clean_customer_id, clean_description, preprocess_data

def test_clean_customer_id():
    assert clean_customer_id(12345.0) == "12345"
    assert clean_customer_id(" 67890 ") == "67890"
    assert clean_customer_id(np.nan) is None
    assert clean_customer_id(None) is None

def test_clean_description():
    assert clean_description("  white heart t-light  ") == "WHITE HEART T-LIGHT"
    assert clean_description(None) == "UNKNOWN PRODUCT"

def test_cancellation_and_returns_isolation():
    raw_data = pd.DataFrame([
        {"InvoiceNo": "536365", "StockCode": "85123A", "Description": "Hanger", "Quantity": 6, "InvoiceDate": "2023-01-01", "UnitPrice": 2.55, "CustomerID": 17850, "Country": "UK"},
        {"InvoiceNo": "C536366", "StockCode": "85123A", "Description": "Hanger", "Quantity": -6, "InvoiceDate": "2023-01-01", "UnitPrice": 2.55, "CustomerID": 17850, "Country": "UK"},
        {"InvoiceNo": "536367", "StockCode": "22699", "Description": "Cup", "Quantity": -2, "InvoiceDate": "2023-01-02", "UnitPrice": 3.00, "CustomerID": 17850, "Country": "UK"},
    ])
    valid, cust, returns, report = preprocess_data(raw_data)
    
    # Valid purchases should NOT contain C536366 or negative quantity
    assert len(valid) == 1
    assert valid.iloc[0]["InvoiceNo"] == "536365"
    assert len(returns) == 2
    assert report["cancellations_count"] == 2

def test_duplicate_removal():
    row = {"InvoiceNo": "536365", "StockCode": "85123A", "Description": "Hanger", "Quantity": 6, "InvoiceDate": "2023-01-01 10:00:00", "UnitPrice": 2.55, "CustomerID": 17850, "Country": "UK"}
    raw_data = pd.DataFrame([row, row.copy()])
    valid, cust, returns, report = preprocess_data(raw_data)
    assert len(valid) == 1
    assert report["duplicate_rows_count"] == 1

def test_invalid_price_and_zero_quantity():
    raw_data = pd.DataFrame([
        {"InvoiceNo": "536368", "StockCode": "POST", "Description": "Postage", "Quantity": 0, "InvoiceDate": "2023-01-01", "UnitPrice": 0.0, "CustomerID": 17850, "Country": "UK"},
        {"InvoiceNo": "536369", "StockCode": "22699", "Description": "Cup", "Quantity": 1, "InvoiceDate": "2023-01-01", "UnitPrice": -10.0, "CustomerID": 17850, "Country": "UK"},
        {"InvoiceNo": "536370", "StockCode": "22699", "Description": "Cup", "Quantity": 5, "InvoiceDate": "2023-01-01", "UnitPrice": 2.0, "CustomerID": 17850, "Country": "UK"},
    ])
    valid, cust, returns, report = preprocess_data(raw_data)
    assert len(valid) == 1
    assert valid.iloc[0]["InvoiceNo"] == "536370"
    assert report["invalid_price_count"] >= 1

def test_revenue_calculation():
    raw_data = pd.DataFrame([
        {"InvoiceNo": "536371", "StockCode": "A1", "Description": "Item 1", "Quantity": 4, "InvoiceDate": "2023-01-01", "UnitPrice": 2.50, "CustomerID": 10001, "Country": "UK"},
        {"InvoiceNo": "536372", "StockCode": "A2", "Description": "Item 2", "Quantity": 10, "InvoiceDate": "2023-01-02", "UnitPrice": 1.50, "CustomerID": 10002, "Country": "UK"},
    ])
    valid, cust, returns, report = preprocess_data(raw_data)
    assert "Revenue" in valid.columns
    assert valid.loc[valid["InvoiceNo"] == "536371", "Revenue"].values[0] == 10.00
    assert valid.loc[valid["InvoiceNo"] == "536372", "Revenue"].values[0] == 15.00
    assert report["total_valid_revenue"] == 25.00

def test_guest_customer_handling():
    raw_data = pd.DataFrame([
        {"InvoiceNo": "536373", "StockCode": "A1", "Description": "Item 1", "Quantity": 2, "InvoiceDate": "2023-01-01", "UnitPrice": 5.0, "CustomerID": np.nan, "Country": "UK"},
        {"InvoiceNo": "536374", "StockCode": "A2", "Description": "Item 2", "Quantity": 1, "InvoiceDate": "2023-01-01", "UnitPrice": 10.0, "CustomerID": 12345, "Country": "UK"},
    ])
    valid, cust, returns, report = preprocess_data(raw_data)
    assert len(valid) == 2
    assert len(cust) == 1
    assert cust.iloc[0]["CustomerID"] == "12345"
    assert report["guest_purchases_count"] == 1
