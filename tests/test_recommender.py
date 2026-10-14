import pytest
import pandas as pd
import numpy as np
from src.recommender import HybridRecommender

@pytest.fixture
def recommender_data():
    transactions = pd.DataFrame([
        {"InvoiceNo": "1", "CustomerID": "U1", "StockCode": "P1", "Description": "Product 1", "Quantity": 2, "UnitPrice": 10.0, "Revenue": 20.0, "InvoiceDate": pd.Timestamp("2023-01-01")},
        {"InvoiceNo": "1", "CustomerID": "U1", "StockCode": "P2", "Description": "Product 2", "Quantity": 1, "UnitPrice": 15.0, "Revenue": 15.0, "InvoiceDate": pd.Timestamp("2023-01-01")},
        {"InvoiceNo": "2", "CustomerID": "U2", "StockCode": "P1", "Description": "Product 1", "Quantity": 1, "UnitPrice": 10.0, "Revenue": 10.0, "InvoiceDate": pd.Timestamp("2023-01-02")},
        {"InvoiceNo": "2", "CustomerID": "U2", "StockCode": "P3", "Description": "Product 3", "Quantity": 3, "UnitPrice": 20.0, "Revenue": 60.0, "InvoiceDate": pd.Timestamp("2023-01-02")},
        {"InvoiceNo": "3", "CustomerID": "U3", "StockCode": "P2", "Description": "Product 2", "Quantity": 2, "UnitPrice": 15.0, "Revenue": 30.0, "InvoiceDate": pd.Timestamp("2023-01-03")},
        {"InvoiceNo": "3", "CustomerID": "U3", "StockCode": "P4", "Description": "Product 4", "Quantity": 1, "UnitPrice": 25.0, "Revenue": 25.0, "InvoiceDate": pd.Timestamp("2023-01-03")},
        {"InvoiceNo": "4", "CustomerID": "U4", "StockCode": "P3", "Description": "Product 3", "Quantity": 1, "UnitPrice": 20.0, "Revenue": 20.0, "InvoiceDate": pd.Timestamp("2023-01-04")},
        {"InvoiceNo": "4", "CustomerID": "U4", "StockCode": "P4", "Description": "Product 4", "Quantity": 2, "UnitPrice": 25.0, "Revenue": 50.0, "InvoiceDate": pd.Timestamp("2023-01-04")},
    ])
    
    rules = pd.DataFrame([
        {
            "antecedents": frozenset(["P1"]),
            "consequents": frozenset(["P2"]),
            "confidence": 0.8,
            "lift": 2.1,
            "support": 0.3,
            "rule_repr": "Product 1 -> Product 2"
        }
    ])
    return transactions, rules

def test_recommender_fitting_and_properties(recommender_data):
    df, rules = recommender_data
    rec = HybridRecommender()
    rec.fit(df, rules_df=rules)
    
    assert rec.is_fitted is True
    assert len(rec.product_catalog) == 4
    # Check no self-similarity
    for item in rec.item_similarity_df.columns:
        assert rec.item_similarity_df.loc[item, item] == 0.0

def test_recommend_for_existing_customer(recommender_data):
    df, rules = recommender_data
    rec = HybridRecommender().fit(df, rules_df=rules)
    
    # Recommend for U1 (who bought P1, P2)
    # With exclude_previously_purchased=True, should only recommend from P3, P4
    recs = rec.recommend(customer_id="U1", top_k=2, exclude_previously_purchased=True)
    assert len(recs) <= 2
    rec_items = recs["StockCode"].tolist()
    assert "P1" not in rec_items
    assert "P2" not in rec_items
    assert "HybridScore" in recs.columns
    assert "Explanation" in recs.columns

def test_cold_start_popularity_fallback(recommender_data):
    df, rules = recommender_data
    rec = HybridRecommender().fit(df, rules_df=rules)
    
    # Unknown user
    recs = rec.recommend(customer_id="UNKNOWN_999", top_k=3)
    assert len(recs) == 3
    # Top recommended should have PrimaryMethod containing Popularity
    assert "Popularity" in recs.iloc[0]["PrimaryMethod"]
