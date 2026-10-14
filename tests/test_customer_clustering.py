import pytest
import pandas as pd
import numpy as np
from src.feature_engineering import calculate_rfm, prepare_clustering_features
from src.customer_clustering import evaluate_kmeans_clusters, fit_customer_clusters

@pytest.fixture
def sample_customer_transactions():
    return pd.DataFrame([
        {"InvoiceNo": "INV1", "CustomerID": "C1", "StockCode": "P1", "Quantity": 2, "UnitPrice": 10.0, "Revenue": 20.0, "InvoiceDate": pd.Timestamp("2023-01-01")},
        {"InvoiceNo": "INV2", "CustomerID": "C1", "StockCode": "P2", "Quantity": 1, "UnitPrice": 30.0, "Revenue": 30.0, "InvoiceDate": pd.Timestamp("2023-01-10")},
        {"InvoiceNo": "INV3", "CustomerID": "C2", "StockCode": "P1", "Quantity": 5, "UnitPrice": 10.0, "Revenue": 50.0, "InvoiceDate": pd.Timestamp("2023-01-05")},
        {"InvoiceNo": "INV4", "CustomerID": "C3", "StockCode": "P3", "Quantity": 1, "UnitPrice": 5.0, "Revenue": 5.0, "InvoiceDate": pd.Timestamp("2023-01-12")},
        {"InvoiceNo": "INV5", "CustomerID": "C4", "StockCode": "P2", "Quantity": 10, "UnitPrice": 20.0, "Revenue": 200.0, "InvoiceDate": pd.Timestamp("2023-01-14")},
        {"InvoiceNo": "INV6", "CustomerID": "C4", "StockCode": "P4", "Quantity": 4, "UnitPrice": 50.0, "Revenue": 200.0, "InvoiceDate": pd.Timestamp("2023-01-15")},
    ])

def test_calculate_rfm(sample_customer_transactions):
    ref_date = pd.Timestamp("2023-01-16")
    rfm = calculate_rfm(sample_customer_transactions, reference_date=ref_date)
    
    assert len(rfm) == 4
    c1 = rfm[rfm["CustomerID"] == "C1"].iloc[0]
    assert c1["Frequency"] == 2
    assert c1["Monetary"] == 50.0
    assert c1["AvgOrderValue"] == 25.0
    assert c1["UniqueProducts"] == 2
    # Last purchase for C1 was 2023-01-10, ref is 2023-01-16 -> 6 days
    assert c1["Recency"] == 6.0

def test_prepare_clustering_features(sample_customer_transactions):
    rfm = calculate_rfm(sample_customer_transactions)
    scaled_array, scaler, trans_df, meta = prepare_clustering_features(rfm)
    
    assert scaled_array.shape == (4, 3)
    assert np.isclose(scaled_array.mean(axis=0), 0, atol=1e-5).all()
    assert np.isclose(scaled_array.std(axis=0), 1, atol=1e-5).all()
    assert "Recency" in meta["raw_skewness"]

def test_kmeans_evaluation_and_fitting(sample_customer_transactions):
    rfm = calculate_rfm(sample_customer_transactions)
    scaled_array, _, _, _ = prepare_clustering_features(rfm)
    
    eval_res = evaluate_kmeans_clusters(scaled_array, k_range=range(2, 4))
    assert len(eval_res["k_values"]) > 0
    assert "optimal_k" in eval_res

    segmented, model, profile, meta = fit_customer_clusters(rfm, scaled_array, k=2, seed=42)
    assert "Cluster" in segmented.columns
    assert "Segment" in segmented.columns
    assert "PCA1" in segmented.columns
    assert len(profile) == 2
    assert np.isclose(profile["PctOfTotalRevenue"].sum(), 100.0, atol=0.5)
