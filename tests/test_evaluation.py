import pytest
import pandas as pd
import numpy as np
from src.evaluation import (
    chronological_split,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_average_precision_at_k,
    compute_ndcg_at_k,
    evaluate_recommender_system
)
from src.data_loader import generate_synthetic_demo_data
from src.preprocessing import preprocess_data

def test_metric_calculations_deterministic():
    recommended = ["A", "B", "C", "D", "E"]
    actual = {"A", "C"}
    
    # Precision@5 = 2 / 5 = 0.4
    p5 = compute_precision_at_k(recommended, actual, 5)
    assert np.isclose(p5, 0.4)

    # Precision@2 = 1 / 2 = 0.5 (only A in first 2)
    p2 = compute_precision_at_k(recommended, actual, 2)
    assert np.isclose(p2, 0.5)

    # Recall@5 = 2 / 2 = 1.0
    r5 = compute_recall_at_k(recommended, actual, 5)
    assert np.isclose(r5, 1.0)

    # Recall@2 = 1 / 2 = 0.5
    r2 = compute_recall_at_k(recommended, actual, 2)
    assert np.isclose(r2, 0.5)

    # AP@5: item 1 (hit, 1/1), item 2 (miss), item 3 (hit, 2/3), 4,5 miss
    # ap = (1.0 + 2/3) / 2 = 5/6 = 0.8333...
    ap5 = compute_average_precision_at_k(recommended, actual, 5)
    assert np.isclose(ap5, 5.0 / 6.0)

    # NDCG@5:
    # dcg = 1/log2(2) + 1/log2(4) = 1.0 + 0.5 = 1.5
    # idcg = 1/log2(2) + 1/log2(3) = 1.0 + 0.63092975 = 1.63092975
    # ndcg = 1.5 / 1.63092975 = 0.91972...
    ndcg5 = compute_ndcg_at_k(recommended, actual, 5)
    assert np.isclose(ndcg5, 1.5 / (1.0 + 1.0 / np.log2(3)))

def test_chronological_split_no_leakage():
    dates = pd.date_range("2023-01-01", periods=100, freq="D")
    df = pd.DataFrame({
        "InvoiceDate": dates,
        "StockCode": ["P1"] * 100,
        "Quantity": [1] * 100
    })
    train, test, split_date = chronological_split(df, train_ratio=0.8)
    
    assert train["InvoiceDate"].max() <= split_date
    assert test["InvoiceDate"].min() > split_date
    assert len(train) == 80
    assert len(test) == 20

def test_evaluation_pipeline_end_to_end():
    raw_df = generate_synthetic_demo_data(num_customers=50, num_invoices=200, seed=42)
    _, cust_purchases, _, _ = preprocess_data(raw_df)
    
    eval_df, meta = evaluate_recommender_system(
        cust_purchases,
        k_values=(5, 10),
        train_ratio=0.75,
        max_eval_users=30
    )
    
    assert not eval_df.empty
    assert "Model" in eval_df.columns
    assert "Precision@5" in eval_df.columns
    assert "CatalogCoveragePct" in eval_df.columns
    assert len(eval_df) == 4 # 4 candidate models evaluated
    assert "evaluation_protocol" in meta
