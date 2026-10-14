import pytest
import pandas as pd
import io
from src.data_loader import generate_synthetic_demo_data
from src.preprocessing import preprocess_data
from src.feature_engineering import calculate_rfm, prepare_clustering_features
from src.customer_clustering import fit_customer_clusters
from src.association_mining import build_basket_matrix, mine_frequent_itemsets, generate_association_rules_df
from src.recommender import HybridRecommender

def test_export_generation():
    raw_df = generate_synthetic_demo_data(num_customers=15, num_invoices=40, seed=42)
    valid_df, cust_df, returns_df, report = preprocess_data(raw_df)
    
    # 1. Cleaned purchases export
    csv_buf = io.StringIO()
    valid_df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)
    reloaded_valid = pd.read_csv(csv_buf)
    assert len(reloaded_valid) == len(valid_df)
    assert "Revenue" in reloaded_valid.columns

    # 2. Customer segmentation export
    rfm_df = calculate_rfm(cust_df)
    scaled_feats, _, _, _ = prepare_clustering_features(rfm_df)
    segmented, _, profile, _ = fit_customer_clusters(rfm_df, scaled_feats, k=2, seed=42)
    
    seg_buf = io.StringIO()
    segmented.to_csv(seg_buf, index=False)
    seg_buf.seek(0)
    reloaded_seg = pd.read_csv(seg_buf)
    assert "Segment" in reloaded_seg.columns
    assert len(reloaded_seg) == len(segmented)

    # 3. Association rules export
    basket_df, stock_map, _ = build_basket_matrix(valid_df, min_product_frequency=1)
    itemsets, _ = mine_frequent_itemsets(basket_df, min_support=0.05)
    rules = generate_association_rules_df(itemsets, num_invoices=len(basket_df), min_confidence=0.1, min_lift=0.5, stockcode_map=stock_map)
    
    rules_buf = io.StringIO()
    rules.to_csv(rules_buf, index=False)
    rules_buf.seek(0)
    reloaded_rules = pd.read_csv(rules_buf)
    assert "rule_repr" in reloaded_rules.columns

def test_missing_customer_history_and_large_k():
    raw_df = generate_synthetic_demo_data(num_customers=10, num_invoices=25, seed=42)
    valid_df, _, _, _ = preprocess_data(raw_df)
    
    rec = HybridRecommender().fit(valid_df)
    
    # Missing customer history -> should safely fall back to popularity without throwing an exception
    recs_missing = rec.recommend(customer_id="NON_EXISTENT_CUSTOMER_ID", top_k=5)
    assert len(recs_missing) == 5
    assert "Popularity" in recs_missing.iloc[0]["PrimaryMethod"]
    
    # Requesting top_k larger than catalog
    catalog_len = len(rec.product_catalog)
    recs_large_k = rec.recommend(top_k=catalog_len + 50)
    assert len(recs_large_k) <= catalog_len


def test_init_app_state():
    import streamlit as st
    from src.app_state import init_app_state
    
    init_app_state()
    assert "cart" in st.session_state
    assert isinstance(st.session_state.cart, dict)
    assert "selected_customer" in st.session_state
    assert "k_clusters" in st.session_state

