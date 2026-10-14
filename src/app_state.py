"""
ShopSense AI - Application State & Caching Manager
Provides centralized, cached data loading, preprocessing, model fitting,
and session state initialization across all Streamlit multipage views.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import pandas as pd
import streamlit as st

from src.data_loader import get_data, find_local_raw_dataset, load_dataset_from_source
from src.preprocessing import preprocess_data
from src.feature_engineering import calculate_rfm, prepare_clustering_features
from src.customer_clustering import evaluate_kmeans_clusters, fit_customer_clusters
from src.association_mining import (
    build_basket_matrix,
    mine_frequent_itemsets,
    generate_association_rules_df,
    benchmark_apriori_vs_fpgrowth,
    compute_cooccurrence_matrix
)
from src.recommender import HybridRecommender


@st.cache_data(show_spinner="Loading and cleaning transaction data...")
def load_and_preprocess_cached(source_path_str: Optional[str] = None, is_demo_requested: bool = False):
    """
    Cached pipeline for loading and cleaning transaction data.
    """
    if not is_demo_requested and source_path_str:
        raw_df, meta = get_data(raw_dir=Path(source_path_str).parent)
    elif not is_demo_requested:
        raw_df, meta = get_data(raw_dir="data/raw")
    else:
        # Force demo mode
        from src.data_loader import generate_synthetic_demo_data
        raw_df = generate_synthetic_demo_data()
        meta = {
            "source_type": "demo",
            "file_name": "Synthetic Demo Dataset",
            "is_demo": True,
            "notes": "Generated realistic synthetic transaction dataset for demo exploration."
        }

    valid_df, cust_df, returns_df, report = preprocess_data(raw_df)
    return raw_df, valid_df, cust_df, returns_df, report, meta


@st.cache_data(show_spinner="Computing RFM customer features and cluster optimization...")
def compute_rfm_and_clustering_cached(cust_df: pd.DataFrame, k: int = 4, seed: int = 42):
    """
    Computes RFM features, scales them, evaluates K-Means across K=2..8,
    and fits the chosen K clusters.
    """
    rfm_df = calculate_rfm(cust_df)
    scaled_feats, scaler, trans_df, trans_meta = prepare_clustering_features(rfm_df)
    eval_results = evaluate_kmeans_clusters(scaled_feats, k_range=range(2, 9), seed=seed)
    segmented_rfm, kmeans_model, profile_df, cluster_meta = fit_customer_clusters(
        rfm_df, scaled_feats, k=k, seed=seed
    )
    return rfm_df, scaled_feats, eval_results, segmented_rfm, profile_df, cluster_meta


@st.cache_data(show_spinner="Mining association rules via Apriori...")
def mine_association_rules_cached(
    valid_df: pd.DataFrame,
    min_support: float = 0.02,
    min_confidence: float = 0.20,
    min_lift: float = 1.0,
    algorithm: str = "apriori",
    top_n_products: int = 250
):
    """
    Builds basket matrix, finds frequent itemsets, and generates association rules.
    """
    basket_df, stock_map, basket_meta = build_basket_matrix(
        valid_df, min_product_frequency=3, top_n_products=top_n_products
    )
    itemsets_df, elapsed_time = mine_frequent_itemsets(
        basket_df, min_support=min_support, algorithm=algorithm
    )
    rules_df = generate_association_rules_df(
        itemsets_df,
        num_invoices=len(basket_df),
        min_confidence=min_confidence,
        min_lift=min_lift,
        stockcode_map=stock_map
    )
    return basket_df, stock_map, basket_meta, itemsets_df, rules_df, elapsed_time


@st.cache_resource(show_spinner="Fitting Hybrid Recommender engine...")
def get_fitted_recommender(valid_df: pd.DataFrame, rules_df: pd.DataFrame):
    """
    Fits and caches the hybrid recommender engine.
    """
    rec = HybridRecommender()
    rec.fit(valid_df, rules_df=rules_df)
    return rec


def init_app_state():
    """
    Initializes global session state variables.
    """
    if "cart" not in st.session_state:
        st.session_state.cart = {} # StockCode -> quantity
    if "selected_customer" not in st.session_state:
        st.session_state.selected_customer = None
    if "k_clusters" not in st.session_state:
        st.session_state.k_clusters = 4
    if "min_support" not in st.session_state:
        st.session_state.min_support = 0.02
    if "min_confidence" not in st.session_state:
        st.session_state.min_confidence = 0.20
    if "min_lift" not in st.session_state:
        st.session_state.min_lift = 1.0


def render_sidebar():
    """
    Renders the unified, professional sidebar across all pages.
    """
    init_app_state()
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 10px 0; border-bottom: 1px solid #334155; margin-bottom: 15px;">
                <h2 style="color: #0EA5E9; margin: 0; font-size: 1.4rem; font-weight: 700;">
                    🛒 ShopSense AI
                </h2>
                <p style="color: #94A3B8; font-size: 0.8rem; margin: 4px 0 0 0;">
                    Customer Behavior Mining & Recommender
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.subheader("Data Source")
        local_raw = find_local_raw_dataset("data/raw")
        
        mode_options = []
        if local_raw is not None:
            mode_options.append(f"Real Dataset ({local_raw.name})")
        mode_options.append("Synthetic Demo Data")
        mode_options.append("Upload File (CSV / XLSX)")

        current_choice = st.selectbox(
            "Dataset Mode",
            mode_options,
            index=0 if local_raw is not None else 0,
            help="Select local real UCI dataset, realistic synthetic demo, or upload your own file."
        )

        uploaded = None
        is_demo = ("Synthetic Demo Data" in current_choice)
        
        if "Upload File" in current_choice:
            uploaded = st.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx"])
            if uploaded is not None:
                is_demo = False

        # Load data based on choice
        if uploaded is not None:
            raw_df, meta = get_data(uploaded_file=uploaded)
            valid_df, cust_df, returns_df, report = preprocess_data(raw_df)
        elif is_demo:
            raw_df, valid_df, cust_df, returns_df, report, meta = load_and_preprocess_cached(is_demo_requested=True)
        else:
            raw_df, valid_df, cust_df, returns_df, report, meta = load_and_preprocess_cached(
                source_path_str=str(local_raw) if local_raw else None,
                is_demo_requested=False
            )

        # Dataset status badge
        if meta.get("is_demo", False):
            st.markdown(
                """
                <div style="background: rgba(245, 158, 11, 0.15); border: 1px solid #F59E0B; border-radius: 6px; padding: 8px; margin: 10px 0;">
                    <span style="color: #F59E0B; font-weight: 600; font-size: 0.82rem;">⚠️ Demo Dataset Active</span>
                    <p style="color: #CBD5E1; font-size: 0.75rem; margin: 2px 0 0 0;">
                        Using synthetic transactions. Real dataset can be placed in <code>data/raw/</code>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div style="background: rgba(16, 185, 129, 0.15); border: 1px solid #10B981; border-radius: 6px; padding: 8px; margin: 10px 0;">
                    <span style="color: #10B981; font-weight: 600; font-size: 0.82rem;">✓ Real Dataset Loaded</span>
                    <p style="color: #CBD5E1; font-size: 0.75rem; margin: 2px 0 0 0;">
                        Source: <b>{meta.get('file_name', 'UCI Online Retail')}</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Quick stats cards
        st.markdown("---")
        st.markdown(
            f"""
            <div style="font-size: 0.8rem; color: #94A3B8; line-height: 1.6;">
                <div>📦 <b>Valid Lines:</b> <span style="color: #F1F5F9;">{report['valid_purchases_count']:,}</span></div>
                <div>👥 <b>Customers:</b> <span style="color: #F1F5F9;">{report['unique_customers_count']:,}</span></div>
                <div>🏷️ <b>Products:</b> <span style="color: #F1F5F9;">{report['unique_products_count']:,}</span></div>
                <div>💰 <b>Net Revenue:</b> <span style="color: #0EA5E9;">£{report['total_valid_revenue']:,.2f}</span></div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Cart quick status
        cart_count = sum(st.session_state.get("cart", {}).values())
        if cart_count > 0:
            st.markdown("---")
            st.markdown(
                f"""
                <div style="background: rgba(14, 165, 233, 0.15); border: 1px solid #0EA5E9; border-radius: 6px; padding: 8px;">
                    <span style="color: #0EA5E9; font-weight: 600; font-size: 0.82rem;">🛒 Simulated Cart</span>
                    <p style="color: #CBD5E1; font-size: 0.75rem; margin: 2px 0 0 0;">
                        <b>{cart_count}</b> items selected.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("---")
        if st.button("🔄 Clear App Cache", help="Clears Streamlit cache to re-run models"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

        return raw_df, valid_df, cust_df, returns_df, report, meta
