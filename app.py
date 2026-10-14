"""
ShopSense AI - E-Commerce Customer Behavior Mining & Recommendation System
Main Streamlit Application Entrypoint
"""

from __future__ import annotations
import streamlit as st

# Configure wide layout and page metadata
st.set_page_config(
    page_title="ShopSense AI — E-Commerce Data Mining",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

from src.app_state import init_app_state, render_sidebar

# Initialize state
init_app_state()

# Global custom CSS for deep navy / sleek styling
st.markdown(
    """
    <style>
    /* Global Background and font styling */
    .stApp {
        background-color: #0B1120;
        color: #F1F5F9;
    }
    
    /* Card panel styling */
    .metric-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    .metric-card:hover {
        border-color: #0EA5E9;
        transition: all 0.2s ease-in-out;
    }
    .metric-label {
        font-size: 0.85rem;
        font-weight: 500;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 4px;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #10B981;
        margin-top: 2px;
    }

    /* Badge styles */
    .badge-primary {
        background: rgba(14, 165, 233, 0.2);
        color: #38BDF8;
        border: 1px solid #0EA5E9;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-teal {
        background: rgba(20, 184, 166, 0.2);
        color: #2DD4BF;
        border: 1px solid #14B8A6;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Render global sidebar
raw_df, valid_df, cust_df, returns_df, report, meta = render_sidebar()

# Landing page header
st.markdown(
    """
    <div style="padding: 10px 0 20px 0;">
        <span class="badge-primary">ACADEMIC DATA MINING PROJECT</span>
        <span class="badge-teal" style="margin-left: 6px;">PORTFOLIO EDITION</span>
        <h1 style="color: #F8FAFC; font-size: 2.6rem; font-weight: 800; margin: 12px 0 4px 0;">
            ShopSense AI
        </h1>
        <p style="color: #94A3B8; font-size: 1.15rem; max-width: 900px; margin: 0 0 10px 0;">
            E-Commerce Customer Behavior Mining & Personalized Product Recommendation System
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# Highlights / Quick KPI cards
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Valid Transactions</div>
            <div class="metric-value">{report['valid_purchases_count']:,}</div>
            <div class="metric-sub">Cleaned Purchase Records</div>
        </div>
        """,
        unsafe_allow_html=True
    )
with col2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Audited Customers</div>
            <div class="metric-value">{report['unique_customers_count']:,}</div>
            <div class="metric-sub">Verified Customer Accounts</div>
        </div>
        """,
        unsafe_allow_html=True
    )
with col3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Active Products</div>
            <div class="metric-value">{report['unique_products_count']:,}</div>
            <div class="metric-sub">Distinct Catalog SKUs</div>
        </div>
        """,
        unsafe_allow_html=True
    )
with col4:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Net Sales Revenue</div>
            <div class="metric-value" style="color: #0EA5E9;">£{report['total_valid_revenue']:,.2f}</div>
            <div class="metric-sub">Documented Revenue Policy</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("<br>", unsafe_allow_html=True)

# Overview sections
left_col, right_col = st.columns([1.6, 1.0])

with left_col:
    st.subheader("System Architecture & Core Algorithms")
    st.markdown(
        """
        ShopSense AI demonstrates a complete, mathematically rigorous data mining pipeline
        built for real-world e-commerce transaction data:

        1. **Data Preprocessing & Auditing**:
           Deterministic pipeline isolating returns, cancellation invoices (`C` prefixes), zero/negative quantities, and non-positive prices with full audit accountability.
        2. **Customer Segmentation (RFM + K-Means)**:
           Engineers customer-level Recency, Frequency, and Monetary features, examines skewness, applies log1p stabilization, scales features, and evaluates cluster quality using Inertia (Elbow method) and Silhouette scores.
        3. **Market Basket Analysis (Apriori & FP-Growth)**:
           Discovers frequent product co-occurrences using Boolean invoice matrices, computes Support, Confidence, and Lift, and benchmarks execution speeds between Apriori and FP-Growth.
        4. **Hybrid Recommendation Engine**:
           Combines Item-based Collaborative Filtering (Cosine Similarity over Customer-Item interaction vectors), Association-Rule triggers, and Popularity priors with deterministic scoring.
        5. **Chronological Holdout Evaluation**:
           Evaluates offline recommendation quality strictly avoiding temporal data leakage, calculating Precision@K, Recall@K, MAP@K, NDCG@K, and Catalog Coverage against a popularity baseline.
        """
    )

with right_col:
    st.subheader("Multipage Navigation")
    st.markdown(
        """
        Explore each analytical module via the left sidebar:
        
        - 📊 **Page 1: Executive Dashboard**  
          Sales KPIs, weekly revenue trends, top SKUs, and country distributions.
        - 👥 **Page 2: Customer Segmentation**  
          RFM feature distributions, Elbow/Silhouette curves, and interactive 2D/3D PCA cluster exploration.
        - 🛒 **Page 3: Market Basket Analysis**  
          Apriori mining, rule metrics, co-occurrence heatmaps, and network graphs.
        - 🎯 **Page 4: Personalized Recommendations**  
          Hybrid recommendation engine, interactive shopping catalog, simulated cart, and offline evaluation.
        - 🔍 **Page 5: Customer Explorer**  
          Individual customer drilldown: lifetime spending, timeline, top items, and tailored recommendations.
        - 📋 **Page 6: Data Quality and Reports**  
          Before-and-after preprocessing audit logs, algorithmic parameters, and downloadable analytical reports.
        """
    )

st.info("💡 **Local Dataset Setup**: Place the official UCI `Online Retail.xlsx` or `online_retail.csv` into `data/raw/` to automatically switch from Synthetic Demo mode to real UCI transaction mining.")
