"""
ShopSense AI - Page 5: Customer Explorer
Individual customer 360-degree analytics: RFM scores, behavioral cohort,
lifetime spending timeline, favorite SKUs, and tailored algorithmic recommendations.
"""

from __future__ import annotations
import streamlit as st
import pandas as pd
import plotly.express as px

from src.app_state import (
    render_sidebar,
    compute_rfm_and_clustering_cached,
    mine_association_rules_cached,
    get_fitted_recommender
)
from src.visualization import apply_custom_theme

st.set_page_config(page_title="Customer Explorer — ShopSense AI", page_icon="🔍", layout="wide")

raw_df, valid_df, cust_df, returns_df, report, meta = render_sidebar()

st.title("🔍 Customer Explorer")
st.markdown("Detailed customer 360° behavioral profile, purchase history timeline, and tailored product recommendations.")

if cust_df.empty:
    st.warning("No customer data available.")
    st.stop()

# RFM & Segmentation data
rfm_df, _, _, segmented_rfm, _, _ = compute_rfm_and_clustering_cached(
    cust_df, k=int(st.session_state.get("k_clusters", 4))
)

# Customer selection
all_cust_ids = sorted(segmented_rfm["CustomerID"].unique().tolist())
current_selected = st.session_state.get("selected_customer")
default_idx = all_cust_ids.index(current_selected) if current_selected in all_cust_ids else 0

sel_col1, sel_col2 = st.columns([2, 1])
with sel_col1:
    chosen_cust = st.selectbox("Select Customer to Inspect", all_cust_ids, index=default_idx)
    st.session_state.selected_customer = chosen_cust

with sel_col2:
    st.write("")
    st.write("")
    if st.button("🎲 Random Customer"):
        import numpy as np
        st.session_state.selected_customer = str(np.random.choice(all_cust_ids))
        st.rerun()

# Extract customer RFM profile
cust_profile = segmented_rfm[segmented_rfm["CustomerID"] == chosen_cust].iloc[0]
cust_tx = cust_df[cust_df["CustomerID"] == chosen_cust].sort_values(by="InvoiceDate", ascending=False)

# Profile Cards Header
st.subheader(f"Customer Profile: {chosen_cust}")
p1, p2, p3, p4, p5 = st.columns(5)
p1.metric("Segment", str(cust_profile["Segment"]))
p2.metric("Recency", f"{cust_profile['Recency']:.0f} days")
p3.metric("Frequency", f"{cust_profile['Frequency']:,} orders")
p4.metric("Monetary", f"£{cust_profile['Monetary']:,.2f}")
p5.metric("Avg Order Value", f"£{cust_profile['AvgOrderValue']:,.2f}")

st.markdown("---")

c_tab1, c_tab2, c_tab3 = st.tabs([
    "📜 Purchase History & Timeline",
    "⭐ Top Purchased Products",
    "🎯 Tailored Recommendations & Mined Rules"
])

with c_tab1:
    st.subheader("Purchase Timeline")
    # Timeline plot
    timeline_df = cust_tx.groupby("InvoiceDate")["Revenue"].sum().reset_index()
    fig_time = px.scatter(
        timeline_df,
        x="InvoiceDate",
        y="Revenue",
        size="Revenue",
        title=f"Order Spending Timeline for Customer {chosen_cust}",
        color_discrete_sequence=["#0EA5E9"]
    )
    st.plotly_chart(apply_custom_theme(fig_time), use_container_width=True)

    st.subheader(f"All Valid Transaction Lines ({len(cust_tx)} items)")
    st.dataframe(
        cust_tx[["InvoiceNo", "InvoiceDate", "StockCode", "Description", "Quantity", "UnitPrice", "Revenue", "Country"]].head(100),
        use_container_width=True
    )

with c_tab2:
    st.subheader("Customer's Favorite Products")
    fav_df = cust_tx.groupby(["StockCode", "Description"]).agg(
        OrdersCount=("InvoiceNo", "nunique"),
        TotalQuantity=("Quantity", "sum"),
        TotalSpent=("Revenue", "sum")
    ).reset_index().sort_values(by="TotalSpent", ascending=False)

    st.dataframe(
        fav_df.style.format({"TotalSpent": "£{:,.2f}"}),
        use_container_width=True
    )

with c_tab3:
    st.subheader("Personalized Recommendations for this Customer")
    _, stock_map, _, _, rules_df, _ = mine_association_rules_cached(
        valid_df,
        min_support=float(st.session_state.get("min_support", 0.02)),
        min_confidence=float(st.session_state.get("min_confidence", 0.20)),
        min_lift=float(st.session_state.get("min_lift", 1.0))
    )
    rec_engine = get_fitted_recommender(valid_df, rules_df)

    recs = rec_engine.recommend(
        customer_id=chosen_cust,
        top_k=8,
        exclude_previously_purchased=True
    )

    if not recs.empty:
        st.dataframe(
            recs[["Rank", "StockCode", "Description", "UnitPrice", "HybridScore", "PrimaryMethod", "Explanation"]],
            use_container_width=True
        )
    else:
        st.info("No personalized recommendations found for this customer.")

    # Matching association rules
    cust_purchased_skus = set(cust_tx["StockCode"].unique())
    matching_rules = []
    if not rules_df.empty:
        for _, r in rules_df.iterrows():
            ants = r["antecedents"]
            if any(a in cust_purchased_skus for a in ants):
                matching_rules.append(r)

    if matching_rules:
        st.subheader("Discovered Association Rules Applicable to this Customer's History")
        mrules_df = pd.DataFrame(matching_rules)
        st.dataframe(
            mrules_df[["rule_repr", "support", "confidence", "lift", "interpretation"]].head(15),
            use_container_width=True
        )
