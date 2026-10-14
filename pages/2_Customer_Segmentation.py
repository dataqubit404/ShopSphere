"""
ShopSense AI - Page 2: Customer Segmentation
Executes RFM calculation, feature transformation, K-Means clustering optimization,
and interactive 2D/3D visual cluster exploration.
"""

from __future__ import annotations
import streamlit as st
import pandas as pd
import numpy as np

from src.app_state import render_sidebar, compute_rfm_and_clustering_cached
from src.visualization import (
    plot_elbow_and_silhouette,
    plot_clusters_scatter_2d,
    plot_clusters_scatter_3d,
    plot_cluster_profiles_heatmap
)

st.set_page_config(page_title="Customer Segmentation — ShopSense AI", page_icon="👥", layout="wide")

raw_df, valid_df, cust_df, returns_df, report, meta = render_sidebar()

st.title("👥 Customer Segmentation (RFM + K-Means)")
st.markdown("Unsupervised segmentation discovering behavioral customer cohorts using Recency, Frequency, and Monetary spending.")

if cust_df.empty:
    st.warning("No customer-attributed purchases available for RFM clustering.")
    st.stop()

# Interactive Clustering Controls
st.subheader("1. Clustering Hyperparameters & Optimization")
ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1, 1, 1.5])

with ctrl_col1:
    k_selected = st.slider("Number of Clusters (K)", min_value=2, max_value=8, value=st.session_state.get("k_clusters", 4))
    st.session_state.k_clusters = k_selected

with ctrl_col2:
    random_seed = st.number_input("Random Seed (Reproducibility)", value=42, step=1)

with ctrl_col3:
    st.markdown(
        """
        <div style="font-size: 0.8rem; color: #94A3B8; padding-top: 10px;">
            <b>Feature Pipeline:</b> Raw RFM ➔ log1p(x) Transformation ➔ StandardScaler (z-score) ➔ K-Means++ Initialization
        </div>
        """,
        unsafe_allow_html=True
    )

# Compute clustering
rfm_df, scaled_feats, eval_results, segmented_rfm, profile_df, cluster_meta = compute_rfm_and_clustering_cached(
    cust_df, k=k_selected, seed=random_seed
)

# Render Optimization Curve (Elbow + Silhouette)
fig_eval = plot_elbow_and_silhouette(eval_results)
st.plotly_chart(fig_eval, use_container_width=True)

st.info(
    f"🧠 **Model Evaluation Insight**: Optimal K by highest Silhouette Score is **K = {eval_results.get('optimal_k', 4)}** "
    f"(Silhouette = {eval_results.get('silhouette_scores', [0])[eval_results.get('k_values', [0]).index(eval_results.get('optimal_k', 4))] if eval_results.get('k_values') and eval_results.get('optimal_k') in eval_results['k_values'] else 'N/A'}). "
    f"Currently selected: **K = {k_selected}** with Inertia = {cluster_meta['inertia']} and Silhouette = {cluster_meta['silhouette_score']}."
)

st.markdown("---")

# Discovered Cluster Profiles
st.subheader(f"2. Discovered Customer Segments (K = {k_selected})")
st.markdown("Segment titles are dynamically assigned based on measured centroid characteristics:")

st.dataframe(
    profile_df.style.format({
        "CustomerCount": "{:,}",
        "PctOfCustomers": "{:.1f}%",
        "TotalSpend": "£{:,.2f}",
        "PctOfTotalRevenue": "{:.1f}%",
        "AvgRecencyDays": "{:.1f} d",
        "AvgFrequency": "{:.1f} orders",
        "AvgMonetary": "£{:,.2f}",
        "AvgOrderValue": "£{:,.2f}",
        "AvgUniqueProducts": "{:.1f} items"
    }),
    use_container_width=True
)

st.markdown("---")

# Visual Cluster Spaces
st.subheader("3. Cluster Visualizations")
vis_tab1, vis_tab2, vis_tab3 = st.tabs(["2D PCA Projection", "3D PCA Projection", "Behavioral Heatmap"])

with vis_tab1:
    fig_2d = plot_clusters_scatter_2d(segmented_rfm)
    st.plotly_chart(fig_2d, use_container_width=True)

with vis_tab2:
    fig_3d = plot_clusters_scatter_3d(segmented_rfm)
    st.plotly_chart(fig_3d, use_container_width=True)

with vis_tab3:
    fig_heat = plot_cluster_profiles_heatmap(profile_df)
    st.plotly_chart(fig_heat, use_container_width=True)

st.markdown("---")

# Customer Explorer Table & CSV Export
st.subheader("4. Customer Segment Lookup & Export")
tcol1, tcol2 = st.columns([2, 1])

with tcol1:
    search_cust = st.text_input("Search Customer ID", placeholder="e.g. 17850")
with tcol2:
    segment_filter = st.selectbox("Filter by Segment", ["All Segments"] + list(profile_df["Segment"].unique()))

display_customers = segmented_rfm.copy()
if search_cust:
    display_customers = display_customers[display_customers["CustomerID"].astype(str).str.contains(search_cust.strip())]
if segment_filter != "All Segments":
    display_customers = display_customers[display_customers["Segment"] == segment_filter]

st.dataframe(
    display_customers[["CustomerID", "Segment", "Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts", "TenureDays"]].head(100),
    use_container_width=True
)

# Download CSV button
csv_data = segmented_rfm.to_csv(index=False).encode("utf-8")
st.download_button(
    label="📥 Download Customer Segmentation CSV",
    data=csv_data,
    file_name=f"shopsense_customer_segments_k{k_selected}.csv",
    mime="text/csv"
)

st.markdown(
    """
    <div style="background: rgba(30, 41, 59, 0.7); border-left: 4px solid #0EA5E9; padding: 12px 16px; margin-top: 15px; border-radius: 4px; font-size: 0.82rem; color: #94A3B8;">
        <b>Academic Note on K-Means Clustering:</b> K-Means does not discover an immutable ground-truth reality; rather, it partitions the continuous RFM representation space into Voronoi cells that minimize within-cluster inertia. Dynamic segment names are behavioral interpretations based on measured centroid coordinates.
    </div>
    """,
    unsafe_allow_html=True
)
