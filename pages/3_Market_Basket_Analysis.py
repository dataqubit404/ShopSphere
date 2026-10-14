"""
ShopSense AI - Page 3: Market Basket Analysis & Association Mining
Executes Apriori & FP-Growth itemset mining, computes Support, Confidence, Lift,
visualizes product affinity networks, and exports association rules.
"""

from __future__ import annotations
import streamlit as st
import pandas as pd

from src.app_state import render_sidebar, mine_association_rules_cached
from src.association_mining import benchmark_apriori_vs_fpgrowth, compute_cooccurrence_matrix
from src.visualization import (
    plot_rules_scatter,
    plot_cooccurrence_heatmap,
    plot_rules_network_graph
)

st.set_page_config(page_title="Market Basket Analysis — ShopSense AI", page_icon="🛒", layout="wide")

raw_df, valid_df, cust_df, returns_df, report, meta = render_sidebar()

st.title("🛒 Market Basket Analysis (Apriori & Association Rules)")
st.markdown("Discovering product affinity bundles and co-occurrence patterns from transaction baskets.")

if valid_df.empty:
    st.warning("No valid transactions available for market basket mining.")
    st.stop()

# Educational Formula Banner
with st.expander("📖 Mathematical Definitions & Metric Formulas", expanded=False):
    st.markdown(
        r"""
        - **Support** $P(A \cap B)$: The proportion of total transactions containing both $A$ and $B$.
          $$\text{Support}(A \rightarrow B) = \frac{\sigma(A \cup B)}{N}$$
        - **Confidence** $P(B \mid A)$: The conditional probability that a basket contains $B$ given that it contains $A$.
          $$\text{Confidence}(A \rightarrow B) = \frac{\text{Support}(A \rightarrow B)}{\text{Support}(A)}$$
        - **Lift**: Measures how much more likely item $B$ is purchased when item $A$ is purchased, compared to $B$'s baseline occurrence rate.
          $$\text{Lift}(A \rightarrow B) = \frac{\text{Confidence}(A \rightarrow B)}{\text{Support}(B)} = \frac{P(A \cap B)}{P(A) \cdot P(B)}$$
          - **Lift > 1.0**: Positive association (co-occurrence greater than expected by chance).
          - **Lift ≈ 1.0**: Independence (purchases are unrelated).
          - **Lift < 1.0**: Negative association (substitute items or mutual exclusion).
        """
    )

# Hyperparameter Controls
st.subheader("1. Mining Parameters")
col1, col2, col3, col4 = st.columns([1, 1, 1, 1])

with col1:
    min_sup = st.slider(
        "Min Support",
        min_value=0.005,
        max_value=0.10,
        value=float(st.session_state.get("min_support", 0.02)),
        step=0.005,
        format="%.3f"
    )
    st.session_state.min_support = min_sup

with col2:
    min_conf = st.slider(
        "Min Confidence",
        min_value=0.10,
        max_value=0.90,
        value=float(st.session_state.get("min_confidence", 0.20)),
        step=0.05
    )
    st.session_state.min_confidence = min_conf

with col3:
    min_lift = st.slider(
        "Min Lift",
        min_value=1.0,
        max_value=10.0,
        value=float(st.session_state.get("min_lift", 1.0)),
        step=0.5
    )
    st.session_state.min_lift = min_lift

with col4:
    algo_choice = st.selectbox("Frequent Itemset Algorithm", ["Apriori", "FP-Growth"], index=0)

# Mine frequent itemsets and rules
basket_df, stock_map, basket_meta, itemsets_df, rules_df, elapsed_time = mine_association_rules_cached(
    valid_df,
    min_support=min_sup,
    min_confidence=min_conf,
    min_lift=min_lift,
    algorithm=algo_choice.lower(),
    top_n_products=250
)

# Mining Summary Cards
m1, m2, m3, m4 = st.columns(4)
m1.metric("Analyzed Invoices", f"{basket_meta['total_invoices_evaluated']:,}")
m2.metric("Eligible Catalog SKUs", f"{basket_meta['eligible_products_count']:,}")
m3.metric("Frequent Itemsets", f"{len(itemsets_df):,}")
m4.metric("Discovered Rules", f"{len(rules_df):,}")

st.caption(f"⏱️ Mining completed in **{elapsed_time:.3f} seconds** using **{algo_choice}** (Basket Matrix Sparsity: {basket_meta['matrix_sparsity_pct']}%).")

# Optional Algorithmic Benchmark comparison
with st.expander("⚡ Benchmark: Apriori vs. FP-Growth Runtime Comparison", expanded=False):
    if st.button("Run Algorithmic Benchmark on Current Baskets"):
        with st.spinner("Benchmarking Apriori vs FP-Growth..."):
            bench = benchmark_apriori_vs_fpgrowth(basket_df, min_support=min_sup)
            bcol1, bcol2, bcol3 = st.columns(3)
            bcol1.metric("Apriori Runtime", f"{bench['apriori_time_sec']:.4f} s")
            bcol2.metric("FP-Growth Runtime", f"{bench['fpgrowth_time_sec']:.4f} s")
            bcol3.metric("Speedup Factor", f"{bench['speedup_factor']:.1f}x")
            st.success(f"Both algorithms produced identical itemset counts: {bench['apriori_itemsets_count']} itemsets.")

st.markdown("---")

# Rules Table & Search
st.subheader("2. Discovered Association Rules")

if rules_df.empty:
    st.warning("No association rules found meeting the specified Support, Confidence, and Lift thresholds. Try lowering the thresholds.")
else:
    # Search filter
    search_query = st.text_input("🔍 Search Rules by Product Name", placeholder="e.g. TEACUP, JUMBO BAG, HEART")
    
    display_rules = rules_df.copy()
    if search_query:
        q = search_query.strip().upper()
        display_rules = display_rules[
            display_rules["antecedent_desc"].str.upper().str.contains(q) |
            display_rules["consequent_desc"].str.upper().str.contains(q)
        ]

    st.dataframe(
        display_rules[[
            "rule_repr", "support", "confidence", "lift", "leverage", "conviction", "interpretation"
        ]].head(50),
        use_container_width=True
    )

    # Download Rules CSV
    rules_csv = rules_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download Association Rules CSV",
        data=rules_csv,
        file_name="shopsense_association_rules.csv",
        mime="text/csv"
    )

st.markdown("---")

# Visualizations
st.subheader("3. Association Visualizations")
tab1, tab2, tab3 = st.tabs(["Affinity Network Graph", "Support vs. Confidence Scatter", "Product Co-Occurrence Heatmap"])

with tab1:
    fig_net = plot_rules_network_graph(rules_df, max_rules=30)
    st.plotly_chart(fig_net, use_container_width=True)

with tab2:
    fig_scatter = plot_rules_scatter(rules_df)
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab3:
    cooc_sub, jaccard_sub = compute_cooccurrence_matrix(basket_df, top_k=15, stockcode_map=stock_map)
    heat_choice = st.radio("Heatmap Metric", ["Jaccard Similarity", "Raw Co-Occurrence Count"], horizontal=True)
    if heat_choice == "Jaccard Similarity":
        fig_cooc = plot_cooccurrence_heatmap(jaccard_sub, is_jaccard=True)
    else:
        fig_cooc = plot_cooccurrence_heatmap(cooc_sub, is_jaccard=False)
    st.plotly_chart(fig_cooc, use_container_width=True)
