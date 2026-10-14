"""
ShopSense AI - Page 4: Personalized Recommendations & Shopping Catalog
Demonstrates:
1. Multi-signal Hybrid Recommender (Item-CF + Association Rules + Popularity Prior)
2. Interactive Shopping Catalog & Simulated Cart with Frequently-Bought-Together Bundles
3. Leakage-safe Offline Chronological Holdout Evaluation Dashboard
"""

from __future__ import annotations
import streamlit as st
import pandas as pd
import numpy as np

from src.app_state import (
    render_sidebar,
    mine_association_rules_cached,
    get_fitted_recommender
)
from src.evaluation import evaluate_recommender_system
from src.visualization import plot_evaluation_comparison

st.set_page_config(page_title="Recommendations & Catalog — ShopSense AI", page_icon="🎯", layout="wide")

raw_df, valid_df, cust_df, returns_df, report, meta = render_sidebar()

st.title("🎯 Personalized Recommendations & Shopping Catalog")
st.markdown("Multi-signal hybrid recommendation engine combining collaborative filtering, mined association rules, and popularity priors.")

if valid_df.empty:
    st.warning("No transaction data available.")
    st.stop()

# Cache rules and recommender model
_, stock_map, _, _, rules_df, _ = mine_association_rules_cached(
    valid_df,
    min_support=float(st.session_state.get("min_support", 0.02)),
    min_confidence=float(st.session_state.get("min_confidence", 0.20)),
    min_lift=float(st.session_state.get("min_lift", 1.0))
)
rec_engine = get_fitted_recommender(valid_df, rules_df)

main_tab1, main_tab2, main_tab3 = st.tabs([
    "👤 Customer Recommendations",
    "🛒 Simulated Shopping Catalog",
    "📊 Offline Recommender Evaluation"
])

# =========================================================================
# TAB 1: CUSTOMER RECOMMENDATIONS
# =========================================================================
with main_tab1:
    st.subheader("1. Customer Profile & Recommendation Tuning")
    
    unique_custs = sorted([str(c) for c in cust_df["CustomerID"].dropna().unique()])
    col_u1, col_u2 = st.columns([2, 1])

    with col_u1:
        # Default or remembered customer
        current_cust = st.session_state.get("selected_customer")
        default_idx = unique_custs.index(current_cust) if current_cust in unique_custs else 0
        selected_cust = st.selectbox(
            "Select Customer ID",
            options=["[New / Guest Customer (Cold Start)]"] + unique_custs,
            index=default_idx + 1 if unique_custs else 0
        )
        if selected_cust != "[New / Guest Customer (Cold Start)]":
            st.session_state.selected_customer = selected_cust
        else:
            st.session_state.selected_customer = None

    with col_u2:
        if st.button("🎲 Pick Random Customer"):
            if unique_custs:
                st.session_state.selected_customer = str(np.random.choice(unique_custs))
                st.rerun()

    # Recommender Tuning Weights
    with st.expander("⚙️ Hybrid Signal Weights & Exclusions", expanded=False):
        w_col1, w_col2, w_col3, w_col4 = st.columns(4)
        with w_col1:
            w_cf = st.slider("Collaborative Filtering", 0.0, 1.0, 0.50, 0.05)
        with w_col2:
            w_ar = st.slider("Association Rules", 0.0, 1.0, 0.30, 0.05)
        with w_col3:
            w_pop = st.slider("Popularity Prior", 0.0, 1.0, 0.20, 0.05)
        with w_col4:
            exclude_bought = st.checkbox("Exclude Purchased Items", value=True)
            top_k_recs = st.slider("Top K", 5, 20, 10, 5)

    custom_weights = {"cf": w_cf, "ar": w_ar, "pop": w_pop}

    # Display customer purchase history if existing customer
    if st.session_state.get("selected_customer"):
        cid = st.session_state.selected_customer
        history_df = cust_df[cust_df["CustomerID"] == cid]
        
        hist_items = history_df.groupby(["StockCode", "Description"]).agg(
            Orders=("InvoiceNo", "nunique"),
            Units=("Quantity", "sum"),
            TotalSpent=("Revenue", "sum")
        ).reset_index().sort_values(by="TotalSpent", ascending=False)

        with st.expander(f"📜 Purchase History for Customer {cid} ({len(hist_items)} unique items bought)", expanded=False):
            st.dataframe(
                hist_items.style.format({"TotalSpent": "£{:,.2f}"}),
                use_container_width=True
            )

        # Generate recommendations
        recs_df = rec_engine.recommend(
            customer_id=cid,
            top_k=top_k_recs,
            exclude_previously_purchased=exclude_bought,
            weights=custom_weights
        )
    else:
        st.info("Showing popularity fallback recommendations for a new / cold-start customer without purchase history.")
        recs_df = rec_engine.recommend(
            customer_id=None,
            top_k=top_k_recs,
            exclude_previously_purchased=False,
            weights=custom_weights
        )

    st.subheader(f"Recommended Products (Top {len(recs_df)})")
    
    # Render attractive recommendation cards
    for idx, row in recs_df.iterrows():
        method_badge = (
            "badge-teal" if "Association" in row["PrimaryMethod"]
            else "badge-primary" if "Collaborative" in row["PrimaryMethod"]
            else "badge-primary"
        )
        st.markdown(
            f"""
            <div style="background: #1E293B; border: 1px solid #334155; border-radius: 8px; padding: 12px 18px; margin-bottom: 10px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <span style="font-weight: 700; color: #0EA5E9; font-size: 1.05rem;">#{row['Rank']} {row['Description']}</span>
                        <span style="color: #64748B; font-size: 0.8rem; margin-left: 8px;">(SKU: {row['StockCode']})</span>
                    </div>
                    <div>
                        <span class="{method_badge}">{row['PrimaryMethod']}</span>
                        <span style="color: #F8FAFC; font-weight: 700; margin-left: 12px; font-size: 1.1rem;">£{row['UnitPrice']:.2f}</span>
                    </div>
                </div>
                <div style="color: #94A3B8; font-size: 0.85rem; margin-top: 6px;">
                    💡 <i>{row['Explanation']}</i>
                </div>
                <div style="color: #64748B; font-size: 0.75rem; margin-top: 4px;">
                    Blended Hybrid Score: <b>{row['HybridScore']:.4f}</b> (CF: {row['CF_Score']:.2f} | Rule: {row['Rule_Score']:.2f} | Pop: {row['Pop_Score']:.2f})
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

# =========================================================================
# TAB 2: SIMULATED SHOPPING CATALOG
# =========================================================================
with main_tab2:
    st.subheader("🛍️ Interactive Catalog & Simulated Shopping Cart")
    st.caption("Explore items, add them to your simulated cart, and watch mined association rules generate dynamic bundles.")

    cart_col1, cart_col2 = st.columns([2, 1])

    with cart_col2:
        st.markdown("### 🛒 Simulated Cart")
        if "cart" not in st.session_state:
            st.session_state.cart = {}
        cart = st.session_state.cart
        
        if not cart:
            st.info("Your cart is currently empty. Add products from the catalog below!")
        else:
            cart_total = 0.0
            for code, qty in list(cart.items()):
                meta_item = rec_engine.product_catalog.get(code, {})
                desc = meta_item.get("Description", code)
                price = meta_item.get("UnitPrice", 0.0)
                subtotal = price * qty
                cart_total += subtotal
                
                c_item1, c_item2 = st.columns([3, 1])
                c_item1.write(f"**{desc}** ({qty}x £{price:.2f})")
                if c_item2.button("❌", key=f"remove_{code}"):
                    del st.session_state.cart[code]
                    st.rerun()

            st.markdown(f"#### Total Estimated: **£{cart_total:,.2f}**")
            if st.button("🗑️ Clear Entire Cart"):
                st.session_state.cart = {}
                st.rerun()

        # Dynamic Frequently-Bought-Together Cross-Sell
        if cart and not rules_df.empty:
            st.markdown("---")
            st.markdown("#### ⚡ Frequently Bought Together")
            cart_codes = list(cart.keys())
            
            # Find rules where antecedent is in cart
            bundle_suggestions = []
            for c_code in cart_codes:
                if c_code in rec_engine.rules_map:
                    for rule in rec_engine.rules_map[c_code]:
                        consequent = rule["consequent"]
                        if consequent not in cart and consequent not in [b["StockCode"] for b in bundle_suggestions]:
                            con_meta = rec_engine.product_catalog.get(consequent, {})
                            bundle_suggestions.append({
                                "StockCode": consequent,
                                "Description": con_meta.get("Description", consequent),
                                "UnitPrice": con_meta.get("UnitPrice", 0.0),
                                "Confidence": rule["confidence"],
                                "Lift": rule["lift"],
                                "Trigger": c_code
                            })

            if bundle_suggestions:
                for b in bundle_suggestions[:3]:
                    st.markdown(
                        f"""
                        <div style="background: rgba(20, 184, 166, 0.1); border: 1px dashed #14B8A6; border-radius: 6px; padding: 8px; margin-bottom: 6px;">
                            <b style="color: #2DD4BF;">{b['Description']}</b> (£{b['UnitPrice']:.2f})<br>
                            <span style="font-size: 0.75rem; color: #94A3B8;">Confidence: {b['Confidence']*100:.0f}% | Lift: {b['Lift']:.1f}x</span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    if st.button(f"Add to Cart (+£{b['UnitPrice']:.2f})", key=f"bundle_add_{b['StockCode']}"):
                        st.session_state.cart[b['StockCode']] = st.session_state.cart.get(b['StockCode'], 0) + 1
                        st.rerun()
            else:
                st.caption("No direct association rules triggered for the items currently in cart.")

    with cart_col1:
        st.markdown("### Browse Product Catalog")
        cat_search = st.text_input("Search Catalog by Product Name or SKU", placeholder="e.g. CAKE, T-LIGHT, LUNCH BAG")
        
        all_catalog_df = pd.DataFrame([
            {
                "StockCode": k,
                "Description": v.get("Description", "UNKNOWN"),
                "UnitPrice": v.get("UnitPrice", 0.0),
                "TotalPurchases": v.get("TotalPurchases", 0)
            }
            for k, v in rec_engine.product_catalog.items()
        ]).sort_values(by="TotalPurchases", ascending=False)

        if cat_search:
            q = cat_search.strip().upper()
            all_catalog_df = all_catalog_df[
                all_catalog_df["Description"].str.upper().str.contains(q) |
                all_catalog_df["StockCode"].str.upper().str.contains(q)
            ]

        # Display catalog items with add buttons
        for _, prod in all_catalog_df.head(20).iterrows():
            p_code = prod["StockCode"]
            pcol_a, pcol_b = st.columns([3, 1])
            with pcol_a:
                st.markdown(f"**{prod['Description']}** (SKU: `{p_code}`)")
                st.caption(f"Historical Price: £{prod['UnitPrice']:.2f} | Purchased {prod['TotalPurchases']} times")
            with pcol_b:
                if st.button("➕ Add to Cart", key=f"cat_add_{p_code}"):
                    st.session_state.cart[p_code] = st.session_state.cart.get(p_code, 0) + 1
                    st.rerun()
            st.markdown("<hr style='margin: 4px 0; border-color: #334155;'>", unsafe_allow_html=True)

# =========================================================================
# TAB 3: OFFLINE EVALUATION
# =========================================================================
with main_tab3:
    st.subheader("📊 Offline Chronological Holdout Evaluation")
    st.markdown(
        """
        To guarantee academic validity and avoid future-data leakage, the dataset is split strictly by timestamp:
        the models are trained on earlier transactions and tested against unseen future transactions.
        """
    )

    if st.button("🚀 Run Chronological Holdout Evaluation Benchmark"):
        with st.spinner("Executing chronological split & evaluating candidate models..."):
            eval_df, eval_meta = evaluate_recommender_system(
                cust_df,
                k_values=(5, 10),
                train_ratio=0.80,
                max_eval_users=150
            )

            if eval_df.empty:
                st.error(eval_meta.get("error", "Evaluation failed to run."))
            else:
                st.success(f"Evaluation finished across {eval_meta['evaluated_test_cohort_size']} active test users (Cutoff date: {eval_meta['split_date']})")
                
                # Format evaluation table
                st.dataframe(
                    eval_df.style.highlight_max(
                        subset=["Precision@5", "Precision@10", "Recall@5", "Recall@10", "MAP@10", "NDCG@10", "CatalogCoveragePct"],
                        color="#065F46"
                    ),
                    use_container_width=True
                )

                # Plot comparative bar charts
                bchart1, bchart2 = st.columns(2)
                with bchart1:
                    fig_p10 = plot_evaluation_comparison(eval_df, metric="Precision@10")
                    st.plotly_chart(fig_p10, use_container_width=True)
                with bchart2:
                    fig_ndcg = plot_evaluation_comparison(eval_df, metric="NDCG@10")
                    st.plotly_chart(fig_ndcg, use_container_width=True)

                st.markdown(
                    """
                    <div style="background: rgba(30, 41, 59, 0.7); border-left: 4px solid #14B8A6; padding: 10px 14px; font-size: 0.8rem; color: #94A3B8;">
                        <b>Evaluation Protocol Summary:</b>
                        Precision@K measures recommendation accuracy; Recall@K measures proportion of future basket retrieved; NDCG@K measures ranking quality; and Catalog Coverage % measures variety across the SKU universe.
                    </div>
                    """,
                    unsafe_allow_html=True
                )
    else:
        st.info("Click the button above to run the live chronological train/test benchmark on the currently active dataset.")
