"""
ShopSense AI - Page 6: Data Quality Audit & Analytical Reports
Comprehensive before-and-after data hygiene audit, returns isolation breakdown,
algorithm hyperparameters summary, and downloadable analytical report exports.
"""

from __future__ import annotations
import datetime
import streamlit as st
import pandas as pd

from src.app_state import (
    render_sidebar,
    compute_rfm_and_clustering_cached,
    mine_association_rules_cached
)

st.set_page_config(page_title="Data Quality & Reports — ShopSense AI", page_icon="📋", layout="wide")

raw_df, valid_df, cust_df, returns_df, report, meta = render_sidebar()

st.title("📋 Data Quality Audit & Analytical Reports")
st.markdown("Audit trails, record exclusions breakdown, algorithmic configuration records, and analytical report downloads.")

# Section 1: Preprocessing Audit Trail
st.subheader("1. Before-and-After Preprocessing Audit Trail")

audit_data = [
    {"Stage / Metric": "Raw Input Records", "Count / Value": f"{report['raw_rows_count']:,}", "Audit Policy": "Initial raw rows ingested from file source"},
    {"Stage / Metric": "Duplicate Rows Removed", "Count / Value": f"{report['duplicate_rows_count']:,}", "Audit Policy": "Exact duplicates across InvoiceNo, StockCode, Qty, Date, Price"},
    {"Stage / Metric": "Cancellations / Returns Isolated", "Count / Value": f"{report['cancellations_count']:,}", "Audit Policy": "InvoiceNo starting with 'C' or Quantity < 0 (isolated from purchases)"},
    {"Stage / Metric": "Invalid / Non-Positive Prices", "Count / Value": f"{report['invalid_price_count']:,}", "Audit Policy": "UnitPrice <= 0 or NaN excluded from purchase calculations"},
    {"Stage / Metric": "Zero Quantity Lines", "Count / Value": f"{report['zero_qty_count']:,}", "Audit Policy": "Quantity <= 0 adjustments excluded"},
    {"Stage / Metric": "Guest Checkouts (Missing CustomerID)", "Count / Value": f"{report['guest_purchases_count']:,}", "Audit Policy": "Retained for aggregate market basket analysis; excluded from RFM"},
    {"Stage / Metric": "Cleaned Valid Purchases", "Count / Value": f"{report['valid_purchases_count']:,}", "Audit Policy": "Admitted positive purchases under documented revenue policy"},
    {"Stage / Metric": "Customer-Attributed Purchases", "Count / Value": f"{report['customer_eligible_purchases_count']:,}", "Audit Policy": "Used for RFM customer segmentation and collaborative filtering"},
    {"Stage / Metric": "Audited Customer Count", "Count / Value": f"{report['unique_customers_count']:,}", "Audit Policy": "Unique identified customer accounts"},
    {"Stage / Metric": "Active Product SKUs", "Count / Value": f"{report['unique_products_count']:,}", "Audit Policy": "Distinct valid StockCodes in catalog"},
    {"Stage / Metric": "Total Net Revenue", "Count / Value": f"£{report['total_valid_revenue']:,.2f}", "Audit Policy": "Calculated as sum(Quantity * UnitPrice)"},
    {"Stage / Metric": "Valid Line Retention Rate", "Count / Value": f"{report['retention_rate_pct']:.2f}%", "Audit Policy": "Valid purchase lines / Raw rows"},
]

st.dataframe(pd.DataFrame(audit_data), use_container_width=True)

st.markdown("---")

# Section 2: Returns & Cancellations Sample
st.subheader(f"2. Returns & Cancellations Analysis ({len(returns_df):,} records isolated)")
st.caption("These records are quarantined to prevent inflating or biasing positive purchase frequencies.")

if not returns_df.empty:
    st.dataframe(
        returns_df[["InvoiceNo", "InvoiceDate", "StockCode", "Description", "Quantity", "UnitPrice", "ReturnAmount", "CustomerID", "Country"]].head(25),
        use_container_width=True
    )
else:
    st.info("No returns or cancellations detected in the current dataset.")

st.markdown("---")

# Section 3: Algorithmic Settings Audit
st.subheader("3. Mining Algorithm Configuration Record")

k_val = int(st.session_state.get("k_clusters", 4))
min_sup = float(st.session_state.get("min_support", 0.02))
min_conf = float(st.session_state.get("min_confidence", 0.20))
min_lift = float(st.session_state.get("min_lift", 1.0))

algo_settings = [
    {"Algorithm": "Customer Segmentation", "Technique": "K-Means++ with RFM", "Hyperparameters": f"K={k_val}, n_init=10, max_iter=300, seed=42", "Transformations": "log1p(x) on R, F, M followed by StandardScaler (z-score)"},
    {"Algorithm": "Market Basket Analysis", "Technique": "Apriori / FP-Growth", "Hyperparameters": f"Min Support={min_sup}, Max Itemset Length=3", "Constraints": "One boolean entry per invoice; top 250 frequent SKUs"},
    {"Algorithm": "Association Rules", "Technique": "Confidence & Lift", "Hyperparameters": f"Min Confidence={min_conf}, Min Lift={min_lift}", "Explanations": "Empirical conditional probabilities and baseline multipliers"},
    {"Algorithm": "Recommender System", "Technique": "Hybrid (CF + AR + Popularity)", "Hyperparameters": "Cosine similarity, confidence-weighted rule matching, normalized popularity", "Candidate Ranking": "Blended weighted score with past purchase exclusion"},
    {"Algorithm": "Recommender Evaluation", "Technique": "Chronological Holdout (80/20)", "Hyperparameters": "Split by timestamp; models trained on train period only", "Metrics": "Precision@K, Recall@K, MAP@K, NDCG@K, Catalog Coverage %"},
]
st.dataframe(pd.DataFrame(algo_settings), use_container_width=True)

st.markdown("---")

# Section 4: Report Generation & Exports
st.subheader("4. Analytical Report & CSV Data Exports")

c1, c2, c3 = st.columns(3)
with c1:
    valid_csv = valid_df.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Export Cleaned Purchases (CSV)", data=valid_csv, file_name="shopsense_clean_purchases.csv", mime="text/csv")

with c2:
    rfm_df, _, _, segmented_rfm, profile_df, _ = compute_rfm_and_clustering_cached(cust_df, k=k_val)
    rfm_csv = segmented_rfm.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Export Customer Segments (CSV)", data=rfm_csv, file_name="shopsense_customer_segments.csv", mime="text/csv")

with c3:
    _, _, _, _, rules_df, _ = mine_association_rules_cached(valid_df, min_support=min_sup, min_confidence=min_conf, min_lift=min_lift)
    rules_csv = rules_df.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Export Association Rules (CSV)", data=rules_csv, file_name="shopsense_association_rules.csv", mime="text/csv")

# Dynamic Analytical Report Generator
report_text = f"""# ShopSense AI — E-Commerce Customer Behavior Mining Report
Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Dataset Source: {meta.get('file_name', 'Unknown')} (Mode: {'Synthetic Demo' if meta.get('is_demo') else 'Real UCI Dataset'})

## 1. Executive Summary & Quality Audit
- Total Raw Transactions Ingested: {report['raw_rows_count']:,}
- Duplicate Rows Deduplicated: {report['duplicate_rows_count']:,}
- Order Cancellations & Returns Quarantined: {report['cancellations_count']:,}
- Non-Positive Prices & Zero-Quantity Lines Excluded: {report['invalid_price_count'] + report['zero_qty_count']:,}
- Valid Positive Purchase Lines Admitted: {report['valid_purchases_count']:,}
- Active Audited Customers: {report['unique_customers_count']:,}
- Unique Product SKUs: {report['unique_products_count']:,}
- Net Audited Sales Revenue: £{report['total_valid_revenue']:,.2f}
- Purchase Line Retention Rate: {report['retention_rate_pct']:.2f}%

## 2. Customer Segmentation Analysis (RFM + K-Means)
- Cluster Count (K): {k_val}
- Discovered Segments Summary:
{profile_df.to_string(index=False)}

## 3. Market Basket Analysis (Association Rules)
- Total Invoices Analyzed: {report['unique_invoices_count']:,}
- Minimum Support Threshold: {min_sup}
- Minimum Confidence Threshold: {min_conf}
- Minimum Lift Threshold: {min_lift}
- Total Discovered Rules: {len(rules_df):,}

Strongest Discovered Rules by Lift:
{rules_df[['rule_repr', 'support', 'confidence', 'lift', 'interpretation']].head(10).to_string(index=False) if not rules_df.empty else 'No rules generated with current parameters.'}

## 4. Methodological Compliance & Governance
- All models operate strictly on actual loaded transaction data without synthetic metric fabrication.
- Chronological train/test split guarantees no temporal data leakage.
- Cancellations and returns are isolated from purchase models.
"""

st.markdown("#### Download Comprehensive Analytical Summary Report (Markdown)")
st.download_button(
    "📥 Download Analytical Summary Report (.md)",
    data=report_text.encode("utf-8"),
    file_name="shopsense_analytical_summary_report.md",
    mime="text/markdown"
)

with st.expander("👁️ Preview Generated Report Content", expanded=False):
    st.markdown(report_text)
