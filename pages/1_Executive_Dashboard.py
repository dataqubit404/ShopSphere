"""
ShopSense AI - Page 1: Executive Dashboard
Presents high-level business metrics, sales trends, product rankings, and geographic breakdowns.
"""

from __future__ import annotations
import streamlit as st
import pandas as pd

from src.app_state import render_sidebar
from src.visualization import plot_sales_trend, plot_top_products, plot_country_distribution

st.set_page_config(page_title="Executive Dashboard — ShopSense AI", page_icon="📊", layout="wide")

raw_df, valid_df, cust_df, returns_df, report, meta = render_sidebar()

st.title("📊 Executive Dashboard")
st.markdown("High-level overview of transaction volume, customer engagement, and sales performance.")

if valid_df.empty:
    st.warning("No valid transactions available. Please select or upload a dataset in the sidebar.")
    st.stop()

# Interactive Filters Bar
with st.expander("🔍 Interactive Filters (Date & Geography)", expanded=False):
    fcol1, fcol2 = st.columns([1, 1])
    min_date = valid_df["InvoiceDate"].min()
    max_date = valid_df["InvoiceDate"].max()
    
    with fcol1:
        date_range = st.date_input(
            "Select Date Range",
            value=(min_date.date(), max_date.date()) if pd.notna(min_date) else None,
            min_value=min_date.date() if pd.notna(min_date) else None,
            max_value=max_date.date() if pd.notna(max_date) else None
        )
    with fcol2:
        all_countries = ["All Countries"] + sorted(valid_df["Country"].unique().tolist())
        selected_country = st.selectbox("Filter by Country", all_countries)

# Apply filters
filtered_df = valid_df.copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_ts = pd.to_datetime(date_range[0])
    end_ts = pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)
    filtered_df = filtered_df[(filtered_df["InvoiceDate"] >= start_ts) & (filtered_df["InvoiceDate"] < end_ts)]

if selected_country != "All Countries":
    filtered_df = filtered_df[filtered_df["Country"] == selected_country]

# Calculate real-time metrics
net_sales = filtered_df["Revenue"].sum()
valid_invoices = filtered_df["InvoiceNo"].nunique()
unique_products = filtered_df["StockCode"].nunique()
cust_sub = filtered_df[filtered_df["CustomerID"].notna()]
unique_customers = cust_sub["CustomerID"].nunique()
aov = (net_sales / valid_invoices) if valid_invoices > 0 else 0.0

# Repeat customer rate
cust_inv_counts = cust_sub.groupby("CustomerID")["InvoiceNo"].nunique()
repeat_customers = (cust_inv_counts > 1).sum() if not cust_inv_counts.empty else 0
repeat_rate = (repeat_customers / unique_customers * 100) if unique_customers > 0 else 0.0

# Render KPI Row
kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
kpi1.metric("Net Sales", f"£{net_sales:,.2f}")
kpi2.metric("Valid Invoices", f"{valid_invoices:,}")
kpi3.metric("Avg Order Value", f"£{aov:,.2f}")
kpi4.metric("Active Customers", f"{unique_customers:,}")
kpi5.metric("Unique SKUs", f"{unique_products:,}")
kpi6.metric("Repeat Rate", f"{repeat_rate:.1f}%")

st.markdown("---")

# Main Charts
trend_col, resample_col = st.columns([4, 1])
with resample_col:
    resample_freq = st.selectbox("Resample Frequency", ["Daily", "Weekly", "Monthly"], index=1)
freq_map = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}

fig_trend = plot_sales_trend(filtered_df, freq=freq_map[resample_freq])
st.plotly_chart(fig_trend, use_container_width=True)

chart_col1, chart_col2 = st.columns([1.2, 1.0])
with chart_col1:
    fig_prod = plot_top_products(filtered_df, top_n=10)
    st.plotly_chart(fig_prod, use_container_width=True)

with chart_col2:
    fig_country = plot_country_distribution(filtered_df, top_n=6)
    st.plotly_chart(fig_country, use_container_width=True)

# Data Quality Status Footer
st.markdown("---")
st.subheader("Data Cleaning & Audit Status")
qcol1, qcol2, qcol3, qcol4 = st.columns(4)
qcol1.info(f"**Raw Rows:** {report['raw_rows_count']:,}")
qcol2.info(f"**Duplicates Removed:** {report['duplicate_rows_count']:,}")
qcol3.info(f"**Cancellations Separated:** {report['cancellations_count']:,}")
qcol4.success(f"**Valid Retention Rate:** {report['retention_rate_pct']:.1f}%")
