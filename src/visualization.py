"""
ShopSense AI - Visualization Module
Provides sleek, dark-themed interactive Plotly visualizations for:
- Executive sales trends, top products, country breakdown
- RFM clustering: Elbow curve, silhouette scores, 2D/3D PCA scatter, profile heatmaps
- Market basket analysis: Rule scatter plots, co-occurrence heatmaps, network graphs
- Recommendation model comparison benchmarks
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Design system color scheme
THEME_BG = "#0B1120"
THEME_CARD = "#1E293B"
THEME_TEXT = "#F1F5F9"
THEME_GRID = "#334155"
PALETTE = ["#0EA5E9", "#14B8A6", "#8B5CF6", "#F59E0B", "#F43F5E", "#10B981", "#6366F1", "#EC4899"]


def apply_custom_theme(fig: go.Figure) -> go.Figure:
    """Applies cohesive ShopSense AI dark styling to any Plotly figure."""
    fig.update_layout(
        paper_bgcolor=THEME_CARD,
        plot_bgcolor=THEME_CARD,
        font=dict(color=THEME_TEXT, family="system-ui, -apple-system, sans-serif", size=12),
        margin=dict(l=40, r=30, t=50, b=40),
        legend=dict(
            bgcolor="rgba(30, 41, 59, 0.8)",
            bordercolor=THEME_GRID,
            borderwidth=1,
            font=dict(color=THEME_TEXT)
        ),
        xaxis=dict(
            gridcolor=THEME_GRID,
            zerolinecolor=THEME_GRID,
            showline=True,
            linecolor=THEME_GRID
        ),
        yaxis=dict(
            gridcolor=THEME_GRID,
            zerolinecolor=THEME_GRID,
            showline=True,
            linecolor=THEME_GRID
        )
    )
    return fig


def plot_sales_trend(valid_df: pd.DataFrame, freq: str = "W") -> go.Figure:
    """Plots net revenue and invoice count over time."""
    if valid_df.empty:
        return go.Figure()

    df = valid_df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["InvoiceDate"]):
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # Aggregate by time period
    agg_df = df.set_index("InvoiceDate").resample(freq).agg(
        Revenue=("Revenue", "sum"),
        Invoices=("InvoiceNo", "nunique")
    ).reset_index()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Revenue area trace
    fig.add_trace(
        go.Scatter(
            x=agg_df["InvoiceDate"],
            y=agg_df["Revenue"],
            name="Net Revenue (£)",
            mode="lines+markers",
            line=dict(color="#0EA5E9", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(14, 165, 233, 0.15)"
        ),
        secondary_y=False
    )

    # Invoices bar trace
    fig.add_trace(
        go.Bar(
            x=agg_df["InvoiceDate"],
            y=agg_df["Invoices"],
            name="Invoice Volume",
            marker=dict(color="rgba(20, 184, 166, 0.4)", line=dict(color="#14B8A6", width=1))
        ),
        secondary_y=True
    )

    fig.update_layout(
        title="Transaction Volume & Net Revenue Over Time",
        hovermode="x unified"
    )
    fig.update_yaxes(title_text="Net Revenue (£)", secondary_y=False, gridcolor=THEME_GRID)
    fig.update_yaxes(title_text="Invoice Count", secondary_y=True, showgrid=False)
    return apply_custom_theme(fig)


def plot_top_products(valid_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Plots top products by revenue with quantity annotations."""
    if valid_df.empty:
        return go.Figure()

    top_df = valid_df.groupby("Description").agg(
        Revenue=("Revenue", "sum"),
        Units=("Quantity", "sum")
    ).nlargest(top_n, "Revenue").reset_index()

    fig = go.Figure(go.Bar(
        x=top_df["Revenue"],
        y=top_df["Description"],
        orientation="h",
        marker=dict(
            color=top_df["Revenue"],
            colorscale=[[0, "#0EA5E9"], [1, "#14B8A6"]],
            line=dict(color=THEME_GRID, width=1)
        ),
        text=top_df["Revenue"].apply(lambda v: f"£{v:,.0f}"),
        textposition="outside"
    ))

    fig.update_layout(
        title=f"Top {top_n} Best-Selling Products by Revenue",
        xaxis_title="Net Revenue (£)",
        yaxis_title="",
        yaxis=dict(autorange="reversed")
    )
    return apply_custom_theme(fig)


def plot_country_distribution(valid_df: pd.DataFrame, top_n: int = 7) -> go.Figure:
    """Plots revenue share by country."""
    if valid_df.empty:
        return go.Figure()

    country_df = valid_df.groupby("Country")["Revenue"].sum().reset_index()
    top_countries = country_df.nlargest(top_n, "Revenue")
    other_revenue = country_df["Revenue"].sum() - top_countries["Revenue"].sum()
    
    if other_revenue > 0:
        other_row = pd.DataFrame([{"Country": "Other Countries", "Revenue": other_revenue}])
        top_countries = pd.concat([top_countries, other_row], ignore_index=True)

    fig = px.pie(
        top_countries,
        names="Country",
        values="Revenue",
        title="Geographic Revenue Distribution",
        color_discrete_sequence=PALETTE,
        hole=0.45
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return apply_custom_theme(fig)


def plot_elbow_and_silhouette(eval_results: Dict[str, Any]) -> go.Figure:
    """Dual-axis plot showing K-Means Inertia (Elbow) and Silhouette Score vs K."""
    k_vals = eval_results.get("k_values", [])
    inertias = eval_results.get("inertias", [])
    silhouettes = eval_results.get("silhouette_scores", [])
    optimal_k = eval_results.get("optimal_k", 3)

    if not k_vals:
        return go.Figure()

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Inertia line
    fig.add_trace(
        go.Scatter(
            x=k_vals,
            y=inertias,
            name="Inertia (Elbow)",
            mode="lines+markers",
            line=dict(color="#0EA5E9", width=2.5),
            marker=dict(size=8)
        ),
        secondary_y=False
    )

    # Silhouette line
    fig.add_trace(
        go.Scatter(
            x=k_vals,
            y=silhouettes,
            name="Silhouette Score",
            mode="lines+markers",
            line=dict(color="#F43F5E", width=2.5, dash="dot"),
            marker=dict(size=9, symbol="diamond")
        ),
        secondary_y=True
    )

    # Highlight optimal K
    if optimal_k in k_vals:
        fig.add_vline(
            x=optimal_k,
            line_dash="dash",
            line_color="#10B981",
            annotation_text=f"Optimal K={optimal_k}",
            annotation_position="top right"
        )

    fig.update_layout(
        title="Cluster Optimization: Inertia (Elbow Method) & Silhouette Scores",
        xaxis=dict(title="Candidate Clusters (K)", tickmode="linear", dtick=1),
        hovermode="x unified"
    )
    fig.update_yaxes(title_text="Inertia (Within-Cluster Sum of Squares)", secondary_y=False)
    fig.update_yaxes(title_text="Silhouette Score (-1 to +1)", secondary_y=True)
    return apply_custom_theme(fig)


def plot_clusters_scatter_2d(segmented_df: pd.DataFrame) -> go.Figure:
    """Interactive 2D scatter plot of customer clusters using PCA projection."""
    if segmented_df.empty or "PCA1" not in segmented_df.columns:
        return go.Figure()

    fig = px.scatter(
        segmented_df,
        x="PCA1",
        y="PCA2",
        color="Segment",
        hover_data=["CustomerID", "Recency", "Frequency", "Monetary", "AvgOrderValue"],
        title="2D Customer Segment Space (PCA Dimension Projection)",
        color_discrete_sequence=PALETTE,
        opacity=0.85
    )
    fig.update_traces(marker=dict(size=8, line=dict(width=0.5, color="white")))
    return apply_custom_theme(fig)


def plot_clusters_scatter_3d(segmented_df: pd.DataFrame) -> go.Figure:
    """Interactive 3D scatter plot of customer clusters using PCA components."""
    if segmented_df.empty or "PCA3" not in segmented_df.columns:
        return go.Figure()

    fig = px.scatter_3d(
        segmented_df,
        x="PCA1",
        y="PCA2",
        z="PCA3",
        color="Segment",
        hover_data=["CustomerID", "Recency", "Frequency", "Monetary"],
        title="3D Customer Segment Space (PCA Coordinates)",
        color_discrete_sequence=PALETTE,
        opacity=0.85
    )
    fig.update_layout(
        scene=dict(
            xaxis=dict(backgroundcolor=THEME_CARD, gridcolor=THEME_GRID),
            yaxis=dict(backgroundcolor=THEME_CARD, gridcolor=THEME_GRID),
            zaxis=dict(backgroundcolor=THEME_CARD, gridcolor=THEME_GRID)
        )
    )
    return apply_custom_theme(fig)


def plot_cluster_profiles_heatmap(profile_df: pd.DataFrame) -> go.Figure:
    """Heatmap showing normalized RFM characteristics across discovered clusters."""
    if profile_df.empty:
        return go.Figure()

    metrics = ["AvgRecencyDays", "AvgFrequency", "AvgMonetary", "AvgOrderValue"]
    display_names = ["Recency (Days)", "Frequency (Invoices)", "Monetary Spend (£)", "Avg Order Value (£)"]
    
    mat = profile_df[metrics].copy()
    # Normalize each metric to 0-1 across clusters for visual comparison
    norm_mat = (mat - mat.min()) / (mat.max() - mat.min() + 1e-6)

    fig = go.Figure(data=go.Heatmap(
        z=norm_mat.values.T,
        x=profile_df["Segment"],
        y=display_names,
        text=mat.values.T.round(1),
        texttemplate="%{text}",
        colorscale=[[0, "#0B1120"], [0.5, "#0EA5E9"], [1, "#14B8A6"]],
        colorbar=dict(title="Relative Scale")
    ))

    fig.update_layout(
        title="Cluster Behavioral Characteristics Heatmap",
        xaxis_title="Customer Segment",
        yaxis_title="Behavioral Metric"
    )
    return apply_custom_theme(fig)


def plot_rules_scatter(rules_df: pd.DataFrame) -> go.Figure:
    """Support vs Confidence scatter plot colored by Lift."""
    if rules_df.empty:
        return go.Figure()

    fig = px.scatter(
        rules_df,
        x="support",
        y="confidence",
        color="lift",
        size="lift",
        hover_data=["rule_repr", "lift", "support", "confidence"],
        title="Association Rules: Support vs. Confidence (Colored by Lift)",
        color_continuous_scale="Viridis",
        opacity=0.85
    )
    fig.update_layout(
        xaxis_title="Support P(A and B)",
        yaxis_title="Confidence P(B|A)"
    )
    return apply_custom_theme(fig)


def plot_cooccurrence_heatmap(cooc_df: pd.DataFrame, is_jaccard: bool = False) -> go.Figure:
    """Heatmap for product co-occurrence or Jaccard affinity."""
    if cooc_df.empty:
        return go.Figure()

    title = "Product Affinity Matrix (Jaccard Similarity)" if is_jaccard else "Top Product Co-Occurrence Frequency"
    fig = go.Figure(data=go.Heatmap(
        z=cooc_df.values,
        x=cooc_df.columns,
        y=cooc_df.index,
        colorscale="Blues" if not is_jaccard else "Viridis",
        colorbar=dict(title="Score")
    ))
    fig.update_layout(
        title=title,
        xaxis=dict(tickangle=-45)
    )
    return apply_custom_theme(fig)


def plot_rules_network_graph(rules_df: pd.DataFrame, max_rules: int = 25) -> go.Figure:
    """
    Constructs an interactive 2D node-link network visualization of association rules.
    Nodes represent products, edges represent directional association rules.
    """
    if rules_df.empty:
        return go.Figure()

    top_rules = rules_df.head(max_rules).copy()

    # Collect unique nodes
    nodes_set = set()
    edges = []
    for _, row in top_rules.iterrows():
        ant = row.get("antecedent_desc", str(row["antecedents"]))
        con = row.get("consequent_desc", str(row["consequents"]))
        nodes_set.add(ant)
        nodes_set.add(con)
        edges.append((ant, con, row.get("lift", 1.0), row.get("confidence", 0.5)))

    nodes = list(nodes_set)
    n_nodes = len(nodes)
    if n_nodes == 0:
        return go.Figure()

    # Layout nodes in a circle
    node_angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
    node_pos = {node: (np.cos(ang), np.sin(ang)) for node, ang in zip(nodes, node_angles)}

    # Edge traces
    edge_x = []
    edge_y = []
    for ant, con, lift, conf in edges:
        x0, y0 = node_pos[ant]
        x1, y1 = node_pos[con]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.5, color="rgba(14, 165, 233, 0.4)"),
        hoverinfo="none",
        mode="lines"
    )

    # Node traces
    node_x = [node_pos[n][0] for n in nodes]
    node_y = [node_pos[n][1] for n in nodes]

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        hoverinfo="text",
        text=[n[:25] + "..." if len(n) > 25 else n for n in nodes],
        textposition="top center",
        marker=dict(
            size=14,
            color="#14B8A6",
            line=dict(width=2, color="#0EA5E9")
        )
    )

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title="Association Rule Affinity Network (Top Rules)",
            showlegend=False,
            hovermode="closest",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
        )
    )
    return apply_custom_theme(fig)


def plot_evaluation_comparison(eval_df: pd.DataFrame, metric: str = "Precision@10") -> go.Figure:
    """Bar chart comparing offline recommendation performance across models."""
    if eval_df.empty or metric not in eval_df.columns:
        return go.Figure()

    fig = px.bar(
        eval_df,
        x="Model",
        y=metric,
        color="Model",
        title=f"Recommendation Benchmark: {metric} by Model Architecture",
        color_discrete_sequence=PALETTE,
        text=eval_df[metric].apply(lambda v: f"{v:.4f}")
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="",
        yaxis_title=metric,
        showlegend=False
    )
    return apply_custom_theme(fig)
