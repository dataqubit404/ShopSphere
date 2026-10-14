"""
ShopSense AI - Customer Clustering & Segmentation Module
Executes K-Means clustering on RFM features, calculates inertia and silhouette scores,
projects features via PCA for visualization, and dynamically assigns data-driven
segment labels based on empirical cluster centroids.
"""

from __future__ import annotations
from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


def evaluate_kmeans_clusters(
    scaled_features: np.ndarray,
    k_range: range = range(2, 9),
    seed: int = 42
) -> Dict[str, Any]:
    """
    Evaluates candidate cluster counts K using Inertia (Elbow method) and Silhouette Score.
    Safely adjusts candidate range if sample size is small.
    """
    n_samples = len(scaled_features)
    if n_samples < 3:
        return {
            "k_values": [],
            "inertias": [],
            "silhouette_scores": [],
            "optimal_k": 2,
            "warning": "Insufficient samples for clustering evaluation (requires at least 3 samples)."
        }

    valid_k_values = [k for k in k_range if 2 <= k < n_samples]
    if not valid_k_values:
        valid_k_values = [2] if n_samples >= 3 else []

    k_values = []
    inertias = []
    silhouette_scores = []

    for k in valid_k_values:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=seed)
        km.fit(scaled_features)
        
        inertia_val = float(km.inertia_)
        score_val = float(silhouette_score(scaled_features, km.labels_)) if len(np.unique(km.labels_)) > 1 else -1.0
        
        k_values.append(k)
        inertias.append(round(inertia_val, 2))
        silhouette_scores.append(round(score_val, 4))

    # Pick optimal K by highest silhouette score
    if silhouette_scores:
        best_idx = int(np.argmax(silhouette_scores))
        optimal_k = k_values[best_idx]
    else:
        optimal_k = 3

    return {
        "k_values": k_values,
        "inertias": inertias,
        "silhouette_scores": silhouette_scores,
        "optimal_k": optimal_k,
        "n_samples": n_samples
    }


def derive_data_driven_segment_names(profile_df: pd.DataFrame) -> Dict[int, str]:
    """
    Assigns human-interpretable segment labels based on measured centroid characteristics
    rather than hardcoded cluster IDs.
    
    Attributes considered:
    - Recency (R): lower means more recent (positive trait)
    - Frequency (F): higher means more repeat purchases (positive trait)
    - Monetary (M): higher means higher revenue (positive trait)
    """
    if profile_df.empty:
        return {}

    cluster_ids = profile_df["Cluster"].tolist()
    if len(cluster_ids) == 1:
        return {cluster_ids[0]: "General Customers"}

    # Calculate rank scores for R (reversed so lower recency = higher rank), F, M
    r_rank = profile_df["AvgRecencyDays"].rank(ascending=False)
    f_rank = profile_df["AvgFrequency"].rank(ascending=True)
    m_rank = profile_df["AvgMonetary"].rank(ascending=True)
    
    composite_score = (r_rank * 0.3) + (f_rank * 0.35) + (m_rank * 0.35)
    
    sorted_clusters = profile_df.assign(score=composite_score).sort_values("score", ascending=False)["Cluster"].tolist()
    
    # Palette of business segment interpretations ordered from highest value to lowest
    candidate_labels = [
        "Champions (High-Value Loyal)",
        "Active Regulars",
        "Promising / Growth Customers",
        "At-Risk Shoppers",
        "Occasional Shoppers",
        "Lapsed / Low-Engagement",
        "One-Time Bargain Seekers",
        "Dormant Accounts"
    ]
    
    # Custom rule-based refinement if we have 3-5 clusters
    label_map = {}
    med_r = profile_df["AvgRecencyDays"].median()
    med_m = profile_df["AvgMonetary"].median()

    for cid in cluster_ids:
        row = profile_df[profile_df["Cluster"] == cid].iloc[0]
        r = row["AvgRecencyDays"]
        f = row["AvgFrequency"]
        m = row["AvgMonetary"]
        
        if cid == sorted_clusters[0]:
            label = "Champions (High-Value Loyal)"
        elif cid == sorted_clusters[-1]:
            label = "Lapsed / Low-Engagement" if r >= med_r else "Occasional Shoppers"
        else:
            if r <= med_r and m >= med_m:
                label = "Active Regulars"
            elif r > med_r and m >= med_m:
                label = "At-Risk Customers"
            elif r <= med_r and m < med_m:
                label = "Promising / New Shoppers"
            else:
                label = "Occasional Shoppers"
        label_map[cid] = label

    # Ensure uniqueness of labels across clusters
    seen = {}
    final_labels = {}
    for cid in sorted_clusters:
        base_label = label_map[cid]
        if base_label in seen:
            seen[base_label] += 1
            final_labels[cid] = f"{base_label} ({seen[base_label]})"
        else:
            seen[base_label] = 1
            final_labels[cid] = base_label

    return final_labels


def fit_customer_clusters(
    rfm_df: pd.DataFrame,
    scaled_features: np.ndarray,
    k: int = 4,
    seed: int = 42
) -> Tuple[pd.DataFrame, KMeans, pd.DataFrame, Dict[str, Any]]:
    """
    Fits K-Means model, projects PCA coordinates, computes cluster profiles,
    and assigns empirical segment titles.
    
    Returns:
        segmented_rfm: Original RFM dataframe augmented with Cluster, Segment, PCA1, PCA2, PCA3.
        kmeans_model: Trained scikit-learn KMeans object.
        profile_df: Aggregated summary table for each discovered cluster.
        cluster_metadata: Overall clustering metrics (inertia, silhouette, explained variance).
    """
    if len(rfm_df) < k:
        k = max(1, len(rfm_df))

    kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=seed)
    cluster_labels = kmeans.fit_predict(scaled_features)

    segmented_rfm = rfm_df.copy()
    segmented_rfm["Cluster"] = cluster_labels

    # Compute PCA for visualization (2D and 3D)
    n_pca_components = min(3, scaled_features.shape[1], scaled_features.shape[0])
    pca = PCA(n_components=n_pca_components, random_state=seed)
    pca_coords = pca.fit_transform(scaled_features)
    
    segmented_rfm["PCA1"] = pca_coords[:, 0].round(3)
    segmented_rfm["PCA2"] = pca_coords[:, 1].round(3) if n_pca_components >= 2 else 0.0
    segmented_rfm["PCA3"] = pca_coords[:, 2].round(3) if n_pca_components >= 3 else 0.0

    # Build raw cluster profile summary
    total_revenue = segmented_rfm["Monetary"].sum()
    total_customers = len(segmented_rfm)

    profile_records = []
    for cid in range(k):
        sub = segmented_rfm[segmented_rfm["Cluster"] == cid]
        count = len(sub)
        spend = sub["Monetary"].sum()
        profile_records.append({
            "Cluster": cid,
            "CustomerCount": count,
            "PctOfCustomers": round((count / total_customers) * 100, 1) if total_customers > 0 else 0.0,
            "TotalSpend": round(spend, 2),
            "PctOfTotalRevenue": round((spend / total_revenue) * 100, 1) if total_revenue > 0 else 0.0,
            "AvgRecencyDays": round(sub["Recency"].mean(), 1) if count > 0 else 0.0,
            "AvgFrequency": round(sub["Frequency"].mean(), 1) if count > 0 else 0.0,
            "AvgMonetary": round(sub["Monetary"].mean(), 2) if count > 0 else 0.0,
            "AvgOrderValue": round(sub["AvgOrderValue"].mean(), 2) if count > 0 else 0.0,
            "AvgUniqueProducts": round(sub["UniqueProducts"].mean(), 1) if count > 0 else 0.0,
        })
    profile_df = pd.DataFrame(profile_records)

    # Assign interpretable segment names
    segment_map = derive_data_driven_segment_names(profile_df)
    profile_df["Segment"] = profile_df["Cluster"].map(segment_map)
    segmented_rfm["Segment"] = segmented_rfm["Cluster"].map(segment_map)

    # Overall clustering evaluation score
    sil_score = float(silhouette_score(scaled_features, cluster_labels)) if (len(np.unique(cluster_labels)) > 1 and len(scaled_features) > 2) else -1.0

    cluster_metadata = {
        "k": k,
        "inertia": round(float(kmeans.inertia_), 2),
        "silhouette_score": round(sil_score, 4),
        "total_customers": total_customers,
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "segment_distribution": {seg: int((segmented_rfm["Segment"] == seg).sum()) for seg in profile_df["Segment"]}
    }

    return segmented_rfm, kmeans, profile_df, cluster_metadata
