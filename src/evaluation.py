"""
ShopSense AI - Recommendation Evaluation Module
Implements leakage-safe chronological train/test holdout evaluation,
measuring Precision@K, Recall@K, MAP@K, NDCG@K, and Catalog Coverage
comparing Hybrid against Popularity, CF-only, and Rules-only baselines.
"""

from __future__ import annotations
from typing import Dict, Any, List, Tuple, Set, Optional
import numpy as np
import pandas as pd
from src.recommender import HybridRecommender
from src.association_mining import build_basket_matrix, mine_frequent_itemsets, generate_association_rules_df


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Splits transactions strictly chronologically by timestamp to ensure
    no future-data leakage into model training.
    """
    sorted_df = df.sort_values(by="InvoiceDate").copy()
    n_rows = len(sorted_df)
    split_idx = max(1, min(n_rows - 1, int(n_rows * train_ratio)))
    
    # Cutoff timestamp is the last timestamp belonging to the training partition
    split_date = sorted_df.iloc[split_idx - 1]["InvoiceDate"]
    train_df = sorted_df[sorted_df["InvoiceDate"] <= split_date].copy()
    test_df = sorted_df[sorted_df["InvoiceDate"] > split_date].copy()
    
    return train_df, test_df, split_date


def compute_precision_at_k(recommended: List[str], actual: Set[str], k: int) -> float:
    """Precision@K = |Recommended@K ∩ Actual| / K"""
    if k <= 0:
        return 0.0
    rec_k = recommended[:k]
    hits = len(set(rec_k) & actual)
    return hits / float(k)


def compute_recall_at_k(recommended: List[str], actual: Set[str], k: int) -> float:
    """Recall@K = |Recommended@K ∩ Actual| / |Actual|"""
    if not actual:
        return 0.0
    rec_k = recommended[:k]
    hits = len(set(rec_k) & actual)
    return hits / float(len(actual))


def compute_average_precision_at_k(recommended: List[str], actual: Set[str], k: int) -> float:
    """
    Average Precision @ K:
    AP@K = (1 / min(K, |Actual|)) * sum_{i=1}^K (P@i * I(rec_i in Actual))
    """
    if not actual or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    running_hits = 0
    prec_sum = 0.0
    for i, item in enumerate(rec_k, start=1):
        if item in actual:
            running_hits += 1
            prec_sum += running_hits / float(i)
    max_possible_hits = min(k, len(actual))
    return prec_sum / float(max_possible_hits) if max_possible_hits > 0 else 0.0


def compute_ndcg_at_k(recommended: List[str], actual: Set[str], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain @ K:
    DCG@K = sum_{i=1}^K (I(rec_i in Actual) / log2(i + 1))
    IDCG@K = sum_{i=1}^{min(K, |Actual|)} (1 / log2(i + 1))
    NDCG@K = DCG / IDCG
    """
    if not actual or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    dcg = 0.0
    for i, item in enumerate(rec_k, start=1):
        if item in actual:
            dcg += 1.0 / np.log2(i + 1)
            
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, min(k, len(actual)) + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_recommender_system(
    customer_purchases_df: pd.DataFrame,
    k_values: Tuple[int, ...] = (5, 10),
    train_ratio: float = 0.8,
    max_eval_users: int = 200
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs a rigorous chronological holdout evaluation comparing:
    - Hybrid Recommender
    - Popularity Baseline
    - Item CF Only
    - Association Rules Only
    """
    if customer_purchases_df.empty:
        return pd.DataFrame(), {"error": "Empty transactions"}

    # 1. Chronological split
    train_df, test_df, split_date = chronological_split(customer_purchases_df, train_ratio=train_ratio)

    if train_df.empty or test_df.empty:
        return pd.DataFrame(), {"error": "Insufficient date span for chronological split"}

    # 2. Mine association rules on train_df ONLY
    basket_df, stock_map, _ = build_basket_matrix(train_df, min_product_frequency=2, top_n_products=200)
    itemsets, _ = mine_frequent_itemsets(basket_df, min_support=0.015)
    rules_df = generate_association_rules_df(itemsets, num_invoices=len(basket_df), min_confidence=0.15, min_lift=1.0, stockcode_map=stock_map)

    # 3. Fit Recommender models on train_df ONLY
    rec_engine = HybridRecommender()
    rec_engine.fit(train_df, rules_df=rules_df)

    catalog_size = len(rec_engine.product_catalog)
    if catalog_size == 0:
        return pd.DataFrame(), {"error": "Catalog is empty in training period."}

    # 4. Identify evaluation customer cohort (must have history in train AND active in test)
    train_customers = set(train_df["CustomerID"].dropna().unique())
    test_customer_groups = test_df.groupby("CustomerID")["StockCode"].agg(set).to_dict()
    
    eval_customers = [cid for cid, actual_items in test_customer_groups.items() if cid in train_customers and len(actual_items) > 0]
    
    if len(eval_customers) > max_eval_users:
        # Deterministic sample of evaluation users
        rng = np.random.default_rng(42)
        eval_customers = list(rng.choice(eval_customers, size=max_eval_users, replace=False))

    if not eval_customers:
        return pd.DataFrame(), {
            "error": "No overlapping customers found between train and test periods.",
            "train_customers_count": len(train_customers),
            "test_customers_count": len(test_customer_groups)
        }

    # Model weight configurations for comparative evaluation
    model_configs = {
        "Hybrid (CF + Rules + Popularity)": {"cf": 0.50, "ar": 0.30, "pop": 0.20},
        "Popularity Baseline": {"cf": 0.0, "ar": 0.0, "pop": 1.0},
        "Item CF Only": {"cf": 1.0, "ar": 0.0, "pop": 0.0},
        "Association Rules Only": {"cf": 0.0, "ar": 1.0, "pop": 0.0},
    }

    results_table = []
    max_k = max(k_values)

    for model_name, weights in model_configs.items():
        all_recommended_items: Set[str] = set()
        metric_sums = {
            f"P@{k}": 0.0 for k in k_values
        }
        metric_sums.update({f"R@{k}": 0.0 for k in k_values})
        metric_sums.update({f"MAP@{k}": 0.0 for k in k_values})
        metric_sums.update({f"NDCG@{k}": 0.0 for k in k_values})

        for cid in eval_customers:
            actual_items = test_customer_groups[cid]
            recs = rec_engine.recommend(
                customer_id=cid,
                top_k=max_k,
                exclude_previously_purchased=True,
                weights=weights
            )
            rec_codes = recs["StockCode"].tolist() if not recs.empty else []
            all_recommended_items.update(rec_codes)

            for k in k_values:
                metric_sums[f"P@{k}"] += compute_precision_at_k(rec_codes, actual_items, k)
                metric_sums[f"R@{k}"] += compute_recall_at_k(rec_codes, actual_items, k)
                metric_sums[f"MAP@{k}"] += compute_average_precision_at_k(rec_codes, actual_items, k)
                metric_sums[f"NDCG@{k}"] += compute_ndcg_at_k(rec_codes, actual_items, k)

        n_eval = float(len(eval_customers))
        row = {"Model": model_name}
        for k in k_values:
            row[f"Precision@{k}"] = round(metric_sums[f"P@{k}"] / n_eval, 4)
            row[f"Recall@{k}"] = round(metric_sums[f"R@{k}"] / n_eval, 4)
            row[f"MAP@{k}"] = round(metric_sums[f"MAP@{k}"] / n_eval, 4)
            row[f"NDCG@{k}"] = round(metric_sums[f"NDCG@{k}"] / n_eval, 4)

        # Catalog Coverage (% of total product catalog recommended across evaluated users)
        row["CatalogCoveragePct"] = round((len(all_recommended_items) / catalog_size) * 100, 2)
        results_table.append(row)

    eval_df = pd.DataFrame(results_table)
    
    metadata = {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "split_date": str(split_date),
        "total_train_customers": len(train_customers),
        "total_test_customers": len(test_customer_groups),
        "evaluated_test_cohort_size": len(eval_customers),
        "catalog_size": catalog_size,
        "k_values": list(k_values),
        "evaluation_protocol": "Strict chronological holdout (train <= cutoff date < test) without future data leakage."
    }

    return eval_df, metadata
