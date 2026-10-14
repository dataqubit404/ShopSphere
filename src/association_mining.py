"""
ShopSense AI - Market Basket Analysis & Association Rule Mining Module
Implements basket encoding, Apriori and FP-Growth itemset mining,
association rule generation (support, confidence, lift), co-occurrence analysis,
and algorithmic performance benchmarking via MLxtend.
"""

from __future__ import annotations
import time
from typing import Tuple, Dict, Any, List, Optional, Set
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules


def build_product_descriptions_map(df: pd.DataFrame) -> Dict[str, str]:
    """
    Builds a reliable mapping from StockCode to its most frequent canonical Description.
    """
    if "StockCode" not in df.columns or "Description" not in df.columns:
        return {}
    
    # Get mode description per StockCode
    valid_pairs = df[df["Description"] != "UNKNOWN PRODUCT"][["StockCode", "Description"]]
    if valid_pairs.empty:
        valid_pairs = df[["StockCode", "Description"]]
    
    mapping = valid_pairs.groupby("StockCode")["Description"].agg(
        lambda s: s.mode().iloc[0] if not s.empty else "UNKNOWN PRODUCT"
    ).to_dict()
    return mapping


def build_basket_matrix(
    valid_purchases_df: pd.DataFrame,
    min_product_frequency: int = 3,
    top_n_products: Optional[int] = 250,
    min_items_per_basket: int = 1
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, Any]]:
    """
    Constructs an invoice-level Boolean basket matrix.
    
    Guarantees:
    - One basket per valid InvoiceNo.
    - Duplicate transaction lines within an invoice do not inflate presence (collapsed to True).
    - Excludes infrequent products to control combinatorial complexity.
    - Yields memory-efficient boolean DataFrame.
    """
    if valid_purchases_df.empty:
        return pd.DataFrame(), {}, {"n_invoices": 0, "n_products": 0}

    df = valid_purchases_df[["InvoiceNo", "StockCode", "Description"]].copy()
    stockcode_map = build_product_descriptions_map(df)

    # 1. Product frequency across distinct invoices
    product_inv_counts = df.groupby("StockCode")["InvoiceNo"].nunique()
    eligible_products = product_inv_counts[product_inv_counts >= min_product_frequency].index

    # Optional top N cap to prevent excessive memory usage
    if top_n_products is not None and len(eligible_products) > top_n_products:
        eligible_products = product_inv_counts.loc[eligible_products].nlargest(top_n_products).index

    filtered_df = df[df["StockCode"].isin(eligible_products)].copy()

    # 2. Pivot to Boolean matrix
    # Group by InvoiceNo, StockCode -> True
    basket_series = filtered_df.groupby(["InvoiceNo", "StockCode"]).size().gt(0)
    basket_df = basket_series.unstack(fill_value=False)

    # 3. Filter baskets by minimum distinct items
    if min_items_per_basket > 1:
        basket_lengths = basket_df.sum(axis=1)
        basket_df = basket_df[basket_lengths >= min_items_per_basket]

    metadata = {
        "total_invoices_evaluated": int(len(basket_df)),
        "eligible_products_count": int(basket_df.shape[1]),
        "matrix_sparsity_pct": round((1.0 - (basket_df.values.sum() / (basket_df.shape[0] * basket_df.shape[1]))) * 100, 2)
        if basket_df.shape[0] > 0 and basket_df.shape[1] > 0 else 0.0,
        "min_product_frequency": min_product_frequency,
        "top_n_cap": top_n_products
    }

    return basket_df, stockcode_map, metadata


def mine_frequent_itemsets(
    basket_df: pd.DataFrame,
    min_support: float = 0.02,
    algorithm: str = "apriori",
    max_len: Optional[int] = 3
) -> Tuple[pd.DataFrame, float]:
    """
    Discovers frequent itemsets using Apriori or FP-Growth.
    Returns (itemsets_df, elapsed_seconds).
    """
    if basket_df.empty or basket_df.shape[1] == 0:
        return pd.DataFrame(columns=["support", "itemsets", "length"]), 0.0

    t_start = time.perf_counter()
    if algorithm.lower() == "fpgrowth":
        itemsets = fpgrowth(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
    else:
        itemsets = apriori(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
    elapsed = time.perf_counter() - t_start

    if not itemsets.empty:
        itemsets["length"] = itemsets["itemsets"].apply(len)
        itemsets.sort_values(by="support", ascending=False, inplace=True)
        itemsets.reset_index(drop=True, inplace=True)
    else:
        itemsets["length"] = pd.Series(dtype=int)

    return itemsets, round(elapsed, 4)


def generate_association_rules_df(
    frequent_itemsets: pd.DataFrame,
    num_invoices: int,
    min_confidence: float = 0.2,
    min_lift: float = 1.0,
    stockcode_map: Optional[Dict[str, str]] = None
) -> pd.DataFrame:
    """
    Generates association rules from frequent itemsets with support, confidence, lift,
    readable descriptions, and plain-language interpretations.
    """
    if stockcode_map is None:
        stockcode_map = {}

    empty_cols = [
        "antecedents", "consequents", "antecedent_desc", "consequent_desc",
        "rule_repr", "support", "confidence", "lift", "leverage", "conviction",
        "interpretation"
    ]
    if frequent_itemsets.empty or len(frequent_itemsets[frequent_itemsets["length"] >= 2]) == 0:
        return pd.DataFrame(columns=empty_cols)

    try:
        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence,
            num_itemsets=num_invoices
        )
    except Exception:
        # Fallback if num_itemsets signature differs across versions
        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence
        )

    if rules.empty:
        return pd.DataFrame(columns=empty_cols)

    # Filter by minimum lift
    if min_lift > 0:
        rules = rules[rules["lift"] >= min_lift].copy()

    if rules.empty:
        return pd.DataFrame(columns=empty_cols)

    # Format antecedents and consequents
    def format_itemset_desc(items: frozenset) -> str:
        names = [stockcode_map.get(str(item), str(item)) for item in items]
        return " + ".join(names)

    def format_itemset_codes(items: frozenset) -> str:
        return ", ".join([str(item) for item in items])

    rules["antecedent_desc"] = rules["antecedents"].apply(format_itemset_desc)
    rules["consequent_desc"] = rules["consequents"].apply(format_itemset_desc)
    rules["antecedent_codes"] = rules["antecedents"].apply(format_itemset_codes)
    rules["consequent_codes"] = rules["consequents"].apply(format_itemset_codes)

    rules["rule_repr"] = rules["antecedent_desc"] + " → " + rules["consequent_desc"]

    # Round metric values
    for col in ["support", "confidence", "lift", "leverage", "conviction"]:
        if col in rules.columns:
            rules[col] = rules[col].apply(lambda x: round(float(x), 4) if np.isfinite(x) else np.nan)

    # Plain-language explanation
    def create_explanation(row) -> str:
        ant = row["antecedent_desc"]
        con = row["consequent_desc"]
        conf_pct = round(row["confidence"] * 100, 1)
        supp_pct = round(row["support"] * 100, 1)
        lift_val = row["lift"]
        
        if lift_val > 1.2:
            affinity = f"{lift_val:.1f}x higher affinity than baseline"
        elif lift_val < 0.9:
            affinity = "lower affinity than baseline (negative association)"
        else:
            affinity = "near baseline frequency"

        return f"When shoppers purchase [{ant}], {conf_pct}% of the time they also purchase [{con}] ({affinity}; Support: {supp_pct}%)."

    rules["interpretation"] = rules.apply(create_explanation, axis=1)

    rules.sort_values(by=["lift", "confidence"], ascending=[False, False], inplace=True)
    rules.reset_index(drop=True, inplace=True)

    return rules


def benchmark_apriori_vs_fpgrowth(
    basket_df: pd.DataFrame,
    min_support: float = 0.02,
    max_len: Optional[int] = 3
) -> Dict[str, Any]:
    """
    Compares runtime and discovered itemset count between Apriori and FP-Growth on the exact same data.
    """
    if basket_df.empty:
        return {"error": "Empty basket matrix"}

    # Apriori benchmark
    t0 = time.perf_counter()
    ap_itemsets = apriori(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
    ap_time = time.perf_counter() - t0

    # FP-Growth benchmark
    t1 = time.perf_counter()
    fp_itemsets = fpgrowth(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
    fp_time = time.perf_counter() - t1

    return {
        "apriori_time_sec": round(ap_time, 4),
        "fpgrowth_time_sec": round(fp_time, 4),
        "speedup_factor": round(ap_time / fp_time, 2) if fp_time > 0 else 1.0,
        "apriori_itemsets_count": len(ap_itemsets),
        "fpgrowth_itemsets_count": len(fp_itemsets),
        "itemsets_match": len(ap_itemsets) == len(fp_itemsets),
        "min_support": min_support,
        "basket_count": len(basket_df),
        "product_count": basket_df.shape[1]
    }


def compute_cooccurrence_matrix(
    basket_df: pd.DataFrame,
    top_k: int = 15,
    stockcode_map: Optional[Dict[str, str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes absolute co-occurrence count and Jaccard similarity matrices for the top K frequent products.
    """
    if stockcode_map is None:
        stockcode_map = {}

    if basket_df.empty or basket_df.shape[1] < 2:
        return pd.DataFrame(), pd.DataFrame()

    # Pick top K products by total invoice frequency
    top_products = basket_df.sum(axis=0).nlargest(top_k).index
    sub_df = basket_df[top_products].astype(int)

    # Co-occurrence matrix: X^T * X
    cooc_matrix = sub_df.T.dot(sub_df)

    # Jaccard similarity: |A and B| / |A or B|
    # |A or B| = |A| + |B| - |A and B|
    item_counts = np.diag(cooc_matrix.values)
    denom = item_counts[:, None] + item_counts[None, :] - cooc_matrix.values
    # Avoid zero division
    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard_matrix = np.where(denom > 0, cooc_matrix.values / denom, 0.0)

    # Relabel indices with descriptions
    labels = [stockcode_map.get(sc, sc) for sc in top_products]
    cooc_df = pd.DataFrame(cooc_matrix.values, index=labels, columns=labels)
    jaccard_df = pd.DataFrame(jaccard_matrix.round(3), index=labels, columns=labels)

    return cooc_df, jaccard_df
