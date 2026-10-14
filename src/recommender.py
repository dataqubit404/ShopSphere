"""
ShopSense AI - Hybrid Recommendation System Module
Combines:
1. Item-Based Collaborative Filtering (Cosine Similarity over Customer-Item Matrix)
2. Market Basket Association-Rule Recommendations (with confidence & lift explanations)
3. Popularity Fallback (for cold-start and sparse profiles)
Provides candidate ranking, deterministic scoring, and interpretable rationales.
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple, Set
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class HybridRecommender:
    """
    Production-ready hybrid recommender combining item similarity, association rules,
    and popularity priors.
    """
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        if weights is None:
            # Default weights: balanced hybrid
            self.weights = {"cf": 0.50, "ar": 0.30, "pop": 0.20}
        else:
            self.weights = weights

        self.item_similarity_df: pd.DataFrame = pd.DataFrame()
        self.user_item_matrix: pd.DataFrame = pd.DataFrame()
        self.popularity_df: pd.DataFrame = pd.DataFrame()
        self.rules_map: Dict[str, List[Dict[str, Any]]] = {}
        self.product_catalog: Dict[str, Dict[str, Any]] = {}
        self.is_fitted: bool = False

    def fit(
        self,
        train_purchases_df: pd.DataFrame,
        rules_df: Optional[pd.DataFrame] = None
    ) -> HybridRecommender:
        """
        Fits recommender models strictly on historical training data to avoid data leakage.
        """
        if train_purchases_df.empty:
            raise ValueError("Cannot fit recommender on empty training transactions.")

        # 1. Build product catalog metadata (Description, median UnitPrice)
        cat_agg = train_purchases_df.groupby("StockCode").agg(
            Description=("Description", lambda s: s.mode().iloc[0] if not s.empty else "UNKNOWN"),
            UnitPrice=("UnitPrice", "median"),
            TotalPurchases=("Quantity", "count"),
            TotalUnits=("Quantity", "sum"),
            TotalRevenue=("Revenue", "sum")
        ).reset_index()
        self.product_catalog = cat_agg.set_index("StockCode").to_dict("index")

        # 2. Build popularity ranking
        pop = cat_agg[["StockCode", "TotalPurchases", "TotalRevenue", "UnitPrice"]].copy()
        max_purchases = pop["TotalPurchases"].max()
        pop["PopScore"] = pop["TotalPurchases"] / max_purchases if max_purchases > 0 else 0.0
        pop.sort_values(by="PopScore", ascending=False, inplace=True)
        self.popularity_df = pop

        # 3. Build User-Item Interaction Matrix for Collaborative Filtering
        cust_df = train_purchases_df[train_purchases_df["CustomerID"].notna()].copy()
        if not cust_df.empty:
            # Interaction strength: log1p(quantity) to temper bulk purchase extremes
            cust_item = cust_df.groupby(["CustomerID", "StockCode"])["Quantity"].sum().reset_index()
            cust_item["ImplicitRating"] = np.log1p(np.maximum(0, cust_item["Quantity"]))
            
            self.user_item_matrix = cust_item.pivot(
                index="CustomerID",
                columns="StockCode",
                values="ImplicitRating"
            ).fillna(0.0)

            # Compute Item-Item Cosine Similarity Matrix
            # Columns represent item vectors across customers
            item_vectors = self.user_item_matrix.values.T  # Shape: (n_items, n_users)
            sim_matrix = cosine_similarity(item_vectors)
            
            # Prevent self-recommendation: set diagonal to zero
            np.fill_diagonal(sim_matrix, 0.0)

            item_codes = list(self.user_item_matrix.columns)
            self.item_similarity_df = pd.DataFrame(
                sim_matrix,
                index=item_codes,
                columns=item_codes
            )
        else:
            self.user_item_matrix = pd.DataFrame()
            self.item_similarity_df = pd.DataFrame()

        # 4. Index Association Rules
        self.rules_map = {}
        if rules_df is not None and not rules_df.empty:
            for _, r in rules_df.iterrows():
                # Extract antecedents and consequents
                ants = [str(x).strip() for x in r["antecedents"]] if isinstance(r["antecedents"], (set, frozenset, list)) else [str(r["antecedents"])]
                cons = [str(x).strip() for x in r["consequents"]] if isinstance(r["consequents"], (set, frozenset, list)) else [str(r["consequents"])]
                
                conf = float(r.get("confidence", 0.0))
                lift = float(r.get("lift", 1.0))
                supp = float(r.get("support", 0.0))
                
                for ant in ants:
                    if ant not in self.rules_map:
                        self.rules_map[ant] = []
                    for con in cons:
                        self.rules_map[ant].append({
                            "consequent": con,
                            "confidence": conf,
                            "lift": lift,
                            "support": supp,
                            "rule_desc": str(r.get("rule_repr", f"{ant} -> {con}"))
                        })

        self.is_fitted = True
        return self

    def recommend(
        self,
        customer_id: Optional[str] = None,
        customer_history_codes: Optional[List[str]] = None,
        top_k: int = 10,
        exclude_previously_purchased: bool = True,
        weights: Optional[Dict[str, float]] = None
    ) -> pd.DataFrame:
        """
        Generates top-K recommendations for a specific customer or basket of items.
        
        Returns DataFrame with columns:
        - Rank
        - StockCode
        - Description
        - UnitPrice
        - HybridScore
        - CF_Score
        - Rule_Score
        - Pop_Score
        - PrimaryMethod
        - Explanation
        """
        if not self.is_fitted:
            raise RuntimeError("Recommender must be fitted before generating recommendations.")

        active_weights = weights if weights is not None else self.weights
        w_cf = active_weights.get("cf", 0.5)
        w_ar = active_weights.get("ar", 0.3)
        w_pop = active_weights.get("pop", 0.2)
        total_w = w_cf + w_ar + w_pop
        if total_w > 0:
            w_cf /= total_w
            w_ar /= total_w
            w_pop /= total_w

        # Determine customer's history
        history: Set[str] = set()
        if customer_history_codes is not None:
            history = set(customer_history_codes)
        elif customer_id is not None and customer_id in self.user_item_matrix.index:
            user_ratings = self.user_item_matrix.loc[customer_id]
            history = set(user_ratings[user_ratings > 0].index)

        all_catalog_items = list(self.product_catalog.keys())
        if not all_catalog_items:
            return pd.DataFrame()

        # Score candidates
        candidate_cf_scores: Dict[str, float] = {item: 0.0 for item in all_catalog_items}
        candidate_ar_scores: Dict[str, float] = {item: 0.0 for item in all_catalog_items}
        ar_explanations: Dict[str, Dict[str, Any]] = {}
        candidate_pop_scores: Dict[str, float] = {item: 0.0 for item in all_catalog_items}

        # 1. Popularity scores
        pop_dict = self.popularity_df.set_index("StockCode")["PopScore"].to_dict()
        for item in all_catalog_items:
            candidate_pop_scores[item] = float(pop_dict.get(item, 0.0))

        # 2. Collaborative Filtering scores
        if len(history) > 0 and not self.item_similarity_df.empty:
            known_history_items = [h for h in history if h in self.item_similarity_df.columns]
            if known_history_items:
                # Sum similarity vectors of historical items
                sim_sub = self.item_similarity_df.loc[
                    [col for col in self.item_similarity_df.index if col in all_catalog_items],
                    known_history_items
                ]
                mean_sim = sim_sub.mean(axis=1)
                # Normalize CF scores to [0, 1]
                max_sim = mean_sim.max()
                if max_sim > 0:
                    cf_norm = (mean_sim / max_sim).to_dict()
                    for item, val in cf_norm.items():
                        candidate_cf_scores[item] = float(val)

        # 3. Association Rules scores
        if len(history) > 0 and self.rules_map:
            for item in history:
                if item in self.rules_map:
                    for rule_info in self.rules_map[item]:
                        target = rule_info["consequent"]
                        if target in candidate_ar_scores:
                            # Rule score combines confidence and bounded lift
                            bounded_lift = min(5.0, rule_info["lift"]) / 5.0
                            r_score = float(rule_info["confidence"] * 0.7 + bounded_lift * 0.3)
                            if r_score > candidate_ar_scores[target]:
                                candidate_ar_scores[target] = r_score
                                ar_explanations[target] = rule_info

        # Candidate exclusion filter
        eligible_items = [
            item for item in all_catalog_items
            if (not exclude_previously_purchased or item not in history)
        ]

        if not eligible_items:
            # If all items excluded, fall back to full catalog
            eligible_items = all_catalog_items

        results = []
        for item in eligible_items:
            cf_s = candidate_cf_scores.get(item, 0.0)
            ar_s = candidate_ar_scores.get(item, 0.0)
            pop_s = candidate_pop_scores.get(item, 0.0)

            # Combined weighted score
            h_score = (w_cf * cf_s) + (w_ar * ar_s) + (w_pop * pop_s)

            # Determine primary attribution method and explanation
            if ar_s > 0.3 and item in ar_explanations:
                rule_match = ar_explanations[item]
                method = "Association Rule"
                conf_pct = round(rule_match["confidence"] * 100, 1)
                lift_val = round(rule_match["lift"], 1)
                explanation = f"Frequently bought together with {rule_match.get('rule_desc', 'prior purchase')} (Confidence: {conf_pct}%, Lift: {lift_val}x)."
            elif cf_s > 0.15:
                method = "Collaborative Filtering"
                explanation = "Recommended based on similar purchasing patterns from customers with aligned taste."
            else:
                method = "Popularity Baseline"
                explanation = "Popular best-selling product across the catalog."

            item_meta = self.product_catalog.get(item, {})
            results.append({
                "StockCode": item,
                "Description": item_meta.get("Description", "UNKNOWN PRODUCT"),
                "UnitPrice": round(float(item_meta.get("UnitPrice", 0.0)), 2),
                "HybridScore": round(float(h_score), 4),
                "CF_Score": round(float(cf_s), 4),
                "Rule_Score": round(float(ar_s), 4),
                "Pop_Score": round(float(pop_s), 4),
                "PrimaryMethod": method,
                "Explanation": explanation
            })

        res_df = pd.DataFrame(results)
        res_df.sort_values(by="HybridScore", ascending=False, inplace=True)
        top_res = res_df.head(top_k).copy()
        top_res.reset_index(drop=True, inplace=True)
        top_res.insert(0, "Rank", range(1, len(top_res) + 1))

        return top_res
