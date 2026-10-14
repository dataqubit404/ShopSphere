import pytest
import pandas as pd
import numpy as np
from src.association_mining import (
    build_basket_matrix,
    mine_frequent_itemsets,
    generate_association_rules_df,
    benchmark_apriori_vs_fpgrowth,
    compute_cooccurrence_matrix
)

@pytest.fixture
def known_mini_transactions():
    """
    Known miniature transaction fixture:
    5 invoices:
    Inv1: A, B
    Inv2: A, B, C
    Inv3: A, C
    Inv4: B, C
    Inv5: A, B, plus duplicate row of A
    """
    rows = [
        {"InvoiceNo": "1", "StockCode": "A", "Description": "Item A", "Quantity": 1, "UnitPrice": 2.0},
        {"InvoiceNo": "1", "StockCode": "B", "Description": "Item B", "Quantity": 1, "UnitPrice": 3.0},
        {"InvoiceNo": "2", "StockCode": "A", "Description": "Item A", "Quantity": 1, "UnitPrice": 2.0},
        {"InvoiceNo": "2", "StockCode": "B", "Description": "Item B", "Quantity": 1, "UnitPrice": 3.0},
        {"InvoiceNo": "2", "StockCode": "C", "Description": "Item C", "Quantity": 1, "UnitPrice": 4.0},
        {"InvoiceNo": "3", "StockCode": "A", "Description": "Item A", "Quantity": 1, "UnitPrice": 2.0},
        {"InvoiceNo": "3", "StockCode": "C", "Description": "Item C", "Quantity": 1, "UnitPrice": 4.0},
        {"InvoiceNo": "4", "StockCode": "B", "Description": "Item B", "Quantity": 1, "UnitPrice": 3.0},
        {"InvoiceNo": "4", "StockCode": "C", "Description": "Item C", "Quantity": 1, "UnitPrice": 4.0},
        {"InvoiceNo": "5", "StockCode": "A", "Description": "Item A", "Quantity": 1, "UnitPrice": 2.0},
        {"InvoiceNo": "5", "StockCode": "A", "Description": "Item A", "Quantity": 2, "UnitPrice": 2.0}, # Duplicate line!
        {"InvoiceNo": "5", "StockCode": "B", "Description": "Item B", "Quantity": 1, "UnitPrice": 3.0},
    ]
    return pd.DataFrame(rows)

def test_basket_matrix_encoding(known_mini_transactions):
    basket_df, stock_map, meta = build_basket_matrix(
        known_mini_transactions,
        min_product_frequency=1,
        top_n_products=None
    )
    assert len(basket_df) == 5
    assert set(basket_df.columns) == {"A", "B", "C"}
    # Invoice 5 had duplicate 'A', but basket entry must be True (boolean), not 2
    assert basket_df.loc["5", "A"] == True
    assert basket_df.dtypes["A"] == bool

def test_apriori_support_and_rules_correctness(known_mini_transactions):
    basket_df, stock_map, _ = build_basket_matrix(known_mini_transactions, min_product_frequency=1)
    
    # Min support 0.4 (2/5)
    itemsets, _ = mine_frequent_itemsets(basket_df, min_support=0.4, algorithm="apriori")
    assert len(itemsets) > 0
    
    # Check {A} support = 4/5 = 0.8
    supp_A = itemsets[itemsets["itemsets"] == frozenset(["A"])]["support"].values[0]
    assert np.isclose(supp_A, 0.8)
    
    # Check {A, B} support = 3/5 = 0.6
    supp_AB = itemsets[itemsets["itemsets"] == frozenset(["A", "B"])]["support"].values[0]
    assert np.isclose(supp_AB, 0.6)

    # Generate rules with confidence >= 0.5
    rules = generate_association_rules_df(
        itemsets,
        num_invoices=len(basket_df),
        min_confidence=0.5,
        min_lift=0.0,
        stockcode_map=stock_map
    )
    assert not rules.empty
    
    # Find rule A -> B
    # conf(A -> B) = supp(A, B) / supp(A) = 0.6 / 0.8 = 0.75
    # lift(A -> B) = conf(A -> B) / supp(B) = 0.75 / 0.8 = 0.9375
    rule_ab = rules[(rules["antecedents"] == frozenset(["A"])) & (rules["consequents"] == frozenset(["B"]))]
    assert not rule_ab.empty
    assert np.isclose(rule_ab.iloc[0]["confidence"], 0.75, atol=1e-3)
    assert np.isclose(rule_ab.iloc[0]["lift"], 0.9375, atol=1e-3)

def test_empty_rules_handling(known_mini_transactions):
    basket_df, stock_map, _ = build_basket_matrix(known_mini_transactions, min_product_frequency=1)
    itemsets, _ = mine_frequent_itemsets(basket_df, min_support=0.99)
    rules = generate_association_rules_df(itemsets, num_invoices=len(basket_df), min_confidence=0.99)
    assert rules.empty
    assert "antecedent_desc" in rules.columns
    assert "lift" in rules.columns

def test_apriori_vs_fpgrowth_benchmark(known_mini_transactions):
    basket_df, _, _ = build_basket_matrix(known_mini_transactions, min_product_frequency=1)
    bench = benchmark_apriori_vs_fpgrowth(basket_df, min_support=0.4)
    assert bench["itemsets_match"] is True
    assert bench["apriori_itemsets_count"] == bench["fpgrowth_itemsets_count"]

def test_cooccurrence_matrix(known_mini_transactions):
    basket_df, stock_map, _ = build_basket_matrix(known_mini_transactions, min_product_frequency=1)
    cooc_df, jaccard_df = compute_cooccurrence_matrix(basket_df, top_k=3, stockcode_map=stock_map)
    assert cooc_df.shape == (3, 3)
    assert jaccard_df.shape == (3, 3)
    # Diagonal of Jaccard similarity must be 1.0
    for idx in jaccard_df.index:
        assert np.isclose(jaccard_df.loc[idx, idx], 1.0)
