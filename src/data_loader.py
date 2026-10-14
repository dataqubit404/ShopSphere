"""
ShopSense AI - Data Loading Module
Handles loading of real UCI Online Retail dataset (CSV/XLSX) or generating
a realistic synthetic transaction dataset for demo and testing.
"""

from __future__ import annotations
import os
import io
import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Union
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]

COLUMN_MAPPING = {
    "invoice_no": "InvoiceNo",
    "invoiceno": "InvoiceNo",
    "invoice": "InvoiceNo",
    "invoice num": "InvoiceNo",
    "invoicenumber": "InvoiceNo",
    "stock_code": "StockCode",
    "stockcode": "StockCode",
    "item_code": "StockCode",
    "product_id": "StockCode",
    "description": "Description",
    "product_name": "Description",
    "item_description": "Description",
    "quantity": "Quantity",
    "qty": "Quantity",
    "invoice_date": "InvoiceDate",
    "invoicedate": "InvoiceDate",
    "date": "InvoiceDate",
    "unit_price": "UnitPrice",
    "unitprice": "UnitPrice",
    "price": "UnitPrice",
    "customer_id": "CustomerID",
    "customerid": "CustomerID",
    "cust_id": "CustomerID",
    "country": "Country",
}


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalizes column names by stripping whitespace, converting to lowercase
    for dictionary lookup, and renaming to standard camel-case names.
    """
    cleaned_df = df.copy()
    rename_dict = {}
    for col in cleaned_df.columns:
        norm = str(col).strip().lower().replace(" ", "_").replace("-", "_")
        if norm in COLUMN_MAPPING:
            rename_dict[col] = COLUMN_MAPPING[norm]
        else:
            # Check without underscores
            norm_no_und = norm.replace("_", "")
            if norm_no_und in COLUMN_MAPPING:
                rename_dict[col] = COLUMN_MAPPING[norm_no_und]
    return cleaned_df.rename(columns=rename_dict)


def validate_columns(df: pd.DataFrame) -> Tuple[bool, list[str]]:
    """
    Validates that the dataframe contains all required columns.
    Returns (is_valid, missing_columns).
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    return len(missing) == 0, missing


def find_local_raw_dataset(raw_dir: Union[str, Path] = "data/raw") -> Optional[Path]:
    """
    Searches the given directory for common filenames of the UCI Online Retail dataset.
    """
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return None

    candidate_extensions = [".xlsx", ".xls", ".csv"]
    candidate_keywords = ["online retail", "onlineretail", "retail", "uci_online_retail"]

    for file_path in raw_path.iterdir():
        if file_path.suffix.lower() in candidate_extensions:
            file_stem = file_path.stem.lower().replace("-", " ").replace("_", " ")
            if any(kw in file_stem for kw in candidate_keywords):
                return file_path
    
    # If no keyword matched, return the first csv/xlsx found in data/raw if available
    for file_path in raw_path.iterdir():
        if file_path.suffix.lower() in candidate_extensions:
            return file_path

    return None


def load_dataset_from_source(
    source: Union[str, Path, io.BytesIO],
    file_type: Optional[str] = None
) -> pd.DataFrame:
    """
    Loads raw dataset from a file path or in-memory BytesIO buffer (e.g. from Streamlit file_uploader).
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        ext = path.suffix.lower()
        if ext in [".xlsx", ".xls"]:
            df = pd.read_excel(path, engine="openpyxl")
        elif ext == ".csv":
            # Handle possible encoding issues common in UCI dataset (ISO-8859-1 / cp1252)
            try:
                df = pd.read_csv(path, encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(path, encoding="ISO-8859-1")
        else:
            raise ValueError(f"Unsupported file format: {ext}. Expected .csv or .xlsx")
    elif isinstance(source, io.BytesIO):
        if file_type == "xlsx" or file_type == "xls":
            df = pd.read_excel(source, engine="openpyxl")
        else:
            try:
                df = pd.read_csv(source, encoding="utf-8")
            except UnicodeDecodeError:
                source.seek(0)
                df = pd.read_csv(source, encoding="ISO-8859-1")
    else:
        raise TypeError("Source must be a file path or io.BytesIO buffer")

    normalized_df = normalize_column_names(df)
    is_valid, missing = validate_columns(normalized_df)
    if not is_valid:
        raise ValueError(f"Dataset missing required columns: {missing}. Present: {list(normalized_df.columns)}")

    return normalized_df


def generate_synthetic_demo_data(
    num_customers: int = 120,
    num_invoices: int = 650,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generates a realistic, deterministic synthetic e-commerce transaction dataset
    matching the schema and statistical distributions of the UCI Online Retail dataset.
    
    Contains:
    - Frequent item bundle patterns (e.g., Tea Sets, Garden Tools, Party Kits)
    - Customer spending diversity (Champions, Regulars, Occasional, At-Risk)
    - Order cancellations (InvoiceNo starting with 'C' and negative quantities)
    - Realistic price distributions, timestamps spanning 12 months, and guest checkouts.
    """
    rng = np.random.default_rng(seed)

    # Catalog with realistic basket affinity groups
    product_catalog = [
        # Group 1: Afternoon Tea & Ceramic Ware (high co-occurrence)
        {"StockCode": "22720", "Description": "SET OF 3 CAKE TINS PANTRY DESIGN", "UnitPrice": 4.95, "group": "tea"},
        {"StockCode": "22722", "Description": "SET OF 6 SPICE TINS PANTRY DESIGN", "UnitPrice": 3.75, "group": "tea"},
        {"StockCode": "22960", "Description": "JAM MAKING SET WITH JARS", "UnitPrice": 4.25, "group": "tea"},
        {"StockCode": "22961", "Description": "JAM MAKING SET PRINTED", "UnitPrice": 1.45, "group": "tea"},
        {"StockCode": "22699", "Description": "ROSES REGENCY TEACUP AND SAUCER", "UnitPrice": 2.55, "group": "tea"},
        {"StockCode": "22697", "Description": "GREEN REGENCY TEACUP AND SAUCER", "UnitPrice": 2.55, "group": "tea"},
        {"StockCode": "22698", "Description": "PINK REGENCY TEACUP AND SAUCER", "UnitPrice": 2.55, "group": "tea"},
        {"StockCode": "22386", "Description": "JUMBO BAG PINK POLKADOT", "UnitPrice": 1.95, "group": "bags"},

        # Group 2: Storage & Jumbo Bags
        {"StockCode": "85099B", "Description": "JUMBO BAG RED RETROSPOT", "UnitPrice": 2.08, "group": "bags"},
        {"StockCode": "21931", "Description": "JUMBO STORAGE BAG SUKI", "UnitPrice": 2.08, "group": "bags"},
        {"StockCode": "22411", "Description": "JUMBO SHOPPER VINTAGE RED PAISLEY", "UnitPrice": 2.08, "group": "bags"},
        {"StockCode": "20725", "Description": "LUNCH BAG RED RETROSPOT", "UnitPrice": 1.65, "group": "lunch"},
        {"StockCode": "20727", "Description": "LUNCH BAG BLACK SKULL.", "UnitPrice": 1.65, "group": "lunch"},
        {"StockCode": "20728", "Description": "LUNCH BAG CARS BLUE", "UnitPrice": 1.65, "group": "lunch"},
        {"StockCode": "22382", "Description": "LUNCH BAG SPACEBOY DESIGN", "UnitPrice": 1.65, "group": "lunch"},

        # Group 3: Vintage Lighting & Home Decor
        {"StockCode": "84879", "Description": "ASSORTED COLOUR BIRD ORNAMENT", "UnitPrice": 1.69, "group": "decor"},
        {"StockCode": "85123A", "Description": "WHITE HANGING HEART T-LIGHT HOLDER", "UnitPrice": 2.95, "group": "decor"},
        {"StockCode": "21733", "Description": "RED HANGING HEART T-LIGHT HOLDER", "UnitPrice": 2.95, "group": "decor"},
        {"StockCode": "22423", "Description": "REGENCY CAKESTAND 3 TIER", "UnitPrice": 12.75, "group": "decor"},
        {"StockCode": "21212", "Description": "PACK OF 72 RETROSPOT CAKE CASES", "UnitPrice": 0.55, "group": "party"},
        {"StockCode": "22197", "Description": "POPCORN HOLDER", "UnitPrice": 0.85, "group": "party"},

        # Group 4: Clocks & Stationary
        {"StockCode": "22834", "Description": "HAND WARMER BABUSHKA DESIGN", "UnitPrice": 2.10, "group": "gifts"},
        {"StockCode": "23203", "Description": "JUMBO BAG VINTAGE DOILY", "UnitPrice": 2.08, "group": "bags"},
        {"StockCode": "23206", "Description": "LUNCH BAG APPLE DESIGN", "UnitPrice": 1.65, "group": "lunch"},
        {"StockCode": "22745", "Description": "POPPY'S PLAYHOUSE BEDROOM", "UnitPrice": 2.10, "group": "kids"},
        {"StockCode": "22748", "Description": "POPPY'S PLAYHOUSE KITCHEN", "UnitPrice": 2.10, "group": "kids"},
        {"StockCode": "22086", "Description": "PAPER CHAIN KIT 50'S CHRISTMAS", "UnitPrice": 2.95, "group": "party"},
        {"StockCode": "22469", "Description": "HEART OF WICKER SMALL", "UnitPrice": 1.65, "group": "decor"},
        {"StockCode": "22470", "Description": "HEART OF WICKER LARGE", "UnitPrice": 2.95, "group": "decor"},
    ]

    catalog_df = pd.DataFrame(product_catalog)
    products_by_group = catalog_df.groupby("group")["StockCode"].apply(list).to_dict()
    prod_lookup = catalog_df.set_index("StockCode").to_dict("index")

    # Customer definitions
    customer_ids = [10000 + i for i in range(1, num_customers + 1)]
    # Segment assignment: 15% VIP, 35% Regular, 30% Occasional, 20% Lapsed
    cust_weights = rng.dirichlet(np.ones(num_customers) * 0.8)

    countries = ["United Kingdom", "Germany", "France", "EIRE", "Spain", "Netherlands"]
    country_probs = [0.85, 0.05, 0.04, 0.03, 0.02, 0.01]

    # Assign customer fixed country
    cust_country = {cid: rng.choice(countries, p=country_probs) for cid in customer_ids}

    # Reference timeline: 2023-01-01 to 2023-12-15
    start_date = datetime.datetime(2023, 1, 1, 9, 0, 0)
    end_date = datetime.datetime(2023, 12, 15, 17, 30, 0)
    total_seconds = int((end_date - start_date).total_seconds())

    rows = []
    invoice_seq = 536365

    for inv_idx in range(num_invoices):
        inv_no = str(invoice_seq + inv_idx)
        
        # 12% probability of guest checkout (NaN customer ID)
        is_guest = rng.random() < 0.12
        if is_guest:
            cust_id = np.nan
            country = rng.choice(countries, p=country_probs)
        else:
            cust_id = int(rng.choice(customer_ids, p=cust_weights))
            country = cust_country[cust_id]

        # Invoice date
        random_offset = int(rng.integers(0, total_seconds))
        inv_date = start_date + datetime.timedelta(seconds=random_offset)

        # 3% probability of being a cancellation invoice
        is_cancellation = rng.random() < 0.035
        if is_cancellation:
            inv_no = f"C{inv_no}"

        # Choose primary product theme for the basket
        primary_group = rng.choice(list(products_by_group.keys()))
        group_items = products_by_group[primary_group]
        
        # Basket size: 1 to 6 items
        basket_size = rng.integers(1, 6)
        
        # Pick 1-3 items from primary group to ensure strong association rules
        primary_picks = list(rng.choice(group_items, size=min(len(group_items), rng.integers(1, 4)), replace=False))
        
        # Remaining items from catalog
        other_items = [p["StockCode"] for p in product_catalog if p["StockCode"] not in primary_picks]
        extra_count = max(0, basket_size - len(primary_picks))
        extra_picks = list(rng.choice(other_items, size=extra_count, replace=False)) if extra_count > 0 else []
        
        chosen_stockcodes = primary_picks + extra_picks

        for sc in chosen_stockcodes:
            item_info = prod_lookup[sc]
            desc = item_info["Description"]
            base_price = item_info["UnitPrice"]
            
            # Minor price variation (+/- 5%)
            price = round(float(base_price * rng.uniform(0.95, 1.05)), 2)
            
            if is_cancellation:
                qty = -int(rng.integers(1, 6))
            else:
                # Realistic distribution: mostly 1-12 units, occasional wholesale (24, 48)
                if rng.random() < 0.88:
                    qty = int(rng.integers(1, 13))
                else:
                    qty = int(rng.choice([24, 36, 48, 72]))

            rows.append({
                "InvoiceNo": inv_no,
                "StockCode": sc,
                "Description": desc,
                "Quantity": qty,
                "InvoiceDate": inv_date.strftime("%Y-%m-%d %H:%M:%S"),
                "UnitPrice": price,
                "CustomerID": cust_id,
                "Country": country
            })

    # Add a few deterministic edge cases for robust preprocessing testing:
    # 1. Duplicate rows
    if len(rows) > 5:
        rows.append(rows[0].copy())
        rows.append(rows[2].copy())
    
    # 2. Non-positive price / zero qty edge case
    rows.append({
        "InvoiceNo": "539999",
        "StockCode": "POST",
        "Description": "Manual adjustment / postage error",
        "Quantity": 0,
        "InvoiceDate": "2023-06-15 12:00:00",
        "UnitPrice": 0.00,
        "CustomerID": 10001,
        "Country": "United Kingdom"
    })

    df = pd.DataFrame(rows)
    return df


def get_data(
    raw_dir: Union[str, Path] = "data/raw",
    uploaded_file: Optional[Any] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Master loader function.
    Attempts:
    1. Uploaded file if provided
    2. Local file in raw_dir
    3. Falls back to synthetic demo data generator.
    
    Returns (dataframe, metadata_dict).
    """
    metadata = {
        "source_type": "demo",
        "file_name": "Synthetic Demo Dataset",
        "is_demo": True,
        "loaded_at": datetime.datetime.now().isoformat(),
        "notes": "Generated synthetic transaction dataset matching UCI Online Retail schema."
    }

    if uploaded_file is not None:
        try:
            name = getattr(uploaded_file, "name", "uploaded_file")
            ext = name.split(".")[-1].lower() if "." in name else "csv"
            bytes_io = io.BytesIO(uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read())
            df = load_dataset_from_source(bytes_io, file_type=ext)
            metadata["source_type"] = "uploaded"
            metadata["file_name"] = name
            metadata["is_demo"] = False
            metadata["notes"] = f"Loaded user-uploaded dataset: {name}"
            return df, metadata
        except Exception as e:
            metadata["error"] = f"Failed to load uploaded file: {str(e)}"

    local_path = find_local_raw_dataset(raw_dir)
    if local_path is not None:
        try:
            df = load_dataset_from_source(local_path)
            metadata["source_type"] = "local_file"
            metadata["file_name"] = local_path.name
            metadata["file_path"] = str(local_path)
            metadata["is_demo"] = False
            metadata["notes"] = f"Loaded real local dataset from {local_path.name}"
            return df, metadata
        except Exception as e:
            metadata["error"] = f"Failed to load local file {local_path}: {str(e)}"

    # Demo fallback
    df = generate_synthetic_demo_data()
    return df, metadata
