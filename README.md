<<<<<<< HEAD
# 🛒 ShopSense AI — E-Commerce Customer Behavior Mining & Personalized Recommendation System

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36+-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4+-F7931E.svg)](https://scikit-learn.org/)
[![MLxtend](https://img.shields.io/badge/MLxtend-0.23+-green.svg)](http://rasbt.github.io/mlxtend/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An academically rigorous, production-ready Data Mining and Recommender System application built on real transactional e-commerce data. ShopSense AI provides an interactive multi-page Streamlit analytics platform that uncovers behavioral customer segments via **RFM Analysis and K-Means Clustering**, mines market basket affinities via **Apriori Association Mining**, delivers tailored suggestions using a multi-signal **Hybrid Recommender Engine**, and validates algorithmic efficacy with a **Leakage-Safe Chronological Holdout Evaluation**.

---

## 📑 Table of Contents
1. [Project Overview](#-project-overview)
2. [Problem Statement & Objectives](#-problem-statement--objectives)
3. [System Architecture](#-system-architecture)
4. [Dataset Source & Schema](#-dataset-source--schema)
5. [Data Preprocessing & Auditing](#-data-preprocessing--auditing)
6. [Customer Segmentation (RFM + K-Means)](#-customer-segmentation-rfm--k-means)
7. [Market Basket Analysis (Apriori & FP-Growth)](#-market-basket-analysis-apriori--fp-growth)
8. [Personalized Hybrid Recommender](#-personalized-hybrid-recommender)
9. [Leakage-Safe Evaluation Protocol](#-leakage-safe-evaluation-protocol)
10. [Application Pages & Interactive Catalog](#-application-pages--interactive-catalog)
11. [Installation & Mac Setup Guide](#-installation--mac-setup-guide)
12. [Automated Testing Suite](#-automated-testing-suite)
13. [Limitations & Future Roadmap](#-limitations--future-roadmap)
14. [Academic Citations](#-academic-citations)

---

## 🎯 Project Overview
In modern e-commerce platforms, customer transaction histories contain subtle patterns of intent, lifecycle stages, and cross-category affinities. Rather than treating users as uniform buyers or relying on static heuristics, **ShopSense AI** employs advanced unsupervised and collaborative data mining techniques to:
- Transform raw, noisy transaction logs into clean, auditable financial records.
- Discover natural customer cohorts using multi-dimensional RFM vectors.
- Extract high-lift product bundles from transaction baskets.
- Rank product recommendations using a blended scoring function that accounts for collaborative taste, association rules, and baseline catalog popularity.
- Provide full transparency into algorithm metrics without fabricated numbers.

---

## 🏗️ System Architecture

```mermaid
graph TD
    subgraph Data Layer
        A[UCI Online Retail / Demo Data] --> B[src/data_loader.py]
        B --> C[src/preprocessing.py]
        C --> D[Clean Valid Purchases]
        C --> E[Customer Purchases]
        C --> F[Quarantined Returns]
    end

    subgraph Mining & Modeling Layer
        E --> G[src/feature_engineering.py<br/>RFM + log1p + StandardScaler]
        G --> H[src/customer_clustering.py<br/>K-Means + Silhouette + PCA]
        
        D --> I[src/association_mining.py<br/>Boolean Basket Matrix]
        I --> J[Apriori / FP-Growth<br/>Support, Confidence, Lift]
        
        E --> K[src/recommender.py<br/>Item-Item Cosine Similarity]
        J --> K
        D --> K
    end

    subgraph Evaluation Layer
        E --> L[src/evaluation.py<br/>Chronological Split 80/20]
        L --> M[Precision@K, Recall@K<br/>MAP@K, NDCG@K, Coverage]
    end

    subgraph Presentation Layer
        H --> N[Streamlit Multipage App]
        J --> N
        K --> N
        M --> N
        N --> O[Page 1: Executive Dashboard]
        N --> P[Page 2: Customer Segmentation]
        N --> Q[Page 3: Market Basket Analysis]
        N --> R[Page 4: Personalized Recs & Cart]
        N --> S[Page 5: Customer Explorer]
        N --> T[Page 6: Data Quality & Reports]
    end
```

---

## 📦 Dataset Source & Schema

ShopSense AI is configured to ingest the official **UCI Online Retail Dataset**:
- **Source**: [UCI Machine Learning Repository: Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Donor**: Dr. Daqing Chen, London South Bank University.
- **Coverage**: 541,909 transactions occurring between 01/12/2010 and 09/12/2011 for a UK-based non-store online retail business.

### Raw Data Schema
| Column | Type | Description |
| :--- | :--- | :--- |
| `InvoiceNo` | Nominal / String | 6-digit transaction identifier. Prefixed with `'C'` if cancelled. |
| `StockCode` | Nominal / String | 5-character SKU product identifier. |
| `Description` | String | Product / item name. |
| `Quantity` | Integer | Units of item purchased per transaction line. Negative values indicate returns. |
| `InvoiceDate` | Datetime | Date and time when the transaction was generated. |
| `UnitPrice` | Float | Unit price in Sterling (£). |
| `CustomerID` | String / Nominal | 5-digit unique customer identifier. Missing for guest checkouts. |
| `Country` | String | Customer country of residence. |

> **Offline Demo Mode**: If the real UCI dataset has not yet been placed in `data/raw/`, ShopSense AI seamlessly boots with a deterministic, realistic synthetic transaction dataset adhering to the exact same schema, distribution shapes, and affinity bundles.

---

## 🧹 Data Preprocessing & Auditing

The preprocessing module (`src/preprocessing.py`) executes an auditable multi-step hygiene pipeline:
1. **Column Normalization**: Standardizes diverse casing and column variations (`invoice_no`, `Invoice No` ➔ `InvoiceNo`).
2. **Safe Parsing**: Robustly converts numeric values, dates, and cleans text casing.
3. **Deduplication**: Removes exact duplicate transaction rows, retaining the first occurrence.
4. **Cancellation Isolation**: Isolates orders where `InvoiceNo` starts with `'C'` or `Quantity < 0`. Quarantines returns for audit purposes rather than corrupting normal purchase frequencies.
5. **Price & Quantity Validity**: Excludes administrative lines, zero-quantity records, and non-positive prices (`UnitPrice <= 0`).
6. **Guest Checkout Handling**: Retains guest checkouts (missing `CustomerID`) for aggregate market-basket mining while strictly excluding them from individual customer RFM modeling.
7. **Documented Revenue Policy**: Computed strictly as $\text{Revenue} = \text{Quantity} \times \text{UnitPrice}$.

---

## 👥 Customer Segmentation (RFM + K-Means)

### Feature Engineering (`src/feature_engineering.py`)
Features are computed per customer using a reproducible reference date ($T_{\text{ref}} = \max(\text{Date}) + 1 \text{ day}$):
- **Recency ($R$)**: Days since the customer's last valid transaction.
- **Frequency ($F$)**: Count of distinct purchase invoices.
- **Monetary ($M$)**: Total spend under the documented revenue policy.
- **Average Order Value (AOV)**: $M / F$.
- **Unique Products**: Count of distinct SKUs purchased.

### Mathematical Pipeline
1. **Log Transformation**: $x' = \ln(1 + x)$ applied to $R, F, M$ to stabilize heavy right-tailed skewness.
2. **StandardScaler**: Features are scaled to $\mu = 0, \sigma = 1$.
3. **K-Means Optimization**: Evaluates candidate clusters $K \in [2, 8]$ using **Inertia** (Elbow method) and **Silhouette Scores**.
4. **Dynamic Centroid-Driven Personas**: Segment titles (e.g. *Champions*, *Active Regulars*, *At-Risk Customers*, *Occasional Shoppers*) are dynamically derived from empirical centroid coordinates rather than static hardcoding.
5. **PCA Projections**: Generates 2D and 3D Principal Component coordinates for interactive visual exploration.

---

## 🛒 Market Basket Analysis (Apriori & FP-Growth)

Market Basket Analysis (`src/association_mining.py`) models product co-occurrences within shopping baskets:
- **Basket Matrix Construction**: Transforms valid transactions into an $\text{Invoices} \times \text{SKUs}$ Boolean incidence matrix. Duplicate item lines within the same invoice are collapsed to `True` to prevent artificial frequency inflation.
- **Mining Algorithms**: Supports both classical **Apriori** and high-speed **FP-Growth** via MLxtend.
- **Key Metrics**:
  - $\text{Support}(A \rightarrow B) = P(A \cap B)$
  - $\text{Confidence}(A \rightarrow B) = P(B \mid A) = \frac{\text{Support}(A \cup B)}{\text{Support}(A)}$
  - $\text{Lift}(A \rightarrow B) = \frac{P(B \mid A)}{P(B)} = \frac{\text{Support}(A \cup B)}{\text{Support}(A) \cdot \text{Support}(B)}$
- **Visual Analytics**: Interactive 2D affinity network diagrams, Support vs. Confidence scatter plots, and Jaccard similarity co-occurrence heatmaps.

---

## 🎯 Personalized Hybrid Recommender

The hybrid engine (`src/recommender.py`) blends three distinct signals:

$$\text{Score}_{\text{Hybrid}}(u, j) = w_{\text{cf}} \cdot \text{Score}_{\text{CF}}(u, j) + w_{\text{ar}} \cdot \text{Score}_{\text{AR}}(u, j) + w_{\text{pop}} \cdot \text{Score}_{\text{Pop}}(j)$$

1. **Item-Based Collaborative Filtering ($\text{Score}_{\text{CF}}$)**:
   - Builds an implicit rating customer-item matrix: $r_{u, i} = \ln(1 + \text{Quantity}_{u, i})$.
   - Computes item-item Cosine Similarity with zero self-similarity:
     $$\text{Sim}(i, j) = \frac{\mathbf{v}_i \cdot \mathbf{v}_j}{\|\mathbf{v}_i\| \|\mathbf{v}_j\|} \quad (i \neq j)$$
   - Recommends unpurchased items matching the user's historical purchase vector.
2. **Association Rule Matching ($\text{Score}_{\text{AR}}$)**:
   - Identifies items in the user's history that trigger mined rules $A \rightarrow B$.
   - Weights candidates by rule confidence and bounded lift.
3. **Popularity Prior ($\text{Score}_{\text{Pop}}$)**:
   - Normalized transaction frequency across the catalog; provides robust fallback for cold-start users.
4. **Explainability**: Every recommendation includes human-readable rationales (e.g., *"Frequently bought together with TEA CUP (Confidence: 82%, Lift: 3.4x)"*).

---

## 📊 Leakage-Safe Evaluation Protocol

To prevent future-data contamination, ShopSense AI enforces a strict **Chronological Holdout Split** (`src/evaluation.py`):
- Transactions are sorted chronologically; the first $80\%$ represent the training period, while the latter $20\%$ constitute the unseen evaluation period.
- Recommender models, similarity matrices, association rules, and popularity counts are fitted **strictly on the training partition**.
- Evaluated across active test customers who made purchases in both partitions:
  - **Precision@K**: Fraction of top-$K$ recommendations that were genuinely purchased.
  - **Recall@K**: Fraction of total test basket successfully retrieved.
  - **MAP@K (Mean Average Precision)**: Position-weighted ranking precision.
  - **NDCG@K**: Discounted cumulative gain penalizing lower-ranked hits.
  - **Catalog Coverage %**: Proportion of distinct catalog SKUs recommended across users.
- Benchmarked directly against a **Popularity-Only Baseline**.

---

## 💻 Application Pages & Interactive Catalog

The multipage Streamlit interface features a dark navy / charcoal design system (`#0B1120`, `#1E293B`, `#0EA5E9`, `#14B8A6`):
- **Page 1: Executive Dashboard**: Revenue trends, AOV, repeat rate, top SKUs, and geographic breakdowns.
- **Page 2: Customer Segmentation**: RFM distributions, Elbow/Silhouette curves, and interactive 2D/3D PCA cluster exploration.
- **Page 3: Market Basket Analysis**: Threshold sliders, Apriori vs FP-Growth benchmarks, rule search, and network graphs.
- **Page 4: Personalized Recommendations & Shopping Catalog**:
  - Live customer recommendation generation.
  - Interactive shopping catalog with search.
  - **Simulated Cart**: Add/remove items, live cart total, and dynamic "Frequently Bought Together" bundle triggers.
  - Offline holdout evaluation dashboard.
- **Page 5: Customer Explorer**: 360° view of any individual customer (RFM scores, spending timeline, top items, tailored recommendations).
- **Page 6: Data Quality and Reports**: Audit logs, exclusion tables, parameter summaries, and downloadable reports (`.csv`, `.md`).

---

## 🚀 Installation & Mac Setup Guide

This project is fully verified on macOS (Apple Silicon / Intel) with Python 3.11+.

### 1. Clone & Enter Project Directory
```bash
cd /path/to/ShopSense-AI
```

### 2. Create and Activate Virtual Environment
Using Python 3.11 (or 3.12):
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Upgrade Pip & Install Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. (Optional) Place Real UCI Dataset
Download the official dataset from [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail) (`Online Retail.xlsx` or `online_retail.csv`) and place it inside:
```bash
ShopSense-AI/data/raw/
```
*(If omitted, ShopSense AI automatically starts in full-fidelity Synthetic Demo Mode).*

### 5. Launch Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Automated Testing Suite

ShopSense AI includes comprehensive automated tests built with Pytest covering all mathematical calculations, pipeline steps, and edge cases.

To run the test suite:
```bash
.venv/bin/pytest -v
```

Test coverage includes:
- Column normalization and required column validation.
- Duplicate removal, returns quarantine, and revenue calculation.
- Customer-level RFM aggregation and reference date accuracy.
- Log1p transformation and StandardScaler normalization.
- K-Means cluster fitting, Silhouette calculation, and dynamic segment naming.
- Boolean basket matrix construction and deduplication collapse.
- Mathematical correctness of Apriori Support, Confidence, and Lift on known miniature fixtures.
- FP-Growth vs Apriori consistency.
- Item-Item Cosine Similarity calculation with zero diagonal self-similarity.
- Recommender candidate ranking, exclusion toggles, and cold-start popularity fallback.
- Leakage-safe chronological train/test split.
- Deterministic Precision@K, Recall@K, MAP@K, and NDCG@K scoring.
- Analytical CSV export generation and empty rule handling.

---

## ⚠️ Limitations & Future Roadmap

### Limitations
1. **Implicit Feedback Only**: The UCI dataset lacks negative feedback (thumbs down), product ratings, or clickstream dwell time.
2. **Wholesale Skew**: Wholesale bulk orders create variance in average order values.
3. **No Image Assets**: UCI dataset provides text descriptions only; visual merchandising is simulated.

### Future Enhancements
- Deep Learning Matrix Factorization (Neural Collaborative Filtering / NCF).
- Temporal Sequence Modeling using Transformer-based session recommenders (SASRec).
- Real-time customer lifetime value (CLV) regression models.

---

## 📚 Academic Citations
If referencing this project in academic research or reports, please cite:
```bibtex
@misc{chen2015onlineretail,
  author       = {Chen, Daqing},
  title        = {{Online Retail Dataset}},
  year         = {2015},
  howpublished = {UCI Machine Learning Repository},
  note         = {{DOI}: https://doi.org/10.24432/C5BW33}
}
```
=======

# 🛒 ShopSphere – Modern E-Commerce Platform

ShopSphere is a modern full-stack e-commerce platform designed to deliver a seamless and engaging online shopping experience. The application allows users to browse products, search and filter items, manage their shopping cart, and place orders through a clean and responsive interface.

This project focuses on scalability, performance, and user-friendly design, making it suitable for real-world applications and developer portfolios.

---

# 🚀 Features

## 👤 User Features
- User registration and authentication
- Secure login and logout
- Browse products with images and descriptions
- Search products easily
- Filter products by category
- Add and remove products from cart
- Smooth checkout process
- Order history tracking

## 🛍 Product Features
- Product listings with price and description
- Detailed product pages
- Category-based browsing
- Trending and featured products

## 🛠 Admin Features
- Add new products
- Update product information
- Delete products from the store
- Manage customer orders
- Monitor platform activity

---

# 🧱 Tech Stack

## Frontend
- HTML
- CSS
- JavaScript
- React.js

## Backend
- Node.js
- Express.js

## Database
- MongoDB

## Tools
- Git
- GitHub
- REST APIs
- JWT Authentication

---

# 🎯 Future Improvements

- Payment gateway integration
- Wishlist feature
- Product review and rating system
- AI-based product recommendations
- Order tracking system
- Mobile responsive UI improvements
- Real-time notifications

---

# 👨‍💻 Author

Developed by **Raj Darlami**

If you like this project, consider giving it a ⭐ on GitHub.
>>>>>>> fddae712fb035b4e97637cd8571da41c7c60ab33
