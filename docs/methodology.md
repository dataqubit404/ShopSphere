# ShopSense AI — Theoretical & Mathematical Methodology

This document outlines the theoretical foundations, mathematical formulations, algorithmic workflows, and empirical validation protocols implemented in **ShopSense AI**.

---

## 1. Data Cleaning & Transaction Quality Policies

Historical transactional logs from transactional databases often contain artifacts such as administrative write-offs, credit notes, guest sessions, and duplicate line items. ShopSense AI implements an auditable multi-stage data hygiene pipeline.

### 1.1 Revenue Formulation
The net line revenue $R_i$ for a transaction line $i$ is formulated under the documented purchase policy:
$$R_i = Q_i \cdot P_i \quad \forall \; Q_i > 0, \; P_i > 0$$
where $Q_i$ denotes the purchased `Quantity` and $P_i$ denotes the `UnitPrice`.

### 1.2 Cancellation & Return Isolation
Transactions flagged with an `InvoiceNo` starting with character `'C'` or `'c'`, or lines where $Q_i < 0$, represent product returns or invoice cancellations. 
- **Policy**: These records are strictly excluded from positive purchase modeling (RFM, Market Basket, and Recommenders) and are quarantined into a dedicated audit DataFrame.
- **Rationale**: Treating returns as positive transactions inflates purchase frequency and corrupts co-occurrence metrics; subtracting them naively without line-matching distorts temporal baskets.

### 1.3 Identity Management
Transactions lacking a verified `CustomerID` (e.g. guest checkouts) are retained for aggregate market-basket co-occurrence patterns (since the basket co-occurrence remains valid within `InvoiceNo`), but are strictly excluded from customer-level RFM modeling and personalized collaborative filtering.

---

## 2. Customer Segmentation: RFM Feature Engineering & K-Means

### 2.1 RFM Mathematical Formulation
For a customer $u \in \mathcal{U}$ with transaction history $\mathcal{T}_u = \{(t_{u,1}, \text{inv}_{u,1}, R_{u,1}), \dots, (t_{u,n}, \text{inv}_{u,n}, R_{u,n})\}$, and dataset reference date $T_{\text{ref}} = \max_{i} (t_i) + 1 \text{ day}$:

1. **Recency ($R_u$)**:
   $$R_u = \frac{T_{\text{ref}} - \max_{j} (t_{u,j})}{86400 \text{ seconds}}$$
2. **Frequency ($F_u$)**:
   $$F_u = |\text{Unique Invoices}(\mathcal{T}_u)|$$
3. **Monetary ($M_u$)**:
   $$M_u = \sum_{j=1}^{|\mathcal{T}_u|} R_{u,j}$$
4. **Average Order Value ($\text{AOV}_u$)**:
   $$\text{AOV}_u = \frac{M_u}{F_u}$$

### 2.2 Distribution Normalization & Feature Scaling
E-commerce purchase distributions exhibit heavy right-tails (Pareto principle). To prevent extreme monetary or frequency outliers from dominating Euclidean distance calculations in K-Means:
1. **Logarithmic Stabilization**:
   $$x' = \ln(1 + x) \quad \forall x \in \{R_u, F_u, M_u\}$$
2. **Standard Z-Score Standardization**:
   $$z = \frac{x' - \mu_{x'}}{\sigma_{x'}}$$
   where $\mu_{x'}$ and $\sigma_{x'}$ denote the empirical mean and standard deviation.

### 2.3 K-Means Optimization
K-Means partitions $N$ customer feature vectors $\{\mathbf{z}_1, \dots, \mathbf{z}_N\} \subset \mathbb{R}^D$ into $K$ disjoint clusters $\mathcal{C} = \{C_1, \dots, C_K\}$ by minimizing the within-cluster sum of squares (**Inertia**):
$$\mathcal{J}(\mathcal{C}) = \sum_{k=1}^K \sum_{\mathbf{z}_i \in C_k} \|\mathbf{z}_i - \boldsymbol{\mu}_k\|_2^2$$
where $\boldsymbol{\mu}_k = \frac{1}{|C_k|} \sum_{\mathbf{z}_i \in C_k} \mathbf{z}_i$ represents the centroid of cluster $C_k$.

### 2.4 Model Validation: Silhouette Coefficient
For each point $i \in C_k$:
- $a(i) = \frac{1}{|C_k| - 1} \sum_{j \in C_k, j \neq i} \|\mathbf{z}_i - \mathbf{z}_j\|$ (mean intra-cluster distance)
- $b(i) = \min_{m \neq k} \frac{1}{|C_m|} \sum_{j \in C_m} \|\mathbf{z}_i - \mathbf{z}_j\|$ (mean nearest-cluster distance)
- Individual Silhouette score:
  $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1]$$
- Global Silhouette Score: $S = \frac{1}{N} \sum_{i=1}^N s(i)$.

---

## 3. Market Basket Analysis: Association Rule Mining

### 3.1 Transaction Matrix Formulation
Let $\mathcal{I} = \{i_1, i_2, \dots, i_M\}$ be the universe of eligible products, and $\mathcal{D} = \{B_1, B_2, \dots, B_T\}$ be the set of distinct invoice baskets.
The binary matrix $\mathbf{X} \in \{0, 1\}^{T \times M}$ is defined as:
$$X_{t, m} = \begin{cases} 1 & \text{if product } i_m \in B_t \\ 0 & \text{otherwise} \end{cases}$$
Duplicate purchase lines within the same invoice are collapsed to $1$.

### 3.2 Apriori Principle (Downward Closure)
If an itemset $I \subseteq \mathcal{I}$ is frequent ($\text{Support}(I) \ge \text{minsup}$), then all non-empty subsets $I' \subset I$ must also be frequent. Conversely, if $I'$ is infrequent, any superset $I \supset I'$ cannot be frequent and is pruned.

### 3.3 Rule Quality Metrics
For a directed association rule $A \rightarrow B$ where $A, B \subset \mathcal{I}$ and $A \cap B = \emptyset$:
1. **Support**:
   $$\text{Support}(A \rightarrow B) = P(A \cup B) = \frac{|\{t \in \mathcal{D} \mid A \cup B \subseteq B_t\}|}{|\mathcal{D}|}$$
2. **Confidence**:
   $$\text{Confidence}(A \rightarrow B) = P(B \mid A) = \frac{\text{Support}(A \cup B)}{\text{Support}(A)}$$
3. **Lift**:
   $$\text{Lift}(A \rightarrow B) = \frac{P(B \mid A)}{P(B)} = \frac{\text{Support}(A \cup B)}{\text{Support}(A) \cdot \text{Support}(B)}$$
   - $\text{Lift} > 1$: Positive association (complementary products).
   - $\text{Lift} = 1$: Statistical independence.
   - $\text{Lift} < 1$: Negative association (substitute goods).
4. **Leverage**:
   $$\text{Leverage}(A \rightarrow B) = \text{Support}(A \cup B) - \text{Support}(A) \cdot \text{Support}(B)$$
5. **Conviction**:
   $$\text{Conviction}(A \rightarrow B) = \frac{1 - \text{Support}(B)}{1 - \text{Confidence}(A \rightarrow B)}$$

---

## 4. Personalized Hybrid Recommendation Engine

### 4.1 Item-Based Collaborative Filtering
Let $\mathbf{V} \in \mathbb{R}^{U \times M}$ be the customer-product interaction matrix, where $V_{u, m} = \ln(1 + \text{Quantity}_{u, m})$.
The item vector for product $j$ is $\mathbf{v}_j = [V_{1, j}, V_{2, j}, \dots, V_{U, j}]^T$.
The similarity between items $i$ and $j$ is computed using **Cosine Similarity**:
$$\text{Sim}(i, j) = \begin{cases} \frac{\mathbf{v}_i \cdot \mathbf{v}_j}{\|\mathbf{v}_i\|_2 \|\mathbf{v}_j\|_2} & \text{if } i \neq j \\ 0.0 & \text{if } i = j \text{ (zero self-similarity)} \end{cases}$$

For user $u$ with historical item set $\mathcal{H}_u$:
$$\text{Score}_{\text{CF}}(u, j) = \frac{\sum_{i \in \mathcal{H}_u} \text{Sim}(i, j)}{|\mathcal{H}_u|}$$

### 4.2 Association-Rule Recommender Signal
For all rules $A \rightarrow j$ where $A \cap \mathcal{H}_u \neq \emptyset$:
$$\text{Score}_{\text{AR}}(u, j) = \max_{A \rightarrow j} \left( 0.70 \cdot \text{Confidence}(A \rightarrow j) + 0.30 \cdot \min\left(1.0, \frac{\text{Lift}(A \rightarrow j)}{5.0}\right) \right)$$

### 4.3 Popularity Baseline Signal
Let $C_j$ be the total purchase count of product $j$ in the training period:
$$\text{Score}_{\text{Pop}}(j) = \frac{C_j}{\max_{m} C_m}$$

### 4.4 Candidate Blended Score
For candidate items $j \notin \mathcal{H}_u$ (with optional reorder toggle):
$$\text{Score}_{\text{Hybrid}}(u, j) = w_{\text{cf}} \cdot \text{Score}_{\text{CF}}(u, j) + w_{\text{ar}} \cdot \text{Score}_{\text{AR}}(u, j) + w_{\text{pop}} \cdot \text{Score}_{\text{Pop}}(j)$$
where $w_{\text{cf}} + w_{\text{ar}} + w_{\text{pop}} = 1.0$.

---

## 5. Offline Chronological Holdout Evaluation Protocol

### 5.1 Temporal Split (Preventing Data Leakage)
Transactions are ordered by timestamp $t$:
$$\mathcal{D}_{\text{train}} = \{d \in \mathcal{D} \mid t_d \le T_{\text{cutoff}}\}, \quad \mathcal{D}_{\text{test}} = \{d \in \mathcal{D} \mid t_d > T_{\text{cutoff}}\}$$
where $T_{\text{cutoff}}$ marks the 80th percentile timestamp. 
Models (CF similarities, association rules, popularity ranks) are fitted **strictly on $\mathcal{D}_{\text{train}}$**.

### 5.2 Evaluation Metrics
For an active evaluation customer $u$ with ground-truth test purchases $\mathcal{Y}_u$ and top-$K$ ranked recommendations $\hat{\mathcal{Y}}_{u, K} = (\hat{y}_1, \dots, \hat{y}_K)$:

1. **Precision@K**:
   $$\text{Precision@K}(u) = \frac{|\hat{\mathcal{Y}}_{u, K} \cap \mathcal{Y}_u|}{K}$$
2. **Recall@K**:
   $$\text{Recall@K}(u) = \frac{|\hat{\mathcal{Y}}_{u, K} \cap \mathcal{Y}_u|}{|\mathcal{Y}_u|}$$
3. **Average Precision @ K (AP@K)**:
   $$\text{AP@K}(u) = \frac{1}{\min(K, |\mathcal{Y}_u|)} \sum_{k=1}^K \text{Precision@k}(u) \cdot \mathbb{I}(\hat{y}_k \in \mathcal{Y}_u)$$
4. **Normalized Discounted Cumulative Gain (NDCG@K)**:
   $$\text{DCG@K}(u) = \sum_{k=1}^K \frac{\mathbb{I}(\hat{y}_k \in \mathcal{Y}_u)}{\log_2(k + 1)}, \quad \text{IDCG@K}(u) = \sum_{i=1}^{\min(K, |\mathcal{Y}_u|)} \frac{1}{\log_2(i + 1)}$$
   $$\text{NDCG@K}(u) = \frac{\text{DCG@K}(u)}{\text{IDCG@K}(u)}$$
5. **Catalog Coverage**:
   $$\text{Coverage@K} = \frac{|\bigcup_{u \in \mathcal{U}_{\text{test}}} \hat{\mathcal{Y}}_{u, K}|}{|\mathcal{I}_{\text{catalog}}|}$$
