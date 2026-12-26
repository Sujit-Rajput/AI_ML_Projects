# 🛒 Wholesale Customer Segmentation & Persona Predictor

**Tech Stack:** `Python 3.11+` • `Scikit-Learn` • `SciPy` • `Pandas` • `Seaborn` • `Streamlit`  
👉 **Live Interactive App:** [Launch Wholesale Customer Segmentation Predictor](https://wholesale-customers-clustering.streamlit.app/)

An end-to-end unsupervised machine learning pipeline and interactive **Streamlit web application** that segments B2B wholesale clients into actionable customer personas based on annual product expenditure, sales channel, and geographic region—enabling commercial teams to tailor volume rebates, cold-chain logistics, and cross-selling campaigns.

---

## 📌 Key Highlights & Business Impact

* **Leak-Free End-to-End Pipeline:** Encapsulates nominal category encoding (`OneHotEncoder(drop='if_binary')`) and skewness-aware standardization (`PowerTransformer(method='yeo-johnson', standardize=True)`) alongside `KMeans` inside a single serialized artifact (`segmentation_model.joblib`).
* **Multi-Paradigm Model Benchmarking:** Evaluated three distinct clustering families—**K-Means** (Centroid-Based), **Agglomerative Hierarchical Clustering** (Connectivity-Based), and **DBSCAN** (Density-Based)—validated across the **Elbow Method**, **Silhouette Score**, **Davies-Bouldin Index**, and **Ward Linkage Dendrogram**.
* **Three Actionable B2B Personas:** Segmented `440` wholesale clients into **Retail & Supermarket Buyers (`34.8%`)**, **High-Volume Horeca / Bulk Fresh Buyers (`20.9%`)**, and **Small / Budget Horeca Buyers (`44.3%`)** with clear median expenditure benchmarks.
* **Interactive Dynamic-Theme UI:** The Streamlit app (`Wholesale_customers_app.py`) classifies new clients in real time, shifts its blue-shade UI theme dynamically based on the predicted segment, and plots the client's live position in **2D PCA space**.

---

## 📂 Project Structure

```text
ai_ml_projects/
└── Wholesale_Customer_Segmentation/
    ├── Wholesale_customers_EDA.ipynb          # Univariate, bivariate & correlation analysis
    ├── Wholesale_customers_Clustering.ipynb   # Preprocessing, Elbow/Silhouette/Dendrogram & clustering
    ├── Wholesale_customers_app.py             # Interactive Streamlit persona predictor web app
    ├── segmentation_model.joblib              # Serialized Pipeline, PCA & reference cluster artifacts
    ├── Wholesale_customers_data.csv           # Raw UCI Wholesale Customers dataset (440 rows)
    ├── requirements.txt                       # Production runtime dependencies
    └── README.md                              # Project documentation
```

---

## 📊 Exploratory Data Analysis (EDA) Insights

Univariate, bivariate, and correlation analyses across `440` wholesale accounts (`6` continuous spending features and `2` categorical attributes, `0` nulls, `0` duplicates) revealed four core structural patterns:

1. **Nominal Category Identification:** `Channel` (`1` = Horeca: Hotel/Restaurant/Café [`67.7%`]; `2` = Retail [`32.3%`]) and `Region` (`1` = Lisbon [`17.5%`]; `2` = Oporto [`10.7%`]; `3` = Other Region [`71.8%`]) are stored as integers in the raw CSV and explicitly cast to strings before One-Hot Encoding (`drop='if_binary'`) to prevent artificial Euclidean distance bias.
2. **Severe Right-Skewness & Upper-Tail Spenders:** All 6 continuous spending features (`Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`) exhibit strong right skewness and extreme outliers (`Q3 + 3.0 * IQR`), requiring **Yeo-Johnson power transformation** prior to distance-based clustering and **median** expenditure for cluster profiling.
3. **Channel vs. Region Purchasing Separation:** `Channel` strongly differentiates product mix—Horeca accounts spend heavily on `Fresh` and `Frozen`, whereas Retail accounts dominate `Grocery`, `Milk`, and `Detergents_Paper`. Spending remains uniform across `Region`.
4. **Retail-Goods Correlation Cluster:** Strong positive correlations link `Grocery` & `Detergents_Paper` (`r = 0.92`), `Milk` & `Grocery` (`r = 0.73`), and `Milk` & `Detergents_Paper` (`r = 0.66`), while `Fresh` and `Frozen` vary independently.

---

## 🏆 Optimal Cluster Selection & Model Benchmarking

### Determining Optimal Clusters (k = 3)
* **Elbow Method:** Steepest drop in inertia occurs between k = 2 (≈ 2,050) and k = 3 (≈ 1,750), forming a visible bend before flattening.
* **Silhouette Score:** k = 2 (≈ 0.283) and k = 3 (≈ 0.225) preserve strong cluster cohesion and separation, while k ≥ 5 drops below 0.165.
* **Ward Dendrogram:** Cutting at Euclidean distance y = 20 divides the hierarchy into 3 natural branches.

### Clustering Model Comparison (`440` Clients)

| Model | Key Parameters | Clusters Found | Silhouette Score *(Higher = Better)* | Davies-Bouldin Index *(Lower = Better)* | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **K-Means (Champion)** | `n_clusters=3, n_init=10` | **3** (`153 / 92 / 195`) | **0.225** | **1.475** | **Champion Model** — Balanced segments, linear scalability, and native `.predict()` for real-time scoring. |
| **Hierarchical (Ward)** | `n_clusters=3, linkage='ward'` | **3** (`158 / 216 / 66`) | **0.229** | **1.401** | **Runner-Up** — Marginally tighter metrics, but lacks `.predict()` for new clients and scales at O(n²). |
| **DBSCAN** | `eps=1.4, min_samples=5` | **5** + Noise (`-1`: `90`) | `-0.061` *(excl. noise)* | `1.684` | **Outlier Detector Only** — Isolates `90` extreme buyers as noise (`-1`), but one-hot `Region` flags fragment dense groups. |

---

## 🎯 Customer Segment Personas & Actionable Strategy (K-Means, k = 3)

| Customer Persona | Client Count | Dominant Channel | Median Spending Profile | Commercial Strategy |
| :--- | :---: | :---: | :--- | :--- |
| **Cluster 0 — Retail & Supermarket Buyers** | **153** (`34.8%`) | **82.4% Retail** | High `Grocery` (`12,144`), `Milk` (`7,779`), `Detergents_Paper` (`5,162`); low `Fresh` (`4,822`) | Volume-tiered rebates, bulk pallet pricing, and automated restocking contracts. |
| **Cluster 1 — High-Volume Horeca / Bulk Fresh** | **92** (`20.9%`) | **84.8% Horeca** | High `Fresh` (`20,838`), `Frozen` (`5,729`), `Delicassen` (`2,244`); low `Detergents_Paper` (`723`) | Dedicated account managers, priority morning cold-chain slots, and fresh + frozen bundles. |
| **Cluster 2 — Small / Budget Horeca Buyers** | **195** (`44.3%`) | **99.0% Horeca** | Moderate `Fresh` (`7,864`); lowest spend across all secondary categories | Cross-sell starter bundles on `Frozen` and `Delicassen` items to grow basket size. |

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/ai_ml_projects.git
   cd ai_ml_projects/Wholesale_Customer_Segmentation
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app:**
   ```bash
   streamlit run Wholesale_customers_app.py
   ```
