# 🏦 Bank Marketing Term Deposit Classification & Lead Scoring App

**Tech Stack:** `Python 3.11+` • `Scikit-Learn` • `LightGBM` • `XGBoost` • `Streamlit`  
👉 **Live Interactive App:** [Launch Term Deposit Subscription Predictor](https://sujit-term-deposit-subscription-predictor.streamlit.app/)

An end-to-end machine learning classification pipeline and interactive **Streamlit web application** that predicts whether a bank client will subscribe to a term deposit (`yes` / `no`) **prior to placing a marketing call**—enabling call centers to prioritize high-propensity leads and reduce wasted outreach by **87.5%**.

---

## 📌 Key Highlights & Business Impact

* **Leak-Free Pre-Call Scoring:** Excludes post-call `duration` leakage and encapsulates all imputation, encoding, feature selection, and threshold tuning inside a single serialized scikit-learn pipeline (`champion_lgbm_term_deposit_pipeline.joblib`).
* **Strong Generalization on Imbalanced Data:** Evaluated on `41,176` deduplicated records (`88.73%` non-subscribers vs. `11.27%` subscribers), the champion **`LGBMClassifier`** achieved **0.8124 Holdout ROC-AUC** and **0.4685 PR-AUC** (a **4.16× lift** over the `0.1127` random baseline).
* **87.5% Call Volume Reduction:** At the F1-optimal decision threshold (`0.7242`), the model flags **1,030 priority leads** out of `8,236` holdout prospects—capturing **54.1% of all subscribers** while skipping **7,206** low-probability calls.
* **Interactive Capacity-Aware UI:** The Streamlit app (`Term_Deposit_Subscription_Predictor_app.py`) supports dynamic threshold switching (Balanced F1-Optimal, High-Capacity Recall Mode, or Custom Cutoff) with live visual feedback.

---

## 📂 Project Structure

```text
ai_ml_projects/
├── .streamlit/
│   └── config.toml                                     # Dark glassmorphic UI theme configuration
└── Bank_Marketing_Classification_Project/
    ├── Bank_marketing_EDA_on_raw_data.ipynb            # Univariate, bivariate & correlation analysis
    ├── Bank_marketing_Data_Cleaning_and_Modeling.ipynb # Leak-free pipeline, CV tuning & error analysis
    ├── Dynamic_feature_scaler.py                       # Adaptive scaler for linear/distance benchmarks
    ├── Term_Deposit_Subscription_Predictor_app.py      # Production Streamlit lead-scoring web app
    ├── champion_lgbm_term_deposit_pipeline.joblib      # Serialized end-to-end champion pipeline
    ├── bank-marketing-dataset-full.csv                 # Raw UCI Bank Marketing dataset (41,188 rows)
    ├── Project_Summary.ipynb                           # Formatted project report notebook
    ├── Project_Summary.pdf                             # Exported PDF report
    ├── figure_1_eda_summary.png                        # Target imbalance & correlation heatmap
    ├── figure_2_bivariate_drivers.png                  # Key macroeconomic & channel drivers
    ├── figure_3_champion_evaluation.png                # Confusion matrix, ROC, PR & feature importance
    ├── requirements.txt                                # Production runtime dependencies
    └── README.md                                       # Project documentation
```

---

## 📊 Exploratory Data Analysis (EDA) Insights

Univariate, bivariate, and correlation analyses across `41,188` records (`10` numerical and `11` categorical features) uncovered several structural patterns:

1. **Severe Class Imbalance:** `36,548` non-subscribers (**88.73%**) vs. `4,640` subscribers (**11.27%**), motivating stratified splitting, ROC-AUC/PR-AUC metrics, and threshold optimization (`TunedThresholdClassifierCV`).
2. **Data Hygiene & Sentinel Values:** Removed `12` exact duplicates (`41,176` clean records), imputed `< 5%` `"unknown"` categoricals while preserving `"unknown"` in `default` (`20.82%`), and converted `pdays != 999` into a clean binary `was_previously_contacted` indicator.
3. **Target Leakage Prevention:** Dropped `duration` prior to splitting because call length is unknown before dialing.
4. **Macroeconomic & Channel Separation:** Subscription rates rise sharply during low-Euribor (`euribor3m < 1.5%`) and lower-employment windows, as well as among `cellular` contacts and prior campaign respondents (`poutcome = success`).

![Figure 1: Target Class Imbalance Countplot & Correlation Heatmap](figure_1_eda_summary.png)

![Figure 2: Key Bivariate Relationships](figure_2_bivariate_drivers.png)

---

## 🏆 Model Benchmarking & Holdout Evaluation

Ten classifiers—including regularized gradient boosters, bagging ensembles, linear, distance-based, and probabilistic baselines—were benchmarked via **5-fold Stratified Cross-Validation** (`32,940` training rows), followed by `RandomizedSearchCV` and `TunedThresholdClassifierCV(scoring="f1")`.

### Holdout Test Set Performance (`X_test`: 8,236 Clients)

| Finalist Model | Test ROC-AUC | Test F1 | Test Precision | Test Recall | Optimal Threshold | TP | FP | FN | TN | Inference Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **StackingClassifier** | 0.8134 | 0.5132 | 0.4926 | 0.5356 | 0.2715 | 497 | 512 | 431 | 6,796 | 0.8358s |
| **LGBMClassifier (Champion)** | **0.8124** | **0.5128** | **0.4874** | **0.5409** | **0.7242** | **502** | **528** | **426** | **6,780** | **0.4015s** |
| **SoftVotingClassifier** | 0.8123 | 0.5135 | 0.4860 | 0.5442 | 0.4522 | 505 | 534 | 423 | 6,774 | 0.8636s |

**Why `LGBMClassifier` Was Selected as Champion:** It matched the ensemble finalists within `0.0007` F1 while running **2.1× faster (`0.4015s`)** as a single, maintainable pipeline with **zero overfitting** (`+0.013` ROC-AUC gain from CV to holdout).

![Figure 3: Champion LGBMClassifier Evaluation](figure_3_champion_evaluation.png)

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/ai_ml_projects.git
   cd ai_ml_projects/Bank_Marketing_Classification_Project
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app:**
   ```bash
   streamlit run Term_Deposit_Subscription_Predictor_app.py
   ```
