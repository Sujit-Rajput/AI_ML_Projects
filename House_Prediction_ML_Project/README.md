# 🏠 House Price Prediction — End-to-End ML Pipeline & Streamlit App

[![Open in Streamlit](https://streamlit.io)](https://streamlit.app)

🔗 **Live Demo:** [Launch House Price Prediction App](https://sujit-house-prediction.streamlit.app/)

An end-to-end, leakage-free machine learning regression project predicting residential property sale prices (`SalePrice`) on the Ames Housing dataset (`1,460` homes, `80` features), deployed as an interactive **Streamlit** web application.

---

### 📊 Final Model Performance (`Optimized_gbr_xgb_blend`)
Sixteen baseline, hyperparameter-tuned (`RandomizedSearchCV`), and ensemble models were evaluated using 5-fold cross-validation (`CV_R2`, `CV_RMSE`, and `CV_RMSLE`). Evaluating the top 3 CV finalists on the unseen 20% holdout test set (`X_test`) confirmed **`Optimized_gbr_xgb_blend`** (45% tuned `GradientBoostingRegressor` + 55% tuned `XGBRegressor` inside a `log1p`/`expm1` target transformer) as the top performer:

| Model | 5-Fold CV R² | 5-Fold CV RMSE (\$) | 5-Fold CV RMSLE | Holdout Test R² | Holdout Test RMSE (\$) | Holdout Test RMSLE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Optimized_gbr_xgb_blend`** | **`0.8901`** | **`$25,358`** | `0.1189` | **`0.9090`** | **`$26,414`** | **`0.1328`** |
| **`Optimized_XGBRegressor`** | `0.8854` | `$25,916` | `0.1225` | `0.9080` | `$26,563` | `0.1346` |
| **`Optimized_GradientBoostingRegressor`** | `0.8887` | `$25,510` | **`0.1188`** | `0.9053` | `$26,947` | `0.1335` |

---

### 🛠️ Key Engineering Highlights
* **Leakage-Free `scikit-learn` Architecture:** Train/test split (`80/20`) performed prior to all preprocessing; imputation, feature extraction, encoding, feature selection, and scaling are encapsulated inside `Pipeline` objects.
* **Custom Modular Transformers (`custom_transformers.py`):**
  * `extract_features`: Engineers composite real-estate features (`total_SF`, `total_bathroom`, `total_proach_area`, `house_age`, `house_age_remodified`, and binary amenity flags).
  * `SmartFeatureScaler`: Dynamically routes normal features to `StandardScaler`, skewed features (`|skew| > 1.0`) to `PowerTransformer` (Yeo-Johnson), and outlier-heavy features to `RobustScaler`.
* **Error Analysis Insights:** Residual inspection on `X_test` showed that 7 of the 10 largest errors stem from non-standard sales (`SaleCondition = 'Partial'` new builds and `'Family'` transfers) and tree-leaf averaging on the single `$755,000` ultra-luxury outlier (`NoRidge`, `4,316` sq ft).
* **Interactive Streamlit Web App (`House_prediction_app.py`):** Accepts key property inputs while auto-filling remaining features with training-set medians/modes (`streamlit_defaults.pkl`) and displays an estimated sale price with a `±1 RMSLE` valuation range.

---

### 📁 Project Structure
```text
├── House_prediction_app.py              # Interactive Streamlit web application
├── custom_transformers.py               # Modular feature extractor & SmartFeatureScaler
├── house_price_model.pkl                # Serialized end-to-end prediction pipeline
├── streamlit_defaults.pkl               # Baseline medians/modes & category metadata for UI
├── Data_Cleaning_Model_Building.ipynb   # Full modeling, CV tuning, evaluation & error analysis
├── EDA_On_Raw_Data.ipynb                # Exploratory data analysis & visualizations
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Git ignore rules
└── .streamlit/config.toml               # Dark theme & emerald accent configuration
```

---

### 🚀 How to Run Locally
```bash
git clone https://github.com
cd AI_ML_Projects/House_Prediction_ML_Project
pip install -r requirements.txt
streamlit run House_prediction_app.py
```
