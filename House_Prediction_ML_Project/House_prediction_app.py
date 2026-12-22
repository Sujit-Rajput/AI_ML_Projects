import os
import sys

# Get the exact folder where House_prediction_app.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Allow importing custom_transformers.py from this same folder
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from custom_transformers import extract_features, SmartFeatureScaler

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

# Custom dark theme colors: Emerald Green title, button, sliders & radios; Saffron headers; Sky-Blue labels
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    [data-testid="stHeader"] {
        background-color: rgba(14, 17, 23, 0.85);
    }
    /* Main title (st.title -> h1) in vibrant emerald green */
    h1 {
        color: #34D399 !important;
        font-weight: 800 !important;
    }
    /* Column headers (st.subheader -> h2/h3) in warm saffron */
    h2, h3 {
        color: #FF9933 !important;
        font-weight: 700 !important;
    }
    /* Primary Predict button in rich emerald green */
    div.stButton > button[kind="primary"] {
        background-color: #10B981 !important;
        border-color: #10B981 !important;
        color: #06281E !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #059669 !important;
        border-color: #059669 !important;
        color: #FFFFFF !important;
    }
    /* Match inline code badge (Test R² = 0.9090) to dark background */
    code {
        background-color: #1E222D !important;
        color: #7DD3FC !important;
        border: 1px solid #334155 !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
    }
    /* High-contrast soft sky-blue for all widget labels & radio options */
    [data-testid="stWidgetLabel"] p,
    div[role="radiogroup"] label p {
        color: #7DD3FC !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    /* Force ALL nested wrappers inside Selectbox & NumberInput to dark slate */
    [data-testid="stSelectbox"] div,
    [data-testid="stNumberInput"] div,
    [data-testid="stNumberInput"] input {
        background-color: #1E222D !important;
        color: #F8FAFC !important;
        -webkit-text-fill-color: #F8FAFC !important;
        font-weight: 500 !important;
    }
    [data-testid="stSelectbox"] > div > div,
    [data-testid="stNumberInput"] > div {
        border: 1px solid #334155 !important;
        border-radius: 6px !important;
    }
    [data-testid="stSelectbox"] svg {
        fill: #F8FAFC !important;
        color: #F8FAFC !important;
    }
    /* Style the open dropdown popup portal & virtual dropdown list in dark mode */
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] div,
    [data-testid="stSelectboxVirtualDropdown"],
    [data-testid="stSelectboxVirtualDropdown"] div,
    [data-testid="stSelectboxVirtualDropdown"] li,
    ul[role="listbox"],
    li[role="option"] {
        background-color: #1E222D !important;
        color: #F8FAFC !important;
    }
    [data-testid="stSelectboxVirtualDropdown"] li:hover,
    [data-testid="stSelectboxVirtualDropdown"] [aria-selected="true"],
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {
        background-color: #334155 !important;
        color: #7DD3FC !important;
    }
    /* Style the +/- stepper buttons on number inputs to match dark slate */
    button[data-testid="stNumberInputStepDown"],
    button[data-testid="stNumberInputStepUp"] {
        background-color: #1E222D !important;
        color: #7DD3FC !important;
        border-color: #334155 !important;
    }
    /* Top box (st.success -> contains h3): Deep Dark Emerald tint */
    [data-testid="stAlert"]:has(h3),
    [data-testid="stAlert"]:has(h3) > div,
    [data-testid="stAlert"]:has(h3) [data-testid="stAlertContainer"] {
        background-color: #06281E !important;
        border: 1px solid #10B981 !important;
        border-radius: 8px !important;
    }
    [data-testid="stAlert"] h3,
    [data-testid="stAlert"] h3 strong {
        color: #34D399 !important;
    }

    /* Bottom box (st.info -> no h3): Deep Dark Sky-Blue tint */
    [data-testid="stAlert"]:not(:has(h3)),
    [data-testid="stAlert"]:not(:has(h3)) > div,
    [data-testid="stAlert"]:not(:has(h3)) [data-testid="stAlertContainer"] {
        background-color: #0F2338 !important;
        border: 1px solid #38BDF8 !important;
        border-radius: 8px !important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] strong {
        color: #E0F2FE !important;
        font-size: 1rem !important;
    }

    /* Force slider min/max tick numbers to stay permanently visible */
    [data-testid="stSlider"] div {
        color: #CBD5E1 !important;
        opacity: 1 !important;
        font-weight: 600 !important;
    }
    /* Override BaseWeb inline gradient background on Slider track, thumb & value -> Emerald Green */
    div[data-baseweb="slider"] > div > div {
        background: #334155 !important;
    }
    div[data-baseweb="slider"] > div > div > div {
        background: #10B981 !important;
    }
    div[role="slider"] {
        background: #34D399 !important;
        border: 2px solid #0E1117 !important;
        box-shadow: 0 0 0 2px #10B981 !important;
    }
    [data-testid="stSliderThumbValue"] {
        color: #34D399 !important;
        opacity: 1 !important;
        font-weight: 700 !important;
    }
    /* Override native & custom Radio buttons -> Dark Slate + Emerald Green */
    input[type="radio"] {
        accent-color: #10B981 !important;
    }
    [data-testid="stRadio"] label > div:first-child {
        background-color: #1E222D !important;
        border-color: #475569 !important;
    }
    [data-testid="stRadio"] label:has(input:checked) > div:first-child {
        background-color: #10B981 !important;
        border-color: #34D399 !important;
    }
    [data-testid="stRadio"] label:has(input:checked) > div:first-child > div {
        background-color: #0E1117 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_artifacts():
    model_path = os.path.join(BASE_DIR, "house_price_model.pkl")
    meta_path = os.path.join(BASE_DIR, "streamlit_defaults.pkl")
    
    model = joblib.load(model_path)
    meta = joblib.load(meta_path)
    return model, meta

model, meta = load_artifacts()
default_row = meta["default_row"]
cat_options = meta["categorical_options"]
feature_cols = meta["feature_columns"]

st.title("🏠 House Price Prediction App")
st.markdown("Adjust the key property details below to estimate the market sale price using our tuned **GBR + XGBoost Blend** (`Test R² = 0.9090`).")

# Start from baseline median/mode values so all 80 features are populated
user_input = default_row.copy()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📍 Location & Quality")
    user_input["Neighborhood"] = st.selectbox("Neighborhood", cat_options["Neighborhood"], index=cat_options["Neighborhood"].index(default_row["Neighborhood"]))
    user_input["MSSubClass"] = st.selectbox("Dwelling Type (MSSubClass)", cat_options["MSSubClass"], index=cat_options["MSSubClass"].index(default_row["MSSubClass"]))
    user_input["OverallQual"] = st.slider("Overall Material & Finish Quality (1–10)", 1, 10, int(default_row["OverallQual"]))
    user_input["OverallCond"] = st.slider("Overall Condition Rating (1–10)", 1, 10, int(default_row["OverallCond"]))
    user_input["ExterQual"] = st.selectbox("Exterior Quality", ["Po", "Fa", "TA", "Gd", "Ex"], index=["Po", "Fa", "TA", "Gd", "Ex"].index(default_row["ExterQual"]))
    user_input["KitchenQual"] = st.selectbox("Kitchen Quality", ["Po", "Fa", "TA", "Gd", "Ex"], index=["Po", "Fa", "TA", "Gd", "Ex"].index(default_row["KitchenQual"]))

with col2:
    st.subheader("📐 Living & Basement Area (sq ft)")
    user_input["GrLivArea"] = st.number_input("Above-Ground Living Area (sq ft)", 0, 6000, int(default_row["GrLivArea"]), step=50)
    user_input["TotalBsmtSF"] = st.number_input("Total Basement Area (sq ft)", 0, 6000, int(default_row["TotalBsmtSF"]), step=50)
    user_input["1stFlrSF"] = st.number_input("1st Floor Area (sq ft)", 0, 5000, int(default_row["1stFlrSF"]), step=50)
    user_input["2ndFlrSF"] = st.number_input("2nd Floor Area (sq ft)", 0, 3000, int(default_row["2ndFlrSF"]), step=50)
    user_input["LotArea"] = st.number_input("Lot Size (sq ft)", 1000, 100000, int(default_row["LotArea"]), step=500)

    # Full Bathrooms as horizontal radio button
    bath_options = [0, 1, 2, 3, 4]
    default_bath = min(int(default_row["FullBath"]), 4)
    user_input["FullBath"] = st.radio(
        "Full Bathrooms (Above Grade)",
        options=bath_options,
        index=bath_options.index(default_bath),
        horizontal=True,
    )

with col3:
    st.subheader("🚗 Age, Garage & Amenities")
    year_built = st.slider("Year Built", 1872, 2010, int(default_row["YearBuilt"]))
    user_input["YearBuilt"] = year_built

    # Remodeled radio button first (default = No)
    remodel_choice = st.radio(
        "Remodeled?",
        options=["Yes", "No"],
        index=1,
        horizontal=True,
    )

    if remodel_choice == "Yes":
        default_remod = max(year_built, int(default_row["YearRemodAdd"]))
        user_input["YearRemodAdd"] = st.slider(
            "Year Remodeled",
            min_value=min(year_built, 2009),
            max_value=2010,
            value=default_remod,
        )
    else:
        user_input["YearRemodAdd"] = year_built

    # Garage Capacity as horizontal radio button (default = 0)
    garage_cars = st.radio(
        "Garage Capacity (Cars)",
        options=[0, 1, 2, 3, 4],
        index=0,
        horizontal=True,
    )
    user_input["GarageCars"] = garage_cars

    # Show Garage Area only when Garage Capacity is not 0
    if garage_cars > 0:
        user_input["GarageArea"] = st.number_input(
            "Garage Area (sq ft)",
            min_value=100,
            max_value=1500,
            value=garage_cars * 240,
            step=25,
        )
    else:
        user_input["GarageArea"] = 0

    # Number of Fireplaces as horizontal radio button
    fireplace_options = [0, 1, 2, 3]
    default_fireplaces = min(int(default_row["Fireplaces"]), 3)
    user_input["Fireplaces"] = st.radio(
        "Number of Fireplaces",
        options=fireplace_options,
        index=fireplace_options.index(default_fireplaces),
        horizontal=True,
    )

    # Central Air Conditioning as horizontal radio button mapped back to "Y" / "N"
    ac_choice = st.radio(
        "Central Air Conditioning",
        options=["Yes", "No"],
        index=0 if default_row["CentralAir"] == "Y" else 1,
        horizontal=True,
    )
    user_input["CentralAir"] = "Y" if ac_choice == "Yes" else "N"

st.divider()

if st.button("💰 Predict House Price", type="primary", use_container_width=True):
    input_df = pd.DataFrame([user_input])[feature_cols]
    for col in feature_cols:
        if col in cat_options:
            input_df[col] = input_df[col].astype(str)
        else:
            input_df[col] = pd.to_numeric(input_df[col])

    predicted_price = max(0.0, float(model.predict(input_df)[0]))
    low_est = predicted_price * np.exp(-0.1328)
    high_est = predicted_price * np.exp(0.1328)

    st.success(f"### Estimated Sale Price: **${predicted_price:,.2f}**")
    st.info(f"📊 Typical Valuation Range (±1 RMSLE): **\\${low_est:,.0f} – \\${high_est:,.0f}**  |  Overall Test RMSE: ±\\$26,414")
