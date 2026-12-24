from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

# ==============================================================================
# 1. PAGE CONFIG & CLASSY DARK-SLATE GLASSMORPHIC THEME
# ==============================================================================
st.set_page_config(
    page_title="Term Deposit Subscription Predictor",
    page_icon="🏦",
    layout="wide"
)
if "submitted" not in st.session_state:
    st.session_state.submitted = False
if "pred_tier" not in st.session_state:
    st.session_state.pred_tier = "neutral"

st.markdown("""
<style>
  /* Base typography & glassmorphic card styling */
  .stApp {
      color: #f8fafc;
      transition: background 0.6s ease-in-out;
  }
  div[data-testid="stVerticalBlockBorderWrapper"] {
      background: rgba(30, 41, 59, 0.68) !important;
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border: 1px solid rgba(148, 163, 184, 0.18) !important;
      border-radius: 14px !important;
      box-shadow: 0 8px 32px rgba(0, 0, 0, 0.28);
      transition: all 0.35s ease;
  }

  /* Hero Header Banner */
  .header-banner {
      background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 41, 59, 0.85) 100%);
      border: 1px solid rgba(16, 185, 129, 0.35);
      padding: 1.6rem 2rem;
      border-radius: 16px;
      margin-bottom: 1.25rem;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
  }
  .header-banner h1 {
      margin: 0;
      font-size: 1.95rem;
      font-weight: 700;
      background: linear-gradient(90deg, #ffffff 0%, #6ee7b7 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
  }
  .header-banner p {
      margin: 0.4rem 0 0 0;
      color: #94a3b8;
      font-size: 0.95rem;
  }
  .badge-row {
      margin-top: 0.9rem;
      display: flex;
      gap: 0.6rem;
      flex-wrap: wrap;
  }
  .kpi-badge {
      background: rgba(16, 185, 129, 0.12);
      border: 1px solid rgba(16, 185, 129, 0.35);
      padding: 0.25rem 0.8rem;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
      color: #a7f3d0;
  }

  /* Primary Predict Button */
  div.stButton > button[kind="primary"] {
      background: linear-gradient(90deg, #059669 0%, #10b981 100%) !important;
      border: none !important;
      color: #ffffff !important;
      font-weight: 700 !important;
      font-size: 1.05rem !important;
      padding: 0.7rem 1.5rem !important;
      border-radius: 12px !important;
      box-shadow: 0 4px 20px rgba(16, 185, 129, 0.35) !important;
      transition: transform 0.15s ease, box-shadow 0.2s ease !important;
  }
  div.stButton > button[kind="primary"]:hover {
      transform: translateY(-1px);
      box-shadow: 0 6px 26px rgba(16, 185, 129, 0.55) !important;
  }

  /* Dynamic Result Verdict Cards */
  .result-card {
      padding: 1.35rem 1.6rem;
      border-radius: 14px;
      border-left: 6px solid;
      backdrop-filter: blur(10px);
  }
  .result-high {
      background: rgba(6, 78, 59, 0.55);
      border-color: #10b981;
      color: #ecfdf5;
  }
  .result-warm {
      background: rgba(120, 53, 15, 0.55);
      border-color: #f59e0b;
      color: #fffbeb;
  }
  .result-low {
      background: rgba(127, 29, 29, 0.55);
      border-color: #ef4444;
      color: #fef2f2;
  }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. MODEL LOADING, SESSION STATE & CONSTANTS
# ==============================================================================
if "submitted" not in st.session_state:
    st.session_state.submitted = False

MARKET_PRESETS = {
    "Low-Rate Recovery (2010 — High Conversion)": (0.884, 5017.5, -1.8, 92.893, -46.2),
    "Moderate Transition (Early 2009)": (1.405, 5099.1, -1.8, 92.893, -46.2),
    "High-Rate Peak (2008 — Low Conversion)": (4.857, 5191.0, 1.1, 93.994, -36.4),
}

MODEL_PATH = Path(__file__).parent / "champion_lgbm_term_deposit_pipeline.joblib"

@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)

def build_feature_row(
    age: int,
    contact: str,
    month: str,
    day_of_week: str,
    campaign: int,
    poutcome: str,
    was_prev: int,
    euribor3m: float,
    nr_employed: float,
    emp_var_rate: float,
    cons_price_idx: float,
    cons_conf_idx: float,
) -> pd.DataFrame:
    """Constructs the exact 19-column input schema expected by the pipeline."""
    return pd.DataFrame([{
        "age": age,
        "job": "admin.",                  # Dropped by SelectFromModel inside pipeline
        "marital": "married",             # Dropped by SelectFromModel
        "education": "university.degree", # Dropped by SelectFromModel
        "default": "no",                  # Dropped by SelectFromModel
        "housing": "yes",                 # Dropped by SelectFromModel
        "loan": "no",                     # Dropped by SelectFromModel
        "contact": contact,
        "month": month,
        "day_of_week": day_of_week,
        "campaign": int(campaign),
        "previous": 1 if was_prev else 0, # Dropped by SelectFromModel
        "poutcome": poutcome,
        "emp.var.rate": emp_var_rate,
        "cons.price.idx": cons_price_idx,
        "cons.conf.idx": cons_conf_idx,
        "euribor3m": euribor3m,
        "nr.employed": nr_employed,
        "was_previously_contacted": was_prev,
    }])

model = load_pipeline()
optimal_threshold = float(getattr(model, "best_threshold_", 0.7242))

# ==============================================================================
# 3. HEADER BANNER
# ==============================================================================
st.markdown(f"""
<div class="header-banner">
    <h1>🏦 Term Deposit Subscription Predictor</h1>
    <p>Pre-call outbound lead prioritization powered by a calibrated LightGBM pipeline.</p>
    <div class="badge-row">
        <span class="kpi-badge">Champion: LGBMClassifier</span>
        <span class="kpi-badge">Test ROC-AUC: 0.8124</span>
        <span class="kpi-badge">PR-AUC Lift: 4.16×</span>
        <span class="kpi-badge">Optimal F1 Cutoff: {optimal_threshold:.2%}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# 4. TOP CAMPAIGN STRATEGY BAR
# ==============================================================================
with st.container(border=True):
    st.markdown("#### ⚙️ Campaign Strategy & Decision Cutoff")
    strat_col1, strat_col2 = st.columns([2.2, 1])

    with strat_col1:
        with st.container(key="strategy_box"):
            strategy = st.radio(
                "Call-Center Capacity Mode",
                options=["Balanced F1-Optimal (Default)", "High Capacity (Maximize Recall)", "Custom Threshold"],
                index=0,
                horizontal=True
            )

    with strat_col2:
        if strategy == "Balanced F1-Optimal (Default)":
            active_threshold = optimal_threshold
            st.metric("Active Threshold (High Precision)", f"{active_threshold:.2%}", delta="48.7% Precision")
        elif strategy == "High Capacity (Maximize Recall)":
            active_threshold = 0.35
            st.metric("Active Threshold (High Recall)", f"{active_threshold:.2%}", delta="Broader Lead Capture", delta_color="off")
        else:
            active_threshold = st.slider("Custom Decision Threshold", 0.05, 0.95, optimal_threshold, 0.01)

# ==============================================================================
# 5. MAIN INPUT CARDS (Every Required Field Starts Empty & Highlights if Missing)
# ==============================================================================
col1, col2 = st.columns(2, gap="medium")

with col1:
    with st.container(border=True):
        st.markdown("#### 📞 Campaign & Client History")

        c1_sub1, c1_sub2 = st.columns(2)
        with c1_sub1:
            with st.container(key="contact_box"):
                contact = st.radio(
                    "Contact Channel *",
                    ["cellular", "telephone"],
                    index=None,
                    horizontal=True
                )
            if st.session_state.submitted and contact is None:
                st.markdown("<span style='color:#fca5a5; font-size:0.8rem; font-weight:600;'>⚠ Select contact channel</span>", unsafe_allow_html=True)

        with c1_sub2:
            with st.container(key="poutcome_box"):
                poutcome = st.radio(
                    "Previous Outcome *",
                    ["nonexistent", "failure", "success"],
                    index=None,
                    horizontal=True
                )
            if st.session_state.submitted and poutcome is None:
                st.markdown("<span style='color:#fca5a5; font-size:0.8rem; font-weight:600;'>⚠ Select previous outcome</span>", unsafe_allow_html=True)

        if poutcome is None:
            was_prev = None
            st.markdown(
                "<span style='font-size:0.85rem; color:#94a3b8; font-weight:600;'>"
                "● Auto-derived Prior Contact Flag: Waiting for Previous Outcome...</span>",
                unsafe_allow_html=True
            )
        else:
            was_prev = 0 if poutcome == "nonexistent" else 1
            badge_color = "#34d399" if was_prev == 1 else "#94a3b8"
            st.markdown(
                f"<span style='font-size:0.85rem; color:{badge_color}; font-weight:600;'>"
                f"● Auto-derived Prior Contact Flag: {'Yes (1)' if was_prev == 1 else 'No (0)'}</span>",
                unsafe_allow_html=True
            )

        d1, d2 = st.columns(2)
        with d1:
            with st.container(key="month_box"):
                month = st.selectbox(
                    "Last Contacted Month *",
                    ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
                    index=None,
                    placeholder="Please select..."
                )
            if st.session_state.submitted and month is None:
                st.markdown("<span style='color:#fca5a5; font-size:0.8rem; font-weight:600;'>⚠ Please select a month</span>", unsafe_allow_html=True)

        with d2:
            with st.container(key="day_box"):
                day_of_week = st.selectbox(
                    "Last Contacted Day *",
                    ["mon", "tue", "wed", "thu", "fri"],
                    index=None,
                    placeholder="Please select..."
                )
            if st.session_state.submitted and day_of_week is None:
                st.markdown("<span style='color:#fca5a5; font-size:0.8rem; font-weight:600;'>⚠ Please select a day</span>", unsafe_allow_html=True)

        n1, n2 = st.columns(2)
        with n1:
            with st.container(key="campaign_box"):
                campaign = st.number_input(
                    "Contacts (Current Campaign) *",
                    min_value=1,
                    max_value=50,
                    value=None,
                    step=1,
                    placeholder="e.g., 1"
                )
            if st.session_state.submitted and campaign is None:
                st.markdown("<span style='color:#fca5a5; font-size:0.8rem; font-weight:600;'>⚠ Enter contact count</span>", unsafe_allow_html=True)

        with n2:
            age = st.slider("Client Age", min_value=18, max_value=100, value=18)

with col2:
    with st.container(border=True):
        st.markdown("#### 📈 Macroeconomic Indicators")
        with st.container(key="regime_box"):
            regime = st.selectbox(
                "Economic Environment (Dataset Market Regime) *",
                options=[*MARKET_PRESETS.keys(), "Custom Manual Input (2008–2010 Scale)"],
                index=None,
                placeholder="Please select market regime..."
            )
        if st.session_state.submitted and regime is None:
            st.markdown("<span style='color:#fca5a5; font-size:0.8rem; font-weight:600;'>⚠ Please select an economic environment</span>", unsafe_allow_html=True)

        euribor3m = nr_employed = emp_var_rate = cons_price_idx = cons_conf_idx = None

        if regime is None:
            st.info("Select a preset market regime above—or choose **Custom Manual Input**—to populate macroeconomic indicators.")
        elif regime != "Custom Manual Input (2008–2010 Scale)":
            euribor3m, nr_employed, emp_var_rate, cons_price_idx, cons_conf_idx = MARKET_PRESETS[regime]
            m1, m2, m3 = st.columns(3)
            m1.metric("Euribor 3M", f"{euribor3m:.3f}%")
            m2.metric("Employed", f"{nr_employed:.1f}k")
            m3.metric("Emp. Var. Rate", f"{emp_var_rate:.1f}")

            m4, m5 = st.columns(2)
            m4.metric("Consumer Price Index", f"{cons_price_idx:.3f}")
            m5.metric("Consumer Confidence", f"{cons_conf_idx:.1f}")
        else:
            r1, r2 = st.columns(2)
            with r1:
                with st.container(key="euribor_box"):
                    euribor3m = st.number_input("Euribor 3-Month Rate (%) *", min_value=0.634, max_value=5.045, value=None, step=0.005, format="%.3f", placeholder="0.634 – 5.045")
                if st.session_state.submitted and euribor3m is None:
                    st.markdown("<span style='color:#fca5a5; font-size:0.8rem; font-weight:600;'>⚠ Required</span>", unsafe_allow_html=True)

                with st.container(key="empvar_box"):
                    emp_var_rate = st.number_input("Employment Variation Rate *", min_value=-3.4, max_value=1.4, value=None, step=0.1, format="%.1f", placeholder="-3.4 – 1.4")
                if st.session_state.submitted and emp_var_rate is None:
                    st.markdown("<span style='color:#fca5a5; font-size:0.8rem; font-weight:600;'>⚠ Required</span>", unsafe_allow_html=True)

                with st.container(key="cci_box"):
                    cons_conf_idx = st.number_input("Consumer Confidence (CCI) *", min_value=-50.8, max_value=-26.9, value=None, step=0.1, format="%.1f", placeholder="-50.8 – -26.9")
                if st.session_state.submitted and cons_conf_idx is None:
                    st.markdown("<span style='color:#fca5a5; font-size:0.8rem; font-weight:600;'>⚠ Required</span>", unsafe_allow_html=True)

            with r2:
                with st.container(key="nremp_box"):
                    nr_employed = st.number_input("Employed (Quarterly, k) *", min_value=4963.6, max_value=5228.1, value=None, step=1.0, format="%.1f", placeholder="4963.6 – 5228.1")
                if st.session_state.submitted and nr_employed is None:
                    st.markdown("<span style='color:#fca5a5; font-size:0.8rem; font-weight:600;'>⚠ Required</span>", unsafe_allow_html=True)

                with st.container(key="cpi_box"):
                    cons_price_idx = st.number_input("Consumer Price Index (CPI) *", min_value=92.201, max_value=94.767, value=None, step=0.01, format="%.3f", placeholder="92.201 – 94.767")
                if st.session_state.submitted and cons_price_idx is None:
                    st.markdown("<span style='color:#fca5a5; font-size:0.8rem; font-weight:600;'>⚠ Required</span>", unsafe_allow_html=True)

# ==============================================================================
# 6. DYNAMIC BACKGROUND & INPUT VALIDATION CSS
# ==============================================================================
# Dynamic full-page ambient gradient based on Prediction vs. Cutoff tier
bg_gradients = {
    "neutral": "radial-gradient(circle at 15% 15%, #1e293b 0%, #0f172a 55%, #090d16 100%)",
    "high": "radial-gradient(circle at 50% 85%, #065f46 0%, #0f172a 60%, #070b14 100%)",
    "warm": "radial-gradient(circle at 50% 85%, #92400e 0%, #0f172a 60%, #070b14 100%)",
    "low": "radial-gradient(circle at 50% 85%, #991b1b 0%, #0f172a 60%, #070b14 100%)",
}

current_tier = st.session_state.get("pred_tier", "neutral")

css_rules = [f"""
.stApp {{
    background: {bg_gradients.get(current_tier, bg_gradients["neutral"])} !important;
}}
"""]

if strategy == "Balanced F1-Optimal (Default)":
    css_rules.append("""
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-strategy_box) {
        border-left: 5px solid #10b981 !important;
    }""")
elif strategy == "High Capacity (Maximize Recall)":
    css_rules.append("""
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-strategy_box) {
        border-left: 5px solid #f59e0b !important;
    }""")
else:
    css_rules.append("""
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-strategy_box) {
        border-left: 5px solid #a78bfa !important;
    }""")

is_custom = (regime == "Custom Manual Input (2008–2010 Scale)")
field_checks = {
    "contact_box": (contact is None, "radio"),
    "poutcome_box": (poutcome is None, "radio"),
    "month_box": (month is None, "select"),
    "day_box": (day_of_week is None, "select"),
    "campaign_box": (campaign is None, "number"),
    "regime_box": (regime is None, "select"),
    "euribor_box": (is_custom and euribor3m is None, "number"),
    "empvar_box": (is_custom and emp_var_rate is None, "number"),
    "cci_box": (is_custom and cons_conf_idx is None, "number"),
    "nremp_box": (is_custom and nr_employed is None, "number"),
    "cpi_box": (is_custom and cons_price_idx is None, "number"),
}

for key, (is_missing, widget_type) in field_checks.items():
    if st.session_state.submitted and is_missing:
        if widget_type == "select":
            css_rules.append(f"""
            .st-key-{key} div[data-baseweb="select"] > div {{
                border: 2px solid #f87171 !important;
                background-color: rgba(127, 29, 29, 0.35) !important;
                border-radius: 8px !important;
            }}""")
        elif widget_type == "number":
            css_rules.append(f"""
            .st-key-{key} div[data-baseweb="input"] {{
                border: 2px solid #f87171 !important;
                background-color: rgba(127, 29, 29, 0.35) !important;
                border-radius: 8px !important;
            }}""")
        elif widget_type == "radio":
            css_rules.append(f"""
            .st-key-{key} div[role="radiogroup"] {{
                border: 2px solid #f87171 !important;
                background-color: rgba(127, 29, 29, 0.35) !important;
                padding: 6px 10px !important;
                border-radius: 8px !important;
            }}""")
    elif not is_missing:
        if widget_type == "select":
            css_rules.append(f"""
            .st-key-{key} div[data-baseweb="select"] > div {{
                border: 1.5px solid #10b981 !important;
                border-radius: 8px !important;
            }}""")
        elif widget_type == "number":
            css_rules.append(f"""
            .st-key-{key} div[data-baseweb="input"] {{
                border: 1.5px solid #10b981 !important;
                border-radius: 8px !important;
            }}""")

st.markdown("<style>\n" + "\n".join(css_rules) + "\n</style>", unsafe_allow_html=True)

# ==============================================================================
# 7. PREDICTION & DYNAMIC COLOR-CODED RESULT CARD
# ==============================================================================
if st.button("🔍 Predict Subscription Likelihood", type="primary", use_container_width=True):
    st.session_state.submitted = True

    required_inputs = {
        "Contact Channel": contact,
        "Previous Outcome": poutcome,
        "Last Contacted Month": month,
        "Last Contacted Day": day_of_week,
        "Contacts (Current Campaign)": campaign,
        "Economic Environment": regime,
        "Euribor 3-Month Rate": euribor3m,
        "Number of Employees": nr_employed,
        "Employment Variation Rate": emp_var_rate,
        "Consumer Price Index": cons_price_idx,
        "Consumer Confidence Index": cons_conf_idx,
    }
    missing = [name for name, val in required_inputs.items() if val is None]

    if missing:
        st.rerun()
    else:
        st.session_state.submitted = False
        input_data = build_feature_row(
            age=age,
            contact=contact,
            month=month,
            day_of_week=day_of_week,
            campaign=campaign,
            poutcome=poutcome,
            was_prev=was_prev,
            euribor3m=euribor3m,
            nr_employed=nr_employed,
            emp_var_rate=emp_var_rate,
            cons_price_idx=cons_price_idx,
            cons_conf_idx=cons_conf_idx,
        )

        prob = float(model.predict_proba(input_data)[0, 1])
        diff = prob - active_threshold

        # Dynamic 3-tier color styling based on probability vs. active threshold
        if prob >= active_threshold:
            card_class = "result-high"
            bar_color = "#10b981"
            title_text = "✅ HIGH-POTENTIAL LEAD — Prioritize for Outbound Call"
            detail_text = f"Predicted propensity ({prob:.1%}) exceeds the active decision threshold ({active_threshold:.2%}) by +{diff:.1%}."
        elif prob >= active_threshold * 0.65:
            card_class = "result-warm"
            bar_color = "#f59e0b"
            title_text = "🟡 WARM / BORDERLINE LEAD — Secondary Call Queue"
            detail_text = f"Predicted propensity ({prob:.1%}) is {abs(diff):.1%} below the current cutoff ({active_threshold:.2%}). Call if agent bandwidth permits."
        else:
            card_class = "result-low"
            bar_color = "#ef4444"
            title_text = "🔴 LOW-PROPENSITY LEAD — Skip to Conserve Bandwidth"
            detail_text = f"Predicted propensity ({prob:.1%}) is well below the decision cutoff ({active_threshold:.2%})."

        res_col1, res_col2 = st.columns([1, 2.2])
        with res_col1:
            with st.container(border=True):
                st.metric(
                    label="Subscription Probability",
                    value=f"{prob:.1%}",
                    delta=f"{diff:+.1%} vs. cutoff"
                )
        with res_col2:
            st.markdown(f"""
            <div class="result-card {card_class}">
                <div style="font-size: 1.15rem; font-weight: 700; margin-bottom: 0.35rem;">{title_text}</div>
                <div style="font-size: 0.95rem; margin-bottom: 0.75rem;">{detail_text}</div>
                <div style="background: rgba(255,255,255,0.12); border-radius: 999px; height: 10px; width: 100%; overflow: hidden;">
                    <div style="background: {bar_color}; width: {min(prob * 100, 100):.1f}%; height: 100%; border-radius: 999px;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

