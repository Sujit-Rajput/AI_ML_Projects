import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Wholesale Customer Segmentation", page_icon="🛒", layout="wide")

@st.cache_resource
def load_artifact():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "segmentation_model.joblib")
    return joblib.load(model_path)

artifact = load_artifact()
pipeline = artifact['pipeline']
pca = artifact['pca']
X_pca = artifact['X_pca']
train_labels = artifact['train_labels']


artifact = load_artifact()
pipeline = artifact['pipeline']
pca = artifact['pca']
X_pca = artifact['X_pca']
train_labels = artifact['train_labels']

# Cluster persona definitions with three distinct blue shades
CLUSTER_INFO = {
    0: {
        "name": "Cluster 0 — Retail & Supermarket Buyers",
        "badge": "🛒 Retail / Supermarket Segment (82% Retail Channel)",
        "profile": "Highest median spend on Grocery (12,144), Milk (7,779), and Detergents & Paper (5,162); lower spend on Fresh (4,822).",
        "strategy": "Offer volume-tiered rebates, bulk pallet pricing, and loyalty discounts on packaged groceries, dairy, and paper/cleaning supplies.",
        "color": "#1e3a8a",      # Deep Navy Blue
        "bg_color": "#dbeafe",   # Soft Sky Blue
        "sidebar_bg": "#bfdbfe"  # Medium Blue Tint
    },
    1: {
        "name": "Cluster 1 — High-Volume Horeca / Bulk Fresh Buyers",
        "badge": "🏨 Large Horeca Segment (85% Hotel/Restaurant/Cafe Channel)",
        "profile": "Highest median spend on Fresh (20,838), Frozen (5,729), and Delicatessen (2,244); low Detergents & Paper spend (723).",
        "strategy": "Assign a dedicated account manager, priority cold-chain delivery slots, and bundled fresh + frozen supply contracts.",
        "color": "#0284c7",      # Ocean Cerulean Blue
        "bg_color": "#e0f2fe",   # Crisp Ice Blue
        "sidebar_bg": "#bae6fd"
    },
    2: {
        "name": "Cluster 2 — Small / Budget Horeca Buyers",
        "badge": "☕ Small / Budget Horeca Segment (99% Hotel/Restaurant/Cafe Channel)",
        "profile": "Moderate Fresh spend (7,864) with conservative spending across Milk (1,486), Grocery (2,155), and Detergents & Paper (276).",
        "strategy": "Target with cross-sell starter bundles on Frozen and Delicatessen items to grow average order value.",
        "color": "#2563eb",      # Royal Blue
        "bg_color": "#eff6ff",   # Light Powder Blue
        "sidebar_bg": "#dbeafe"
    }
}

st.title("🛒 Wholesale Customer Segmentation Predictor")
st.markdown("Enter a wholesale client's channel, region, and annual spending across 6 product categories to assign them to a customer persona.")

# Sidebar inputs
st.sidebar.header("Client Profile & Annual Spend")

channel_map = {"Horeca (Hotel / Restaurant / Cafe)": "1", "Retail": "2"}
region_map = {"Lisbon": "1", "Oporto": "2", "Other Region": "3"}

channel_label = st.sidebar.radio("Sales Channel", list(channel_map.keys()))
region_label = st.sidebar.radio("Region", list(region_map.keys()), horizontal=True)

fresh = st.sidebar.number_input("Fresh Spend (Annual Monetary Units)", min_value=0, max_value=150000, value=8500, step=500)
milk = st.sidebar.number_input("Milk Spend", min_value=0, max_value=100000, value=3500, step=250)
grocery = st.sidebar.number_input("Grocery Spend", min_value=0, max_value=100000, value=4500, step=250)
frozen = st.sidebar.number_input("Frozen Spend", min_value=0, max_value=100000, value=1500, step=250)
detergents = st.sidebar.number_input("Detergents & Paper Spend", min_value=0, max_value=50000, value=800, step=100)
delicassen = st.sidebar.number_input("Delicatessen Spend", min_value=0, max_value=50000, value=1000, step=100)

input_df = pd.DataFrame([{
    "Channel": channel_map[channel_label],
    "Region": region_map[region_label],
    "Fresh": fresh,
    "Milk": milk,
    "Grocery": grocery,
    "Frozen": frozen,
    "Detergents_Paper": detergents,
    "Delicassen": delicassen
}])

# Predict cluster and project into 2D PCA space
pred_cluster = int(pipeline.predict(input_df)[0])
input_encoded = pipeline.named_steps['preprocessor'].transform(input_df)
input_pca = pca.transform(input_encoded)

info = CLUSTER_INFO[pred_cluster]

# Complete webpage (main area + sidebar + input label boxes) in blue shade
st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {info['bg_color']};
            transition: background-color 0.4s ease;
        }}
        [data-testid="stSidebar"] {{
            background-color: {info['sidebar_bg']};
            transition: background-color 0.4s ease;
        }}
        [data-testid="stHeader"] {{
            background-color: rgba(0, 0, 0, 0);
        }}
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{
            background-color: #ffffff;
            border-left: 4px solid {info['color']};
            padding: 5px 10px;
            border-radius: 6px;
            margin-bottom: 6px;
            width: 100%;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
            transition: all 0.4s ease;
        }}
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
            color: {info['color']};
            font-weight: 600;
            margin: 0;
        }}
    </style>
    """,
    unsafe_allow_html=True
)

col1, col2 = st.columns([1.1, 1.2])

with col1:
    st.subheader("Assigned Customer Persona")
    st.markdown(
        f"""
        <div style="
            background-color: #ffffff;
            border-left: 6px solid {info['color']};
            padding: 16px 20px;
            border-radius: 8px;
            margin-bottom: 14px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
        ">
            <h3 style="color: {info['color']}; margin: 0 0 8px 0;">{info['name']}</h3>
            <p style="margin: 0; font-weight: 600; color: #1f2937;">{info['badge']}</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown(f"**Typical Spending Profile:** {info['profile']}")
    st.markdown(
        f"""
        <div style="
            background-color: #ffffff;
            border: 1px solid {info['color']};
            padding: 12px 16px;
            border-radius: 8px;
            margin-top: 10px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
        ">
            <strong style="color: {info['color']};">Recommended Action:</strong> {info['strategy']}
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.subheader("2D PCA Cluster Position")
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(info['bg_color'])
    label_names = {
        0: "Cluster 0: Retail Buyers",
        1: "Cluster 1: Large Horeca",
        2: "Cluster 2: Small Horeca"
    }

    for cid in [0,1,2]:
        mask = (train_labels == cid)
        is_selected = (cid == pred_cluster)
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            label=label_names[cid],
            alpha=0.85 if is_selected else 0.30,
            s=70 if is_selected else 45,
            c=CLUSTER_INFO[cid]["color"],
            edgecolors="none"
        )

    # Plot new customer as a matching colored star
    ax.scatter(
        input_pca[0, 0], input_pca[0, 1],
        c=info["color"], marker="*", s=400, edgecolors="black", linewidths=1.5,
        label="Current Client", zorder=10
    )

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax.set_title("Client Position Across Customer Segments")
    ax.legend(loc="best")
    plt.tight_layout()
    st.pyplot(fig)

# Full-width table below both columns with dynamic header color
st.markdown("---")
st.markdown("#### Client Input Summary")
summary_df = input_df.copy()
summary_df["Channel"] = channel_label
summary_df["Region"] = region_label
summary_df["Total_Spend"] = fresh + milk + grocery + frozen + detergents + delicassen

styled_table = (
    summary_df.style
    .hide(axis="index")
    .set_table_attributes('style="width:100%; border-collapse:collapse; border-radius:8px; overflow:hidden; box-shadow: 0 2px 6px rgba(0,0,0,0.06);"')
    .set_table_styles([
        {
            "selector": "th",
            "props": [
                ("background-color", info["color"]),
                ("color", "#ffffff"),
                ("font-weight", "600"),
                ("text-align", "left"),
                ("padding", "10px 14px"),
            ],
        },
        {
            "selector": "td",
            "props": [
                ("background-color", "#ffffff"),
                ("color", "#1f2937"),
                ("padding", "10px 14px"),
                ("border-bottom", f"2px solid {info['color']}"),
            ],
        },
    ])
)

st.markdown(styled_table.to_html(), unsafe_allow_html=True)


artifact = load_artifact()
pipeline = artifact['pipeline']
pca = artifact['pca']
X_pca = artifact['X_pca']
train_labels = artifact['train_labels']

# Cluster persona definitions with three distinct blue shades
CLUSTER_INFO = {
    0: {
        "name": "Cluster 0 — Retail & Supermarket Buyers",
        "badge": "🛒 Retail / Supermarket Segment (82% Retail Channel)",
        "profile": "Highest median spend on Grocery (12,144), Milk (7,779), and Detergents & Paper (5,162); lower spend on Fresh (4,822).",
        "strategy": "Offer volume-tiered rebates, bulk pallet pricing, and loyalty discounts on packaged groceries, dairy, and paper/cleaning supplies.",
        "color": "#1e3a8a",      # Deep Navy Blue
        "bg_color": "#dbeafe",   # Soft Sky Blue
        "sidebar_bg": "#bfdbfe"  # Medium Blue Tint
    },
    1: {
        "name": "Cluster 1 — High-Volume Horeca / Bulk Fresh Buyers",
        "badge": "🏨 Large Horeca Segment (85% Hotel/Restaurant/Cafe Channel)",
        "profile": "Highest median spend on Fresh (20,838), Frozen (5,729), and Delicatessen (2,244); low Detergents & Paper spend (723).",
        "strategy": "Assign a dedicated account manager, priority cold-chain delivery slots, and bundled fresh + frozen supply contracts.",
        "color": "#0284c7",      # Ocean Cerulean Blue
        "bg_color": "#e0f2fe",   # Crisp Ice Blue
        "sidebar_bg": "#bae6fd"
    },
    2: {
        "name": "Cluster 2 — Small / Budget Horeca Buyers",
        "badge": "☕ Small / Budget Horeca Segment (99% Hotel/Restaurant/Cafe Channel)",
        "profile": "Moderate Fresh spend (7,864) with conservative spending across Milk (1,486), Grocery (2,155), and Detergents & Paper (276).",
        "strategy": "Target with cross-sell starter bundles on Frozen and Delicatessen items to grow average order value.",
        "color": "#2563eb",      # Royal Blue
        "bg_color": "#eff6ff",   # Light Powder Blue
        "sidebar_bg": "#dbeafe"
    }
}

st.title("🛒 Wholesale Customer Segmentation Predictor")
st.markdown("Enter a wholesale client's channel, region, and annual spending across 6 product categories to assign them to a customer persona.")

# Sidebar inputs
st.sidebar.header("Client Profile & Annual Spend")

channel_map = {"Horeca (Hotel / Restaurant / Cafe)": "1", "Retail": "2"}
region_map = {"Lisbon": "1", "Oporto": "2", "Other Region": "3"}

channel_label = st.sidebar.radio("Sales Channel", list(channel_map.keys()))
region_label = st.sidebar.radio("Region", list(region_map.keys()), horizontal=True)

fresh = st.sidebar.number_input("Fresh Spend (Annual Monetary Units)", min_value=0, max_value=150000, value=8500, step=500)
milk = st.sidebar.number_input("Milk Spend", min_value=0, max_value=100000, value=3500, step=250)
grocery = st.sidebar.number_input("Grocery Spend", min_value=0, max_value=100000, value=4500, step=250)
frozen = st.sidebar.number_input("Frozen Spend", min_value=0, max_value=100000, value=1500, step=250)
detergents = st.sidebar.number_input("Detergents & Paper Spend", min_value=0, max_value=50000, value=800, step=100)
delicassen = st.sidebar.number_input("Delicatessen Spend", min_value=0, max_value=50000, value=1000, step=100)

input_df = pd.DataFrame([{
    "Channel": channel_map[channel_label],
    "Region": region_map[region_label],
    "Fresh": fresh,
    "Milk": milk,
    "Grocery": grocery,
    "Frozen": frozen,
    "Detergents_Paper": detergents,
    "Delicassen": delicassen
}])

# Predict cluster and project into 2D PCA space
pred_cluster = int(pipeline.predict(input_df)[0])
input_encoded = pipeline.named_steps['preprocessor'].transform(input_df)
input_pca = pca.transform(input_encoded)

info = CLUSTER_INFO[pred_cluster]

# Complete webpage (main area + sidebar + input label boxes) in blue shade
st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {info['bg_color']};
            transition: background-color 0.4s ease;
        }}
        [data-testid="stSidebar"] {{
            background-color: {info['sidebar_bg']};
            transition: background-color 0.4s ease;
        }}
        [data-testid="stHeader"] {{
            background-color: rgba(0, 0, 0, 0);
        }}
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{
            background-color: #ffffff;
            border-left: 4px solid {info['color']};
            padding: 5px 10px;
            border-radius: 6px;
            margin-bottom: 6px;
            width: 100%;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
            transition: all 0.4s ease;
        }}
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
            color: {info['color']};
            font-weight: 600;
            margin: 0;
        }}
    </style>
    """,
    unsafe_allow_html=True
)

col1, col2 = st.columns([1.1, 1.2])

with col1:
    st.subheader("Assigned Customer Persona")
    st.markdown(
        f"""
        <div style="
            background-color: #ffffff;
            border-left: 6px solid {info['color']};
            padding: 16px 20px;
            border-radius: 8px;
            margin-bottom: 14px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
        ">
            <h3 style="color: {info['color']}; margin: 0 0 8px 0;">{info['name']}</h3>
            <p style="margin: 0; font-weight: 600; color: #1f2937;">{info['badge']}</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown(f"**Typical Spending Profile:** {info['profile']}")
    st.markdown(
        f"""
        <div style="
            background-color: #ffffff;
            border: 1px solid {info['color']};
            padding: 12px 16px;
            border-radius: 8px;
            margin-top: 10px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
        ">
            <strong style="color: {info['color']};">Recommended Action:</strong> {info['strategy']}
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.subheader("2D PCA Cluster Position")
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(info['bg_color'])
    label_names = {
        0: "Cluster 0: Retail Buyers",
        1: "Cluster 1: Large Horeca",
        2: "Cluster 2: Small Horeca"
    }

    for cid in [0,1,2]:
        mask = (train_labels == cid)
        is_selected = (cid == pred_cluster)
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            label=label_names[cid],
            alpha=0.85 if is_selected else 0.30,
            s=70 if is_selected else 45,
            c=CLUSTER_INFO[cid]["color"],
            edgecolors="none"
        )

    # Plot new customer as a matching colored star
    ax.scatter(
        input_pca[0, 0], input_pca[0, 1],
        c=info["color"], marker="*", s=400, edgecolors="black", linewidths=1.5,
        label="Current Client", zorder=10
    )

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax.set_title("Client Position Across Customer Segments")
    ax.legend(loc="best")
    plt.tight_layout()
    st.pyplot(fig)

# Full-width table below both columns with dynamic header color
st.markdown("---")
st.markdown("#### Client Input Summary")
summary_df = input_df.copy()
summary_df["Channel"] = channel_label
summary_df["Region"] = region_label
summary_df["Total_Spend"] = fresh + milk + grocery + frozen + detergents + delicassen

styled_table = (
    summary_df.style
    .hide(axis="index")
    .set_table_attributes('style="width:100%; border-collapse:collapse; border-radius:8px; overflow:hidden; box-shadow: 0 2px 6px rgba(0,0,0,0.06);"')
    .set_table_styles([
        {
            "selector": "th",
            "props": [
                ("background-color", info["color"]),
                ("color", "#ffffff"),
                ("font-weight", "600"),
                ("text-align", "left"),
                ("padding", "10px 14px"),
            ],
        },
        {
            "selector": "td",
            "props": [
                ("background-color", "#ffffff"),
                ("color", "#1f2937"),
                ("padding", "10px 14px"),
                ("border-bottom", f"2px solid {info['color']}"),
            ],
        },
    ])
)

st.markdown(styled_table.to_html(), unsafe_allow_html=True)
