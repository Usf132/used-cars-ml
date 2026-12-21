
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AutoValue | Car Price Intelligence",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP = Path(__file__).resolve().parent
MODELS = APP / "models"

MODEL_FILES = {
    "SVM": "svr_regression.pickle",
    "Linear Regression": "used_cars_linear_regression_model.joblib",
    "KNN": "used_cars_knn_model.joblib",
    "Decision Tree": "used_cars_decision_tree_model.joblib",
}


# =========================================================
# CUSTOM CSS - VISUALS ONLY
# =========================================================

st.markdown("""
<style>

/* Main Theme */
.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(30, 100, 180, 0.13), transparent 40%),
        radial-gradient(ellipse at 90% 20%, rgba(0, 190, 220, 0.07), transparent 35%),
        #080F1C;
    color: #EAF2FF;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stMain"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 4rem;
    max-width: 1450px;
}

/* Typography */
h1, h2, h3 {
    color: #F1F6FF !important;
    letter-spacing: -0.7px;
}

p, label, span {
    color: #C3D0E2;
}

.small-muted {
    color: #8293AA;
    font-size: 0.88rem;
}

/* Hero Section */
.hero {
    background: linear-gradient(
        120deg,
        rgba(20, 44, 76, 0.95),
        rgba(12, 29, 51, 0.96),
        rgba(11, 52, 72, 0.90)
    );
    border: 1px solid rgba(70, 165, 220, 0.25);
    border-radius: 22px;
    padding: 34px 38px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 15px 45px rgba(0, 0, 0, 0.25);
}

.hero::after {
    content: "🚘";
    position: absolute;
    right: 45px;
    top: 18px;
    font-size: 90px;
    opacity: 0.12;
}

.hero-tag {
    display: inline-block;
    color: #4BD9F2;
    background: rgba(54, 197, 217, 0.10);
    border: 1px solid rgba(54, 197, 217, 0.25);
    padding: 6px 13px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 15px;
}

.hero h1 {
    font-size: 2.5rem;
    font-weight: 800;
    margin: 0;
    color: #FFFFFF !important;
}

.hero p {
    color: #A8BCD4;
    font-size: 1rem;
    margin-top: 10px;
    margin-bottom: 0;
}

/* Section Headers */
.section-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 30px 0 18px 0;
}

.section-icon {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    background: rgba(54, 197, 217, 0.12);
    border: 1px solid rgba(54, 197, 217, 0.25);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 19px;
}

.section-title {
    font-size: 1.35rem;
    font-weight: 750;
    color: #F0F6FF;
}

.section-subtitle {
    font-size: 0.82rem;
    color: #8195AF;
    margin-top: 3px;
}

/* Metric Cards */
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        rgba(22, 39, 62, 0.95),
        rgba(14, 27, 46, 0.95)
    );
    border: 1px solid rgba(105, 150, 195, 0.16);
    border-radius: 16px;
    padding: 20px 18px;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.15);
    transition: all 0.25s ease;
}

[data-testid="stMetric"]:hover {
    border-color: rgba(54, 197, 217, 0.5);
    transform: translateY(-3px);
}

[data-testid="stMetricLabel"] {
    color: #8FA6C2 !important;
    font-size: 0.85rem;
}

[data-testid="stMetricValue"] {
    color: #4BD9F2 !important;
    font-size: 1.7rem !important;
    font-weight: 800;
}

/* Input Fields */
.stSelectbox > div > div,
.stNumberInput > div > div {
    background: #111F33 !important;
    border: 1px solid #263D59 !important;
    border-radius: 10px !important;
}

.stSelectbox [data-baseweb="select"] > div {
    background: #111F33 !important;
    border-color: #263D59 !important;
    color: #EAF2FF !important;
}

.stNumberInput input {
    color: #FFFFFF !important;
    background: #111F33 !important;
}

.stSelectbox label,
.stNumberInput label,
.stCheckbox label {
    color: #B9CBE0 !important;
    font-weight: 600;
    font-size: 0.88rem;
}

.stCheckbox {
    background: rgba(20, 39, 62, 0.7);
    border: 1px solid rgba(100, 145, 190, 0.15);
    padding: 9px 12px;
    border-radius: 10px;
    margin-bottom: 5px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101D30, #0A1423);
    border-right: 1px solid rgba(100, 150, 200, 0.15);
}

[data-testid="stSidebar"] h2 {
    color: #F2F7FF !important;
}

.sidebar-brand {
    text-align: center;
    padding: 15px 5px 25px 5px;
}

.sidebar-brand h2 {
    color: #4BD9F2 !important;
    font-size: 1.55rem;
    font-weight: 900;
    letter-spacing: 2px;
}

.sidebar-brand p {
    font-size: 0.78rem;
    color: #8399B4;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(100deg, #168FC5, #27C6D9);
    color: #FFFFFF !important;
    border: none;
    border-radius: 12px;
    padding: 13px 25px;
    font-weight: 800;
    font-size: 1rem;
    width: 100%;
    min-height: 50px;
    transition: all 0.25s ease;
    box-shadow: 0 5px 20px rgba(25, 160, 210, 0.22);
}

.stButton > button:hover {
    background: linear-gradient(100deg, #20ACDB, #42D9E8);
    box-shadow: 0 7px 25px rgba(25, 190, 230, 0.35);
    transform: translateY(-2px);
}

/* Form Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(16, 31, 51, 0.55);
    border: 1px solid rgba(105, 150, 195, 0.17);
    border-radius: 18px;
    padding: 18px;
}

/* Prediction Result */
.prediction-card {
    background: linear-gradient(
        135deg,
        rgba(13, 57, 78, 0.95),
        rgba(14, 34, 57, 0.98)
    );
    border: 1px solid rgba(54, 197, 217, 0.45);
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    margin-top: 25px;
    box-shadow: 0 10px 35px rgba(0, 0, 0, 0.2);
}

.prediction-label {
    color: #8FAAC5;
    font-size: 0.9rem;
    letter-spacing: 2px;
    font-weight: 700;
    text-transform: uppercase;
}

.prediction-value {
    color: #4BD9F2;
    font-size: 2.5rem;
    font-weight: 900;
    margin: 12px 0;
}

.prediction-description {
    color: #B6C8DC;
    font-size: 0.95rem;
}

/* Footer */
.footer {
    text-align: center;
    color: #62758F;
    font-size: 0.8rem;
    padding: 35px 0 10px;
    border-top: 1px solid rgba(100, 150, 200, 0.12);
    margin-top: 50px;
}

/* Responsive */
@media (max-width: 768px) {
    .hero {
        padding: 25px 20px;
    }

    .hero h1 {
        font-size: 1.8rem;
    }

    .hero::after {
        font-size: 55px;
        right: 15px;
        top: 20px;
    }

    .prediction-value {
        font-size: 1.8rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA & MODEL LOADING
# =========================================================

@st.cache_data
def load_data():
    return pd.read_csv(APP.parent / "data" / "cleaned_used_cars.csv")


@st.cache_resource
def load_model(name):
    return joblib.load(MODELS / MODEL_FILES[name])


def engineer(df, reference_year):
    df = df.copy()
    df["age"] = reference_year - df["model_year"]
    df["log_mileage"] = np.log1p(df["mileage"])
    df["miles_per_year"] = df["mileage"] / (df["age"] + 1)
    df["brand_model"] = df["brand"] + " " + df["model"].str.split().str[0]
    df["full_model"] = df["brand"] + " " + df["model"]
    return df


# =========================================================
# HERO HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">AI POWERED AUTOMOTIVE INTELLIGENCE</div>
    <h1>AutoValue Intelligence</h1>
    <p>
        Smart Used Car Price Prediction Platform.
        Analyze vehicle specifications and discover estimated market value
        using Machine Learning.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# CHECK REQUIRED FILES
# =========================================================

missing = [
    f for f in [*MODEL_FILES.values(), "metrics.json"]
    if not (MODELS / f).exists()
]

if missing:
    st.error(f"Missing {', '.join(missing)}. Run: python src/train.py")
    st.stop()


data = load_data()
metrics = json.loads(
    (MODELS / "metrics.json").read_text(encoding="utf-8")
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        <h2>🚘 AUTOVALUE</h2>
        <p>MACHINE LEARNING PLATFORM</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### ⚙️ Model Configuration")

    name = st.selectbox(
        "Select Prediction Model",
        list(MODEL_FILES),
    )

    st.markdown("---")

    st.markdown("### 🧠 About the Platform")

    st.markdown("""
    <div style="
        background:rgba(35, 65, 95, 0.35);
        border:1px solid rgba(80,150,200,0.2);
        padding:15px;
        border-radius:12px;
        font-size:13px;
        color:#A9BCD2;
        line-height:1.8;
    ">
        AutoValue uses Machine Learning algorithms
        to analyze used car specifications and
        estimate their market value.
        <br><br>
        <b style="color:#4BD9F2;">Models Available</b>
        <br>
        • Support Vector Machine
        <br>
        • Linear Regression
        <br>
        • K-Nearest Neighbors
        <br>
        • Decision Tree
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <p style="text-align:center;color:#7188A5;font-size:11px;">
        AI & DATA SCIENCE PROJECT<br>
        Used Cars Price Prediction
    </p>
    """, unsafe_allow_html=True)


# =========================================================
# MODEL PERFORMANCE
# =========================================================

scores = metrics[name]
threshold = scores["threshold"]

st.markdown("""
<div class="section-header">
    <div class="section-icon">📊</div>
    <div>
        <div class="section-title">Model Performance</div>
        <div class="section-subtitle">
            Evaluation metrics on the test dataset
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

shown = [k for k in scores if k != "threshold"]

columns = st.columns(len(shown))

for column, key in zip(columns, shown):

    value = scores[key]

    formatted = (
        f"${value:,.0f}"
        if "$" in key
        else f"{value:.3f}"
        if key == "R²"
        else f"{value:.1%}"
    )

    column.metric(key, formatted)

if name == "Linear Regression":
    st.caption(
        f"Accuracy and F1 are for predicted price above "
        f"${threshold:,.0f}; 30% test split (others use 20%)."
    )


# =========================================================
# CAR DETAILS
# =========================================================

st.markdown("""
<div class="section-header">
    <div class="section-icon">🚗</div>
    <div>
        <div class="section-title">Vehicle Configuration</div>
        <div class="section-subtitle">
            Enter the vehicle specifications to generate a prediction
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# Basic vehicle information

st.markdown("#### 01 — Vehicle Information")

left, right = st.columns(2)

brand = left.selectbox(
    "Brand",
    sorted(data["brand"].unique())
)

cars = data[data["brand"] == brand]

model_name = right.selectbox(
    "Model name",
    sorted(cars["model"].unique())
)

example = cars[cars["model"] == model_name].iloc[0]


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def select(column, label, key):

    options = sorted(data[key].dropna().unique())

    default = (
        options.index(example[key])
        if example[key] in options
        else 0
    )

    return column.selectbox(
        label,
        options,
        index=default,
        key=f"{key}-{brand}-{model_name}"
    )


def number(column, label, key, step, low=0.0):

    default = (
        None
        if pd.isna(example[key])
        else float(example[key])
    )

    return column.number_input(
        label,
        min_value=low,
        value=default,
        step=step,
        key=f"{key}-{brand}-{model_name}"
    )


# =========================================================
# TECHNICAL SPECIFICATIONS
# =========================================================

st.markdown("#### 02 — Technical Specifications")

with st.container(border=True):

    left, right = st.columns(2)

    row = {
        "brand": brand,
        "model": model_name
    }

    row["model_year"] = left.number_input(
        "Model year",
        int(data["model_year"].min()),
        int(data["model_year"].max()),
        int(example["model_year"]),
        key=f"year-{brand}-{model_name}",
    )

    row["mileage"] = number(
        right, "Mileage", "mileage", 1000.0
    )

    row["horsepower"] = number(
        left, "Horsepower (HP)", "horsepower", 10.0
    )

    row["engine_displacement"] = number(
        right, "Engine displacement (L)",
        "engine_displacement", 0.1
    )

    row["cylinders"] = number(
        left, "Cylinders", "cylinders", 1.0
    )

    row["transmission_gears"] = number(
        right, "Transmission gears",
        "transmission_gears", 1.0
    )


# =========================================================
# VEHICLE CONFIGURATION
# =========================================================

st.markdown("#### 03 — Vehicle Configuration")

with st.container(border=True):

    left, right = st.columns(2)

    row["fuel_type"] = select(
        left, "Fuel type", "fuel_type"
    )

    row["transmission_type"] = select(
        right, "Transmission", "transmission_type"
    )

    row["ext_col"] = select(
        left, "Exterior color", "ext_col"
    )

    row["int_col"] = select(
        right, "Interior color", "int_col"
    )

    row["accident"] = select(
        left, "Accident reported", "accident"
    )

    row["clean_title"] = select(
        right, "Clean title", "clean_title"
    )


# =========================================================
# ADDITIONAL FEATURES
# =========================================================

st.markdown("#### 04 — Additional Features")

with st.container(border=True):

    c1, c2, c3 = st.columns(3)

    for column, (key, label) in zip(
        [c1, c2, c3],
        [
            ("is_pure_electric", "⚡ Electric"),
            ("turbo", "🏎️ Turbo"),
            ("supercharged", "🔥 Supercharged"),
        ]
    ):

        row[key] = float(
            column.checkbox(
                label,
                bool(example[key] == 1),
                key=f"{key}-{brand}-{model_name}"
            )
        )


# =========================================================
# PREDICTION
# =========================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;margin:20px 0;">
    <div style="font-size:1.3rem;font-weight:800;color:#EDF6FF;">
        Ready to Estimate Your Car Value?
    </div>
    <p style="color:#839AB5;font-size:0.9rem;">
        Review your vehicle information and generate an AI prediction.
    </p>
</div>
""", unsafe_allow_html=True)

if st.button("🚀  Generate Price Prediction", type="primary"):

    if row["mileage"] is None:
        st.warning("Enter the mileage.")
        st.stop()

    features = engineer(
        pd.DataFrame([row]),
        data["model_year"].max()
    )

    features = features.astype({
        k: float
        for k in [
            "horsepower",
            "engine_displacement",
            "cylinders",
            "transmission_gears"
        ]
    })

    prediction = load_model(name).predict(features)[0]

    st.markdown("""
    <div class="prediction-card">
        <div class="prediction-label">
            MACHINE LEARNING RESULT
        </div>
    """, unsafe_allow_html=True)

    if name == "Linear Regression":

        st.markdown(f"""
        <div class="prediction-value">
            ${np.exp(prediction):,.0f}
        </div>
        <div class="prediction-description">
            Estimated Market Price
        </div>
        """, unsafe_allow_html=True)

    else:

        label = (
            "Expensive (above"
            if prediction == 1
            else "Cheap (at or below"
        )

        st.markdown(f"""
        <div class="prediction-value">
            {label} ${threshold:,.0f})
        </div>
        <div class="prediction-description">
            Predicted Vehicle Price Category
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <b style="color:#4BD9F2;">AUTOVALUE INTELLIGENCE</b>
    <br>
    Powered by Machine Learning & Data Science
    <br><br>
    Used Cars Price Prediction Project
</div>
""", unsafe_allow_html=True)
