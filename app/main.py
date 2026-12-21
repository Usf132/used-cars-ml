import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
MODELS = APP / "models"
MODEL_FILES = {
    "SVM": "svr_regression.pickle",
    "Linear Regression": "used_cars_linear_regression_model.joblib",
    "KNN": "used_cars_knn_model.joblib",
    "Decision Tree": "used_cars_decision_tree_model.joblib",
}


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


st.set_page_config(page_title="Used Cars Price Prediction", page_icon="🚗")
st.title("Used Cars Price Prediction")

missing = [f for f in [*MODEL_FILES.values(), "metrics.json"] if not (MODELS / f).exists()]
if missing:
    st.error(f"Missing {', '.join(missing)}. Run: python src/train.py")
    st.stop()

data = load_data()
metrics = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))

name = st.sidebar.selectbox("Model", list(MODEL_FILES))
scores = metrics[name]
threshold = scores["threshold"]

st.subheader("Test performance")
shown = [k for k in scores if k != "threshold"]
for column, key in zip(st.columns(len(shown)), shown):
    value = scores[key]
    column.metric(key, f"${value:,.0f}" if "$" in key else f"{value:.3f}" if key == "R²" else f"{value:.1%}")
if name == "Linear Regression":
    st.caption(f"Accuracy and F1 are for predicted price above ${threshold:,.0f}; 30% test split (others use 20%).")

st.subheader("Car details")
left, right = st.columns(2)
brand = left.selectbox("Brand", sorted(data["brand"].unique()))
cars = data[data["brand"] == brand]
model_name = right.selectbox("Model name", sorted(cars["model"].unique()))
example = cars[cars["model"] == model_name].iloc[0]


def select(column, label, key):
    options = sorted(data[key].dropna().unique())
    default = options.index(example[key]) if example[key] in options else 0
    return column.selectbox(label, options, index=default, key=f"{key}-{brand}-{model_name}")


def number(column, label, key, step, low=0.0):
    default = None if pd.isna(example[key]) else float(example[key])
    return column.number_input(label, min_value=low, value=default, step=step, key=f"{key}-{brand}-{model_name}")


row = {"brand": brand, "model": model_name}
row["model_year"] = left.number_input(
    "Model year", int(data["model_year"].min()), int(data["model_year"].max()),
    int(example["model_year"]), key=f"year-{brand}-{model_name}",
)
row["mileage"] = number(right, "Mileage", "mileage", 1000.0)
row["horsepower"] = number(left, "Horsepower", "horsepower", 10.0)
row["engine_displacement"] = number(right, "Engine displacement (L)", "engine_displacement", 0.1)
row["cylinders"] = number(left, "Cylinders", "cylinders", 1.0)
row["transmission_gears"] = number(right, "Transmission gears", "transmission_gears", 1.0)
row["fuel_type"] = select(left, "Fuel type", "fuel_type")
row["transmission_type"] = select(right, "Transmission", "transmission_type")
row["ext_col"] = select(left, "Exterior color", "ext_col")
row["int_col"] = select(right, "Interior color", "int_col")
row["accident"] = select(left, "Accident reported", "accident")
row["clean_title"] = select(right, "Clean title", "clean_title")
for key, label in [("is_pure_electric", "Electric"), ("turbo", "Turbo"), ("supercharged", "Supercharged")]:
    row[key] = float(st.checkbox(label, bool(example[key] == 1), key=f"{key}-{brand}-{model_name}"))

if st.button("Predict", type="primary"):
    if row["mileage"] is None:
        st.warning("Enter the mileage.")
        st.stop()
    features = engineer(pd.DataFrame([row]), data["model_year"].max())
    features = features.astype({k: float for k in ["horsepower", "engine_displacement", "cylinders", "transmission_gears"]})
    prediction = load_model(name).predict(features)[0]
    if name == "Linear Regression":
        st.success(f"Estimated price: ${np.exp(prediction):,.0f}")
    else:
        label = "Expensive (above" if prediction == 1 else "Cheap (at or below"
        st.success(f"{label} ${threshold:,.0f})")
