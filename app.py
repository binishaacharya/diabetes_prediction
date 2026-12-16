from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Diabetes prediction lab", layout="wide")


@st.cache_resource
def load_assets():
    return (joblib.load(ROOT / "diabetes_scaler.joblib"),
            joblib.load(ROOT / "logistic_regression_model.joblib"))


scaler, model = load_assets()
st.caption("MACHINE LEARNING   /   LOGISTIC REGRESSION")
st.title("Diabetes prediction lab")
st.info("Educational demo only. A model label cannot diagnose or rule out diabetes.")
st.write("Use example values or enter measurements in the dataset’s original scale. "
         "The source does not document all units or the meanings of the category codes.")

labels = [
    "Age (years)", "Pregnancies", "BMI (kg/m²)", "Glucose",
    "Blood pressure", "HbA1c", "LDL", "HDL",
    "Triglycerides", "Waist circumference", "Hip circumference", "Waist-to-hip ratio",
    "Family history", "Diet type", "Hypertension", "Medication use",
]
example = [45, 2, 25.0, 100.0, 80.0, 5.2, 110.0, 55.0,
           125.0, 80.0, 100.0, 0.8, 0, 1, 0, 0]
values = []
for i, (label, default) in enumerate(zip(labels, example)):
    if i % 4 == 0:
        if i == 12:
            st.subheader("Category codes")
        cols = st.columns(4)
    with cols[i % 4]:
        if i >= 12:
            value = st.selectbox(label, [0, 1, 2] if i == 13 else [0, 1], index=default)
        elif i < 2:
            value = st.number_input(label, 18 if i == 0 else 0, 89 if i == 0 else 16, default)
        else:
            value = st.number_input(label, min_value=0.01, value=default, step=0.01)
        values.append(value)

if st.button("Run prediction", type="primary"):
    row = pd.DataFrame([values], columns=scaler.feature_names_in_)
    result = int(model.predict(scaler.transform(row))[0])
    st.subheader(f"Predicted Outcome class · {result}")
    st.caption("1 = positive label · 0 = negative label. This is a class, not a probability.")
