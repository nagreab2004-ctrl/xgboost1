import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "xgboost_1.pkl"

# Label encodings (assumed alphabetical; change if your training code differs)
GENDER = {"Female": 0, "Male": 1}
SMOKER = {"No": 0, "Yes": 1}
REGION = {"Northeast": 0, "Northwest": 1, "Southeast": 2, "Southwest": 3}


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


st.set_page_config(page_title="Insurance Charges Predictor")
st.title("Insurance Charges Predictor")
st.write("Enter the details below to estimate medical insurance charges.")

if not MODEL_PATH.exists():
    st.error(f"Model file not found. Put {MODEL_PATH.name} in the same folder as app.py.")
    st.stop()

with st.form("inputs"):
    age = st.number_input("Age", min_value=18, max_value=64, value=30)
    gender = st.selectbox("Gender", list(GENDER))
    bmi = st.number_input("BMI", min_value=15.0, max_value=55.0, value=25.0, step=0.1)
    children = st.number_input("Number of children", min_value=0, max_value=5, value=0)
    smoker = st.selectbox("Smoker", list(SMOKER))
    region = st.selectbox("Region", list(REGION))
    submitted = st.form_submit_button("Predict")

if submitted:
    # Column names and order must match the training data
    data = pd.DataFrame(
        [{
            "age": int(age),
            "Gender": GENDER[gender],
            "bmi": float(bmi),
            "children": int(children),
            "smoker": SMOKER[smoker],
            "region": REGION[region],
        }]
    )
    prediction = float(load_model().predict(data)[0])
    st.success(f"Estimated insurance charges: {prediction:,.2f}")
