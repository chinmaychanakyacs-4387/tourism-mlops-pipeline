"""
Stage 4 - Model Deployment (Streamlit)
--------------------------------------
Loads the best model that the GitHub Actions pipeline committed to the
repository, collects a customer's details through a form, stores them in a
one-row DataFrame and predicts whether the customer will buy the Wellness
Tourism Package.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "best_model.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

st.set_page_config(page_title="Visit with Us - Wellness Package Predictor", layout="centered")


@st.cache_resource
def load_model():
    """Load the committed model once and reuse it across user interactions."""
    return joblib.load(MODEL_PATH)


model = load_model()
metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None

st.title("Wellness Tourism Package - Purchase Predictor")
st.write(
    "Enter a customer's details to estimate how likely they are to buy the "
    "**Wellness Tourism Package**, so the sales team can prioritise high-potential customers."
)
if metrics:
    m = metrics["test_metrics"]
    st.caption(f"Model: {metrics['model']} | Test F1: {m['f1']:.2f} | Recall: {m['recall']:.2f} "
               f"| Precision: {m['precision']:.2f}")

with st.form("customer_form"):
    st.subheader("Customer details")
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", min_value=18, max_value=70, value=35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital = st.selectbox("Marital status", ["Married", "Single", "Unmarried", "Divorced"])
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
        income = st.number_input("Monthly income", min_value=1000, max_value=100000, value=22000, step=500)
        city_tier = st.selectbox("City tier", [1, 2, 3])
        passport = st.radio("Holds a valid passport?", ["No", "Yes"], horizontal=True)
    with c2:
        own_car = st.radio("Owns a car?", ["No", "Yes"], horizontal=True)
        persons = st.number_input("Persons visiting", min_value=1, max_value=5, value=3)
        children = st.number_input("Children (under 5) visiting", min_value=0, max_value=3, value=1)
        trips = st.number_input("Trips per year", min_value=1, max_value=25, value=3)
        star = st.selectbox("Preferred hotel star rating", [3, 4, 5])
        contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])

    st.subheader("Sales interaction")
    c3, c4 = st.columns(2)
    with c3:
        product = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
        pitch_duration = st.number_input("Pitch duration (minutes)", min_value=5, max_value=130, value=15)
    with c4:
        followups = st.number_input("Number of follow-ups", min_value=1, max_value=6, value=4)
        satisfaction = st.slider("Pitch satisfaction score", 1, 5, 3)

    submitted = st.form_submit_button("Predict")

if submitted:
    # Save the inputs into a DataFrame with exactly the columns the model was trained on
    input_df = pd.DataFrame([{
        "Age": age,
        "TypeofContact": contact,
        "CityTier": city_tier,
        "DurationOfPitch": pitch_duration,
        "Occupation": occupation,
        "Gender": gender,
        "NumberOfPersonVisiting": persons,
        "NumberOfFollowups": followups,
        "ProductPitched": product,
        "PreferredPropertyStar": star,
        "MaritalStatus": marital,
        "NumberOfTrips": trips,
        "Passport": 1 if passport == "Yes" else 0,
        "PitchSatisfactionScore": satisfaction,
        "OwnCar": 1 if own_car == "Yes" else 0,
        "NumberOfChildrenVisiting": children,
        "MonthlyIncome": income,
    }])

    st.write("**Input captured:**")
    st.dataframe(input_df, hide_index=True)

    proba = float(model.predict_proba(input_df)[0, 1])
    if proba >= 0.5:
        st.success(f"Likely to BUY the package - probability {proba:.0%}. Prioritise this customer.")
    else:
        st.warning(f"Unlikely to buy - probability {proba:.0%}. Lower priority for this campaign.")
    st.progress(proba)
