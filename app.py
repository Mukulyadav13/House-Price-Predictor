import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Predictor", layout="centered")
st.title("House Price Predictor")

area = st.number_input("Area (sq. ft.)", min_value=400, max_value=6000, value=1200)
bedrooms = st.slider("Bedrooms", 1, 5, 3)
age = st.slider("Property Age (years)", 0, 30, 5)
location = st.selectbox("Location Type", ["Metro", "Suburb", "Town"])

if st.button("Predict Price"):
    model = joblib.load("model.joblib")
    df = pd.DataFrame([{
        "area_sqft": area,
        "bedrooms": bedrooms,
        "age_years": age,
        "location": location
    }])
    pred = model.predict(df)[0]
    st.success(f"Estimated Price: ₹{pred:.2f} Lakhs")
