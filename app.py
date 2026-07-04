import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("house_price_model.pkl")

st.title("🏠 House Price Prediction")

st.write("Enter house details below:")

bedrooms = st.number_input("Bedrooms", min_value=1, max_value=5, value=3)
bathrooms = st.number_input("Bathrooms", min_value=1.0, max_value=20.0, value=2.0)
sqft_living = st.number_input("Living Area (sq ft)", min_value=100, value=2000)
sqft_lot = st.number_input("Lot Area (sq ft)", min_value=100, value=5000)
floors = st.number_input("Floors", min_value=1.0, max_value=5.0, value=1.0)

if st.button("Predict Price"):

    # Create input with all features expected by model
    input_data = pd.DataFrame({
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "sqft_living": [sqft_living],
        "sqft_lot": [sqft_lot],
        "floors": [floors],
        "waterfront": [0],
        "view": [0],
        "condition": [3],
        "grade": [7],
        "sqft_above": [sqft_living],
        "sqft_basement": [0],
        "yr_built": [2000],
        "yr_renovated": [0],
        "zipcode": [98001],
        "lat": [47.5],
        "long": [-122.2],
        "sqft_living15": [sqft_living],
        "sqft_lot15": [sqft_lot]
    })

    prediction = model.predict(input_data)

    st.success(f"Predicted House Price: ${prediction[0]:,.2f}")