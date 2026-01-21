import streamlit as st
import joblib
import numpy as np
import os

# Find the model file
base_path = os.path.dirname(__file__)
model_path = os.path.join(base_path, 'model', 'house_price_model.pkl')
model = joblib.load(model_path)

st.title("🏡 House Price Predictor")

# Input fields
qual = st.slider("Quality (1-10)", 1, 10, 5)
area = st.number_input("Living Area (sqft)", value=1500)
garage = st.selectbox("Garage Cars", [0, 1, 2, 3])
bsmt = st.number_input("Basement (sqft)", value=1000)
bath = st.selectbox("Bathrooms", [1, 2, 3])
year = st.number_input("Year Built", 1880, 2026, 2000)

if st.button("Predict"):
    input_data = np.array([[qual, area, garage, bsmt, bath, year]])
    prediction = model.predict(input_data)
    st.success(f"Estimated Price: ${prediction[0]:,.2f}")