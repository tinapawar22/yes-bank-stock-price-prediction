import streamlit as st
import pandas as pd
import joblib

# ---------------------------------------
# Page Configuration
# ---------------------------------------
st.set_page_config(
    page_title="Yes Bank Stock Price Prediction",
    page_icon="📈",
    layout="centered"
)

# ---------------------------------------
# Load Model
# ---------------------------------------
try:
    model = joblib.load("models/yes_bank_stock_prediction_model.pkl")
except Exception as e:
    st.error(f"Error loading model:\n\n{e}")
    st.stop()

# ---------------------------------------
# Title
# ---------------------------------------
st.title("📈 Yes Bank Stock Price Prediction")

st.write(
    "Enter the Open, High and Low prices to predict the Closing Price."
)

st.markdown("---")

# ---------------------------------------
# User Inputs
# ---------------------------------------
open_price = st.number_input(
    "Open Price",
    min_value=0.0,
    value=220.0
)

high_price = st.number_input(
    "High Price",
    min_value=0.0,
    value=235.0
)

low_price = st.number_input(
    "Low Price",
    min_value=0.0,
    value=210.0
)

# ---------------------------------------
# Prediction
# ---------------------------------------
if st.button("Predict Closing Price"):

    input_df = pd.DataFrame({
        "Open": [open_price],
        "High": [high_price],
        "Low": [low_price]
    })

    prediction = model.predict(input_df)

    st.success(f"Predicted Closing Price : ₹ {prediction[0]:.2f}")

st.markdown("---")
st.write("Developed by Tina Pawar ❤️")