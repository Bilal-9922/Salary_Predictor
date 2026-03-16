import streamlit as st
import pandas as pdpyht
import joblib 
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

model = joblib.load("model.pkl")

# Title
st.title("Salary Prediction App")

# User Input
exp = st.number_input("Enter Years of Experience", min_value=0.0, max_value=50.0, step=0.5)

# Prediction
if st.button("Predict Salary"):
    
    prediction = model.predict([[exp]])
    
    st.success(f"Predicted Salary: {prediction[0]:.2f}")