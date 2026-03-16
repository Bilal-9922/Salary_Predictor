import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Title
st.title("Salary Prediction App")

# Load dataset
df = pd.read_csv("Salary_Data.csv")

# Data preprocessing
df = df.fillna(df.mean())
df.rename(columns={'Salary':'Salarys'}, inplace=True)

# Features and target
X = df[['YearsExperience']]
y = df['Salarys']

# Train Test Split
xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=0)

# Model
model = LinearRegression()
model.fit(xtrain, ytrain)

# User Input
exp = st.number_input("Enter Years of Experience", min_value=0.0, max_value=50.0, step=0.5)

# Prediction
if st.button("Predict Salary"):
    
    prediction = model.predict([[exp]])
    
    st.success(f"Predicted Salary: {prediction[0]:.2f}")