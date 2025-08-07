import streamlit as st
import numpy as np
import joblib

# Load model, scaler, and feature columns
model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.title("❤️ Heart Disease Risk Prediction")
st.markdown("Fill the details below to predict if a person is at **High Risk** or **Low Risk** of Heart Disease.")

# Input fields
user_input = {}
user_input['Age'] = st.slider("Age", 18, 100, 50)
user_input['Sex'] = st.radio("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
user_input['Chest pain type'] = st.selectbox("Chest Pain Type (1–4)", [1, 2, 3, 4])
user_input['BP'] = st.slider("Resting Blood Pressure", 90, 200, 130)
user_input['Cholesterol'] = st.slider("Cholesterol", 100, 600, 250)
user_input['FBS over 120'] = st.radio("Fasting Blood Sugar > 120 mg/dl", [0, 1])
user_input['EKG results'] = st.selectbox("Resting EKG Results", [0, 1, 2])
user_input['Max HR'] = st.slider("Maximum Heart Rate Achieved", 70, 210, 150)
user_input['Exercise angina'] = st.radio("Exercise Induced Angina", [0, 1])
user_input['ST depression'] = st.slider("ST Depression", 0.0, 6.5, 1.0)
user_input['Slope of ST'] = st.selectbox("Slope of ST Segment", [1, 2, 3])
user_input['Number of vessels fluro'] = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
user_input['Thallium'] = st.selectbox("Thallium Stress Test Result", [3, 6, 7])

# Prediction
if st.button("Predict Risk"):
    input_array = np.array([user_input[col] for col in columns]).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)[0]
    
    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease Detected!")
    else:
        st.success("✅ Low Risk of Heart Disease")

