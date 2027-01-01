import streamlit as st
import joblib
import numpy as np
import json


model = joblib.load('linear_regression_model.pkl')


with open("min_max_values.json", "r") as json_file:
    min_max_values = json.load(json_file)


st.title("Bone Mineral Density (BMD) Prediction")
st.write("Enter the input values for prediction.")


age = st.number_input("Age", min_value=35, max_value=88, step=1, value=70)
weight_kg = st.number_input("Weight (kg)", min_value=36.0, max_value=96.0, step=0.5, value=64.0)
height_cm = st.number_input("Height (cm)", min_value=142.0, max_value=177.0, step=0.5, value=156.0)
waiting_time = st.number_input("Waiting Time", min_value=5, max_value=40, step=1, value=18)


sex = st.selectbox("Sex", options=["F", "M"])
fracture = st.selectbox("Fracture", options=["fracture", "no fracture"])
medication = st.selectbox("Medication", options=["Anticonvulsant", "Glucocorticoids", "No medication"])


def min_max_scale(value, min_val, max_val):
    return (value - min_val) / (max_val - min_val)


input_data = np.array([
    min_max_scale(age, *min_max_values['age']),
    min_max_scale(weight_kg, *min_max_values['weight_kg']),
    min_max_scale(height_cm, *min_max_values['height_cm']),
    min_max_scale(waiting_time, *min_max_values['waiting_time']),
    int(sex == "F"), int(sex == "M"),
    int(fracture == "fracture"), int(fracture == "no fracture"),
    int(medication == "Anticonvulsant"),
    int(medication == "Glucocorticoids"),
    int(medication == "No medication")
]).reshape(1, -1)


if st.button("Predict BMD"):
    prediction = model.predict(input_data)
    st.success(f"Predicted BMD: {prediction[0]:.4f}")