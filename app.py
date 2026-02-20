import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_iris

# Load model
model = joblib.load("model.pkl")

# Load iris dataset for target names
iris = load_iris()
target_names = iris.target_names

# App Title
st.title("🌸 Iris Flower Classification App")

st.write("Enter the flower measurements below:")

# Input sliders
sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.4)
sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.4)
petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 1.3)
petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 0.2)

# Convert inputs to numpy array
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# Prediction button
if st.button("Predict"):
    prediction = model.predict(input_data)
    predicted_class = target_names[prediction][0]

    st.success(f"Predicted Iris Flower Type: {predicted_class}")