
import streamlit as st
import joblib
from sklearn.datasets import load_iris

model = joblib.load("iris_model.pkl")
iris = load_iris()

st.title("Iris Flower Prediction")
st.write("Enter flower measurements to predict the flower type.")

st.header("Flower Measurements")

sepal_length = st.slider(
    "Sepal Length (cm)", 4.0, 8.0, 5.1
)

sepal_width = st.slider(
    "Sepal Width (cm)", 2.0, 4.5, 3.5
)

petal_length = st.slider(
    "Petal Length (cm)", 1.0, 7.0, 1.4
)

petal_width = st.slider(
    "Petal Width (cm)", 0.1, 2.5, 0.2
)

if st.button("Predict Flower"):
    input_data = [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]

    prediction = model.predict(input_data)

    flower_name = iris.target_names[prediction[0]]

    st.success("Predicted Flower: " + flower_name)
