import numpy as np
import streamlit as st
from sklearn.linear_model import LinearRegression

# Title
st.title("Marks Predictor")

# Data
X = np.array([1,2,3,4,5,6,7,8,9,10]).reshape(-1,1)
y = np.array([35,40,45,50,52,60,65,70,78,85])

# Model
model = LinearRegression()
model.fit(X, y)

# Input
hours = st.number_input("Enter hours studied:")

# Prediction
if st.button("Predict"):
    prediction = model.predict([[hours]])
    st.write("Predicted Marks:", prediction[0])