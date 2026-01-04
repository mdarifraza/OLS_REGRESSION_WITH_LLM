import streamlit as st
import numpy as np
from regression import calculate_ols
from visualization import plot_regression
from llm_handler import ask_llm


st.title("📊 OLS Regression with GROQ LLM")

# Dataset
X = np.array([2,9,5,5,3,7,1,8,6,2])
Y = np.array([69,98,82,77,71,84,55,94,84,64])

# Calculate regression
b0, b1, y_pred = calculate_ols(X, Y)

st.subheader("Regression Equation")
st.write(f"y = {b1:.2f}x + {b0:.2f}")

# User Input for Prediction
hours = st.number_input("Enter hours studied to predict grade", min_value=0.0, step=0.5)

if st.button("Predict Grade"):
    predicted_grade = b0 + b1 * hours
    st.success(f"Predicted Grade: {predicted_grade:.2f}")
    fig = plot_regression(X, Y, b0, b1, X_new=hours, Y_new=predicted_grade)
    st.pyplot(fig)

# User can ask LLM questions
st.subheader("Ask LLM about regression")
user_question = st.text_input("Type your question here (e.g., What is b0?)")

if st.button("Ask LLM"):
    answer = ask_llm(user_question, b0=b0, b1=b1)
    st.write(answer)
