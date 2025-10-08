# ==========================
# Diabetes Prediction App
# ==========================

# Loading the required libraries
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import joblib
import os

# ==========================
# Load Model Safely
# ==========================
model_path = 'logisticRegr.pkl'
classifier = None

if os.path.exists(model_path):
    try:
        # Try loading with joblib first
        classifier = joblib.load(model_path)
        st.sidebar.success("✅ Model loaded successfully (joblib).")
    except Exception as e1:
        st.sidebar.warning(f"⚠️ joblib load failed: {e1}")
        try:
            with open(model_path, 'rb') as f:
                classifier = pickle.load(f)
            st.sidebar.success("✅ Model loaded successfully (pickle).")
        except Exception as e2:
            st.sidebar.error(f"❌ Model could not be loaded: {e2}")
else:
    st.sidebar.error(f"❌ Model file not found: {model_path}")


# ==========================
# Streamlit UI
# ==========================
st.sidebar.header('Diabetes Prediction')

select = st.sidebar.selectbox('Select Form', ['Form 1'], key='form')

if not st.sidebar.checkbox("Hide", True, key='hide'):
    st.title('🩺 Diabetes Prediction (For females aged 21+)')
    st.write("Enter your details below:")

    name = st.text_input("Name:")
    pregnancy = st.number_input("No. of times pregnant:", min_value=0, step=1)
    glucose = st.number_input("Plasma Glucose Concentration:", min_value=0.0)
    bp = st.number_input("Diastolic Blood Pressure (mm Hg):", min_value=0.0)
    skin = st.number_input("Triceps Skin Fold Thickness (mm):", min_value=0.0)
    insulin = st.number_input("2-Hour Serum Insulin (mu U/ml):", min_value=0.0)
    bmi = st.number_input("Body Mass Index (weight in kg/(height in m)^2):", min_value=0.0)
    dpf = st.number_input("Diabetes Pedigree Function:", min_value=0.0)
    age = st.number_input("Age:", min_value=21, step=1)

    submit = st.button('Predict')

    if submit:
        if classifier is None:
            st.error("❌ Model not loaded properly. Check the .pkl file.")
        else:
            try:
                input_data = np.array([[pregnancy, glucose, bp, skin, insulin, bmi, dpf, age]])
                prediction = classifier.predict(input_data)[0]
                if prediction == 0:
                    st.success(f'🎉 Congratulations, {name}! You are **not diabetic.**')
                else:
                    st.error(f"😔 Sorry {name}, it seems like you are **diabetic.**")
            except Exception as e:
                st.error(f"Prediction error: {e}")
