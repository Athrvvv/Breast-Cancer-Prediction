import streamlit as st
import numpy as np
import pandas as pd
import joblib

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="Breast Cancer Prediction",
    layout="wide"
)

# ==============================
# LOAD MODEL ARTIFACTS
# ==============================
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("features.pkl")

# ==============================
# LOAD DATASET MEANS (for defaults)
# ==============================
# (Safe trick: recreate small dataframe to get means)
from ucimlrepo import fetch_ucirepo
dataset = fetch_ucirepo(id=17)
X = dataset.data.features
feature_means = X.mean()

# ==============================
# TITLE
# ==============================
st.title("🩺 Breast Cancer Prediction System")
st.markdown(
    """
    This application predicts whether a breast tumor is  
    **Benign** or **Malignant** using a Machine Learning model.
    """
)

# ==============================
# SIDEBAR INPUTS
# ==============================
st.sidebar.header("🔢 Tumor Measurements")

def user_input_features():
    input_data = {}

    # Grouping features for better UI
    groups = {
        "Mean Features": feature_names[:10],
        "Standard Error Features": feature_names[10:20],
        "Worst Features": feature_names[20:]
    }

    for group_name, features in groups.items():
        st.sidebar.subheader(group_name)

        for feature in features:
            input_data[feature] = st.sidebar.number_input(
                label=feature,
                min_value=0.0,
                value=float(feature_means[feature]),
                step=0.01
            )

    return pd.DataFrame([input_data])

input_df = user_input_features()

# ==============================
# PREDICTION
# ==============================
st.markdown("---")

if st.button("🔍 Predict Tumor Type"):
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)
    prediction_proba = model.predict_proba(scaled_input)

    st.subheader("📌 Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ **Malignant Tumor Detected**")
    else:
        st.success("✅ **Benign Tumor Detected**")

    st.subheader("📊 Prediction Probability")
    col1, col2 = st.columns(2)

    col1.metric("Benign", f"{prediction_proba[0][0]*100:.2f}%")
    col2.metric("Malignant", f"{prediction_proba[0][1]*100:.2f}%")

# ==============================
# FOOTER
# ==============================
st.markdown("---")
st.markdown(
    """
    **Dataset:** UCI Breast Cancer Wisconsin (Diagnostic)  
    **Model:** Logistic Regression  
    **Deployed using:** Streamlit
    """
)
