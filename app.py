
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🎗️",
    layout="wide"
)

# Load trained models
bundle = joblib.load("models.pkl")

models = {
    "Linear Regression": bundle["linear_regression"],
    "Logistic Regression": bundle["logistic_regression"],
    "Linear SVM": bundle["svm"]
}

scaler = bundle["scaler"]
features = bundle["feature_names"]

# Main page
st.title("🎗️ Breast Cancer Classification")

st.write(
    "Machine Learning Based Breast Cancer Classification System"
)

st.warning(
    "Educational demonstration only. "
    "This application is NOT a medical diagnostic tool."
)

st.divider()

# Step 1: Select model
st.header("1. Select Machine Learning Model")

selected_model = st.selectbox(
    "Choose an algorithm:",
    list(models.keys())
)

st.divider()

# Step 2: Upload data
st.header("2. Upload Your Data")

try:
    with open("template.csv", "rb") as file:
        st.download_button(
            label="Download Sample CSV Template",
            data=file,
            file_name="template.csv",
            mime="text/csv"
        )
except FileNotFoundError:
    st.info("Template file is not available.")

uploaded_file = st.file_uploader(
    "Upload CSV file containing the 30 features",
    type=["csv"]
)

# Step 3: Prediction
if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        if data.empty:
            st.error("The uploaded file is empty.")

        else:
            missing_features = [
                col for col in features
                if col not in data.columns
            ]

            if missing_features:
                st.error(
                    f"Missing features: {missing_features}"
                )

            else:
                X_input = data[features].copy()

                # Validate data
                X_input = X_input.apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if X_input.isnull().values.any():
                    st.error(
                        "The CSV contains missing or non-numeric values."
                    )

                elif not np.isfinite(X_input.to_numpy()).all():
                    st.error(
                        "The CSV contains invalid infinite values."
                    )

                else:
                    # Apply saved scaler exactly once
                    X_scaled = scaler.transform(X_input)

                    # Predict using selected model
                    predictions = models[selected_model].predict(
                        X_scaled
                    )

                    # Convert Linear Regression output to classes
                    if selected_model == "Linear Regression":
                        predictions = (
                            predictions >= 0.5
                        ).astype(int)

                    results = [
                        "Malignant" if int(pred) == 0 else "Benign"
                        for pred in predictions
                    ]

                    st.divider()
                    st.header("3. Prediction Results")

                    st.write(
                        f"Selected Model: **{selected_model}**"
                    )

                    for i, result in enumerate(results):

                        if result == "Malignant":
                            st.error(
                                f"Sample {i + 1}: 🔴 Malignant"
                            )
                        else:
                            st.success(
                                f"Sample {i + 1}: 🟢 Benign"
                            )

                    # Download results
                    output = data.copy()
                    output["Prediction"] = results

                    st.divider()
                    st.header("4. Download Results")

                    st.download_button(
                        label="Download Prediction Results",
                        data=output.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="prediction_results.csv",
                        mime="text/csv"
                    )

    except Exception as e:
        st.error(f"An error occurred: {e}")
