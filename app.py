
import streamlit as st
import pandas as pd
import joblib

# Load saved models
bundle = joblib.load("models.pkl")

models = {
    "Linear Regression": bundle["linear_regression"],
    "Logistic Regression": bundle["logistic_regression"],
    "Linear SVM": bundle["svm"]
}

scaler = bundle["scaler"]
features = bundle["feature_names"]

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🎗️",
    layout="wide"
)

# Title
st.title("🎗️ Breast Cancer Classification")
st.write(
    "Machine Learning based educational classification system"
)

st.warning(
    "Educational demonstration only. "
    "This application is not a medical diagnostic tool."
)

# Sidebar
st.sidebar.header("Model Selection")

selected_model = st.sidebar.selectbox(
    "Choose Machine Learning Model",
    list(models.keys())
)

st.subheader("Upload Patient Data")

st.write(
    "Upload a CSV file containing the 30 required features."
)

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

# Download sample template
with open("template.csv", "rb") as file:
    st.download_button(
        label="Download Sample CSV Template",
        data=file,
        file_name="breast_cancer_template.csv",
        mime="text/csv"
    )

if uploaded_file is not None:

    input_data = pd.read_csv(uploaded_file)

    # Check required columns
    missing_columns = [
        col for col in features
        if col not in input_data.columns
    ]

    if missing_columns:
        st.error(
            f"Missing required features: {missing_columns}"
        )

    elif input_data[features].isnull().any().any():
        st.error("Please remove missing values from your CSV.")

    elif not all(
        pd.api.types.is_numeric_dtype(input_data[col])
        for col in features
    ):
        st.error("All features must contain numeric values.")

    else:
        st.subheader("Uploaded Data")
        st.dataframe(input_data[features].head())

        if st.button("Predict"):

            # Apply the saved scaler
            scaled_data = scaler.transform(
                input_data[features]
            )

            model = models[selected_model]

            if selected_model == "Linear Regression":
                predictions = (
                    model.predict(scaled_data) >= 0.5
                ).astype(int)
            else:
                predictions = model.predict(scaled_data)

            st.subheader("Prediction Results")

            results = []

            for prediction in predictions:

                diagnosis = (
                    "Benign"
                    if prediction == 1
                    else "Malignant"
                )

                results.append(diagnosis)

            output = input_data.copy()
            output["Predicted Diagnosis"] = results

            st.dataframe(output)

            st.success("Prediction completed!")

            st.download_button(
                "Download Predictions",
                output.to_csv(index=False),
                file_name="predictions.csv",
                mime="text/csv"
            )

# Model comparison
st.divider()

st.subheader("Model Performance Comparison")

comparison = pd.read_csv("comparison.csv")

st.dataframe(
    comparison,
    use_container_width=True
)
