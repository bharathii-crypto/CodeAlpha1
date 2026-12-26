import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Credit Scoring Prediction",
    page_icon="💳",
    layout="wide"
)

# App heading
st.title("💳 Credit Scoring Prediction")
st.write(
    "Enter customer details below to predict their creditworthiness."
)

st.divider()


# Load model and dataset
@st.cache_resource
def load_files():
    saved_model = joblib.load("credit_scoring_model.pkl")
    dataset = pd.read_csv("credit_data.csv")

    return saved_model, dataset


try:
    saved, df = load_files()

    model = saved["model"]
    scaler = saved["scaler"]
    features = saved["features"]
    encoder = saved["encoder"]

    # Remove target column
    if "class" not in df.columns:
        st.error("The dataset must contain a 'class' column.")
        st.stop()

    X = df.drop(columns=["class"])

    st.subheader("👤 Customer Details")

    user_input = {}

    col1, col2 = st.columns(2)

    # Input fields
    for i, column in enumerate(X.columns):

        series = X[column]

        with (col1 if i % 2 == 0 else col2):

            if pd.api.types.is_numeric_dtype(series):

                minimum = float(series.min())
                maximum = float(series.max())
                default = float(series.median())

                user_input[column] = st.number_input(
                    column.replace("_", " ").title(),
                    min_value=minimum,
                    max_value=maximum,
                    value=default
                )

            else:

                choices = sorted(
                    series.dropna().astype(str).unique().tolist()
                )

                user_input[column] = st.selectbox(
                    column.replace("_", " ").title(),
                    choices
                )

    st.divider()

    # Prediction button
    if st.button("🔍 Predict Credit Score", type="primary"):

        input_df = pd.DataFrame([user_input])

        # Encode categorical values
        input_encoded = pd.get_dummies(
            input_df,
            drop_first=True
        )

        # Match training features
        input_encoded = input_encoded.reindex(
            columns=features,
            fill_value=0
        )

        # Scale input
        input_scaled = scaler.transform(input_encoded)

        # Make prediction
        prediction = model.predict(input_scaled)

        result = encoder.inverse_transform(prediction)[0]

        st.subheader("📊 Prediction Result")

        if str(result).lower() == "good":
            st.success("✅ GOOD CREDIT RATING")
            st.write("The customer is classified as having good credit.")
        else:
            st.error("⚠️ BAD CREDIT RATING")
            st.write("The customer is classified as having bad credit.")

        st.write("**Predicted Category:**", result)

        # Prediction probability
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_scaled)[0]

            st.subheader("Prediction Confidence")

            for label, probability in zip(
                encoder.classes_,
                probabilities
            ):
                st.write(
                    f"{label}: {probability * 100:.2f}%"
                )

except FileNotFoundError as error:

    st.error(f"Required file not found: {error}")
    st.info(
        "Keep app.py, credit_data.csv and "
        "credit_scoring_model.pkl in the same folder."
    )

except Exception as error:

    st.error(f"Something went wrong: {error}")