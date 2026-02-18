import streamlit as st
import pandas as pd
import joblib

# ================= PAGE CONFIG =================
st.set_page_config(page_title="Churn Prediction", layout="wide")
st.title("Customer Churn Prediction System")

# ================= LOAD PIPELINE =================
@st.cache_resource
def load_pipeline():
    return joblib.load("churn_pipeline.pkl")   # change path if needed

pipeline = load_pipeline()
st.session_state.pipeline = pipeline

# ================= USER INPUT =================
st.header("Enter Customer Details")

gender = st.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
Partner = st.selectbox("Partner", ["Yes", "No"])
Dependents = st.selectbox("Dependents", ["Yes", "No"])

tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

Contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
PaymentMethod = st.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)

MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, value=50.0)
TotalCharges = st.number_input("Total Charges", min_value=0.0, value=500.0)

# ================= CREATE INPUT DATAFRAME =================
input_dict = {
    "gender": gender,
    "SeniorCitizen": SeniorCitizen,
    "Partner": Partner,
    "Dependents": Dependents,
    "tenure": tenure,
    "PhoneService": PhoneService,
    "InternetService": InternetService,
    "Contract": Contract,
    "PaymentMethod": PaymentMethod,
    "MonthlyCharges": MonthlyCharges,
    "TotalCharges": TotalCharges
}

input_df = pd.DataFrame([input_dict])

# ================= PREDICTION =================
if st.button("Predict Churn"):

    # 🔴 FIX 1: Ensure same columns as training
    expected_cols = st.session_state.pipeline.feature_names_in_
    input_df = input_df.reindex(columns=expected_cols)

    # 🔴 FIX 2: Convert numeric columns
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    for col in num_cols:
        if col in input_df.columns:
            input_df[col] = pd.to_numeric(input_df[col], errors="coerce")

    # 🔴 FIX 3: Fill missing values
    input_df = input_df.fillna(0)

    # ================= PREDICT =================
    prediction = st.session_state.pipeline.predict(input_df)[0]
    prob = st.session_state.pipeline.predict_proba(input_df)[0][1]

    # ================= OUTPUT =================
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ Customer is likely to CHURN (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Customer is likely to STAY (Probability: {1-prob:.2f})")

    st.write("### Model Input Data")
    st.dataframe(input_df)
