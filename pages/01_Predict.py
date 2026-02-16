import os
import sys
import joblib
import streamlit as st
import pandas as pd

# =====================================
# PAGE CONFIG
# =====================================
st.set_page_config(
    page_title="Churn Prediction App",
    page_icon="",
    layout="wide"
)

st.title("Select a Model and Predict the Future")

# =====================================
# LOAD MODELS
# =====================================
@st.cache_resource(show_spinner="Loading AdaBoost model...")
def load_adaboost():
    return joblib.load("models/adaboost.joblib")

@st.cache_resource(show_spinner="Loading Logistic Regression model...")
def load_logistic():
    return joblib.load("models/logisticregression.joblib")

@st.cache_resource(show_spinner="Loading Random Forest model...")
def load_randomforest():
    return joblib.load("models/randomforest.joblib")

# =====================================
# SESSION STATE
# =====================================
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

if "selected_model" not in st.session_state:
    st.session_state.selected_model = None

if "button_clicked" not in st.session_state:
    st.session_state.button_clicked = False

# =====================================
# MODEL SELECTION BUTTONS
# =====================================
def select_model():
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Adaboost"):
            st.session_state.pipeline = load_adaboost()
            st.session_state.selected_model = "Adaboost"

    with col2:
        if st.button("Logistic Regression"):
            st.session_state.pipeline = load_logistic()
            st.session_state.selected_model = "Logistic Regression"

    with col3:
        if st.button("Random Forest"):
            st.session_state.pipeline = load_randomforest()
            st.session_state.selected_model = "Random Forest"

select_model()

if st.session_state.selected_model:
    st.success(f"Selected Model: {st.session_state.selected_model}")
else:
    st.warning("Please select a model to continue")

# =====================================
# INPUT FORM
# =====================================
with st.form("input_features"):

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.subheader("Demographics")
        gender = st.radio("gender", ["Male", "Female"], horizontal=True)
        seniorcitizen = st.radio("seniorcitizen", [0, 1], horizontal=True)
        partner = st.radio("partner", ["Yes", "No"], horizontal=True)
        dependents = st.radio("dependents", ["Yes", "No"], horizontal=True)

    with col2:
        st.subheader("Basic Services")
        phoneservice = st.radio("phoneservice", ["Yes", "No"], horizontal=True)
        multiplelines = st.radio("multiplelines", ["Yes", "No"], horizontal=True)
        internetservice = st.selectbox("internetservice", ["DSL", "Fiber optic", "No"])
        onlinesecurity = st.radio("onlinesecurity", ["Yes", "No"], horizontal=True)

    with col3:
        st.subheader("Other Services")
        onlinebackup = st.radio("onlinebackup", ["Yes", "No"], horizontal=True)
        deviceprotection = st.radio("deviceprotection", ["Yes", "No"], horizontal=True)
        techsupport = st.radio("techsupport", ["Yes", "No"], horizontal=True)
        streamingtv = st.radio("streamingtv", ["Yes", "No"], horizontal=True)
        streamingmovies = st.radio("streamingmovies", ["Yes", "No"], horizontal=True)

    with col4:
        st.subheader("Billing")
        contract = st.selectbox("contract", ["Month-to-month", "One year", "Two year"])
        paperlessbilling = st.radio("paperlessbilling", ["Yes", "No"], horizontal=True)
        paymentmethod = st.selectbox(
            "paymentmethod",
            [
                "Electronic check",
                "Credit card (automatic)",
                "Mailed check",
                "Bank transfer (automatic)"
            ]
        )

    col5, col6, col7 = st.columns(3)

    with col5:
        tenure = st.slider("tenure", 1, 72)

    with col6:
        monthlycharges = st.slider("monthlycharges", 10, 200)

    with col7:
        totalcharges = tenure * monthlycharges
        st.metric("totalcharges", totalcharges)

    submit = st.form_submit_button("Submit")

# =====================================
# PREDICTION
# =====================================
if submit:

    if st.session_state.pipeline is None:
        st.error("No model selected")
        sys.exit()

    input_df = pd.DataFrame({
        "tenure": [tenure],
        "monthlycharges": [monthlycharges],
        "totalcharges": [totalcharges],
        "gender": [gender],
        "seniorcitizen": [seniorcitizen],
        "partner": [partner],
        "dependents": [dependents],
        "phoneservice": [phoneservice],
        "multiplelines": [multiplelines],
        "internetservice": [internetservice],
        "onlinesecurity": [onlinesecurity],
        "onlinebackup": [onlinebackup],
        "deviceprotection": [deviceprotection],
        "techsupport": [techsupport],
        "streamingtv": [streamingtv],
        "streamingmovies": [streamingmovies],
        "contract": [contract],
        "paperlessbilling": [paperlessbilling],
        "paymentmethod": [paymentmethod]
    })

    prediction = st.session_state.pipeline.predict(input_df)[0]
    probability = st.session_state.pipeline.predict_proba(input_df)[0]

    churn_prob = round(probability[1] * 100, 2)
    stay_prob = round(probability[0] * 100, 2)

    st.markdown("### Prediction Result")

    if prediction == 1:
        st.error(f"Customer is likely to CHURN ({churn_prob}%)")
    else:
        st.success(f"Customer is likely to STAY ({stay_prob}%)")

    # =====================================
    # SAVE HISTORY
    # =====================================
    input_df["prediction"] = "Churn" if prediction == 1 else "Stay"
    input_df["churn_probability_%"] = churn_prob
    input_df["stay_probability_%"] = stay_prob
    input_df["model_used"] = st.session_state.selected_model

    os.makedirs("Data", exist_ok=True)
    history_path = "Data/history.csv"

    if os.path.exists(history_path):
        history = pd.read_csv(history_path)
        history = pd.concat([history, input_df], ignore_index=True)
    else:
        history = input_df

    history.to_csv(history_path, index=False)

    st.session_state.button_clicked = True

# =====================================
# TRY ANOTHER MODEL
# =====================================
if st.session_state.button_clicked:
    response = st.radio("Do you want to try another model?", ["No", "Yes"])
    if response == "Yes":
        st.session_state.pipeline = None
        st.session_state.selected_model = None
        st.session_state.button_clicked = False
        st.rerun()
