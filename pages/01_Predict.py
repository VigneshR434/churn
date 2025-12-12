import os
import streamlit as st
import pandas as pd
import sys
import joblib
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Churn Prediction App",
    layout='wide'
)

st.title('Select a Model and Predict the Future')

# -------------------------------------------------------
# MODEL LOADERS
# -------------------------------------------------------
@st.cache_resource(show_spinner='Loading AdaBoost Model...')
def load_adaboost():
    return joblib.load('./models/adaboost.joblib')

@st.cache_resource(show_spinner='Loading Logistic Regression Model...')
def load_logisticreg():
    return joblib.load('./models/logisticregression.joblib')

@st.cache_resource(show_spinner='Loading Random Forest Model...')
def load_randomforest():
    return joblib.load('./models/randomforest.joblib')


# -------------------------------------------------------
# SESSION STATE INIT
# -------------------------------------------------------
if 'pipeline' not in st.session_state:
    st.session_state['pipeline'] = None

if 'selected_model' not in st.session_state:
    st.session_state['selected_model'] = None

if 'button_clicked' not in st.session_state:
    st.session_state['button_clicked'] = False


# -------------------------------------------------------
# model selection buttons
# -------------------------------------------------------
def model_selection_buttons():
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button('Adaboost'):
            st.session_state['selected_model'] = 'adaboost'
            st.session_state['pipeline'] = load_adaboost()

    with col2:
        if st.button('Logistic Regression'):
            st.session_state['selected_model'] = 'logistic_regression'
            st.session_state['pipeline'] = load_logisticreg()

    with col3:
        if st.button('Random Forest'):
            st.session_state['selected_model'] = 'random_forest'
            st.session_state['pipeline'] = load_randomforest()


# -------------------------------------------------------
# PREDICTION FUNCTION
# -------------------------------------------------------
def make_prediction(features: pd.DataFrame, model):
    prediction = model.predict(features)
    probabilities = model.predict_proba(features)
    return prediction, probabilities


# -------------------------------------------------------
# MAIN PREDICT FUNCTION
# -------------------------------------------------------
def predict():

    model_selection_buttons()

    if st.session_state['selected_model'] is None:
        st.warning('Please select a model above to continue')
        return
    else:
        st.success(f"Selected model: {st.session_state['selected_model']}")

    # -------------------------------------------------------
    # USER INPUT FORM
    # -------------------------------------------------------
    with st.form('input_features'):

        col1, col2, col3, col4 = st.columns(4)

        # COLUMN 1
        with col1:
            gender = st.radio('Gender', ['Male', 'Female'])
            SeniorCitizen = st.radio('Senior Citizen', [0, 1])
            Partner = st.radio('Partner', ['Yes', 'No'])
            Dependents = st.radio('Dependents', ['Yes', 'No'])

        # COLUMN 2
        with col2:
            PhoneService = st.radio('PhoneService', ['Yes', 'No'])
            MultipleLines = st.radio('MultipleLines', ['Yes', 'No'])
            InternetService = st.radio('InternetService', ['Fiber optic', 'DSL', 'No'])
            OnlineSecurity = st.radio('OnlineSecurity', ['Yes', 'No'])

        # COLUMN 3
        with col3:
            OnlineBackup = st.radio('OnlineBackup', ['Yes', 'No'])
            DeviceProtection = st.radio('DeviceProtection', ['Yes', 'No'])
            TechSupport = st.radio('TechSupport', ['Yes', 'No'])
            StreamingTV = st.radio('StreamingTV', ['Yes', 'No'])
            StreamingMovies = st.radio('StreamingMovies', ['Yes', 'No'])

        # COLUMN 4
        with col4:
            Contract = st.radio('Contract', ['Month-to-month', 'One year', 'Two year'])
            PaperlessBilling = st.radio('PaperlessBilling', ['Yes', 'No'])
            PaymentMethod = st.radio('PaymentMethod',
                                     ['Electronic check', 'Credit card (automatic)',
                                      'Mailed check', 'Bank transfer (automatic)'])

        col5, col6, col7 = st.columns(3)

        with col5:
            tenure = st.slider('Tenure', 1, 71, 1)

        with col6:
            MonthlyCharges = st.slider('Monthly Charges', 1, 150)

        with col7:
            TotalCharges = MonthlyCharges * tenure
            st.metric('Total Charges', TotalCharges)

        submit = st.form_submit_button('Submit')

    # -------------------------------------------------------
    # PROCESS SUBMISSION
    # -------------------------------------------------------
    if submit:
        st.session_state['button_clicked'] = True

        # Correct column names EXACTLY matching train model
        input_features = pd.DataFrame({
            'gender': [gender],
            'SeniorCitizen': [SeniorCitizen],
            'Partner': [Partner],
            'Dependents': [Dependents],
            'tenure': [tenure],
            'PhoneService': [PhoneService],
            'MultipleLines': [MultipleLines],
            'InternetService': [InternetService],
            'OnlineSecurity': [OnlineSecurity],
            'OnlineBackup': [OnlineBackup],
            'DeviceProtection': [DeviceProtection],
            'TechSupport': [TechSupport],
            'StreamingTV': [StreamingTV],
            'StreamingMovies': [StreamingMovies],
            'Contract': [Contract],
            'PaperlessBilling': [PaperlessBilling],
            'PaymentMethod': [PaymentMethod],
            'MonthlyCharges': [MonthlyCharges],
            'TotalCharges': [TotalCharges]
        })

        # KEEP data types correct (no astype to object)
        pred_features = input_features.copy()

        # Ensure model exists
        if st.session_state['pipeline'] is None:
            st.error("Model not loaded. Please select a model.")
            return

        # Actual prediction
        prediction, probabilities = make_prediction(pred_features, st.session_state['pipeline'])

        # Convert output
        prediction_label = 'Stay' if prediction[0] == 0 else 'Churn'
        proba_df = pd.DataFrame(probabilities).T
        stay_proba = round(proba_df[0][0] * 100, 2)
        churn_proba = round(proba_df[0][1] * 100, 2)

        # Display result
        st.subheader("Prediction Result")
        if prediction_label == 'Stay':
            st.success(f"The customer has a {stay_proba}% probability of staying")
        else:
            st.error(f"The customer is likely to churn with a {churn_proba}% probability")

        # Save history
        input_features['prediction'] = [prediction_label]
        input_features['churn probability %'] = [churn_proba]
        input_features['remain probability %'] = [stay_proba]
        input_features['model_used'] = [st.session_state['selected_model']]

        if os.path.exists('Data/history.csv'):
            history = pd.read_csv('Data/history.csv')
            history = pd.concat([history, input_features], ignore_index=True)
        else:
            history = input_features

        history.to_csv('Data/history.csv', index=False)


if __name__ == '__main__':
    predict()

    if st.session_state['button_clicked']:
        response = st.radio('Try another model?', ['No', 'Yes'])
        if response == 'Yes':
            st.session_state['button_clicked'] = False
            st.session_state['selected_model'] = None
            st.session_state['pipeline'] = None
            st.rerun()
