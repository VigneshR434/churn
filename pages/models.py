import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
import joblib
import os

def train_models():

    print("Loading dataset...")
    df = pd.read_csv("Data/Dataset.csv")

    # ------------------------------
    # FIX TARGET COLUMN
    # ------------------------------
    df["Churn"] = df["Churn"].astype(str).str.strip().str.lower()
    df["Churn"] = df["Churn"].replace({
        "yes": 1, "no": 0,
        "1": 1, "0": 0,
        "true": 1, "false": 0
    })
    df = df[df["Churn"].isin([0, 1])]
    df["Churn"] = df["Churn"].astype(int)

    # ----------------------------------------
    # USE ONLY FEATURES USED IN 01_Predict.py
    # ----------------------------------------
    feature_cols = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges"
    ]

    # Filter only needed columns
    df = df[feature_cols + ["Churn"]]

    X = df[feature_cols]
    y = df["Churn"]

    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    print("\nUsing consistent columns with 01_Predict.py:")
    print("Categorical:", categorical_cols)
    print("Numerical:", numerical_cols)

    # Preprocessing
    categorical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    numerical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', categorical_pipeline, categorical_cols),
            ('num', numerical_pipeline, numerical_cols)
        ]
    )

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Models
    logreg_model = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('classifier', LogisticRegression(max_iter=2000))
    ])

    rf_model = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=200))
    ])

    ada_model = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('classifier', AdaBoostClassifier(n_estimators=150))
    ])

    gb_model = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('classifier', GradientBoostingClassifier())
    ])

    # Train models
    print("\nTraining Logistic Regression...")
    logreg_model.fit(X_train, y_train)

    print("Training Random Forest...")
    rf_model.fit(X_train, y_train)

    print("Training AdaBoost...")
    ada_model.fit(X_train, y_train)

    print("Training GradientBoosting...")
    gb_model.fit(X_train, y_train)

    # Save models
    os.makedirs("models", exist_ok=True)
    joblib.dump(logreg_model, "models/logisticregression.joblib")
    joblib.dump(rf_model, "models/randomforest.joblib")
    joblib.dump(ada_model, "models/adaboost.joblib")
    joblib.dump(gb_model, "models/gradientboost.joblib")

    # Save encoder (Streamlit uses this)
    fitted_encoder = logreg_model.named_steps['preprocess'].named_transformers_['cat']
    encoder_only = fitted_encoder.named_steps['encoder']
    joblib.dump(encoder_only, "models/encoder.joblib")

    print("\nAll models and encoder saved successfully!")
    print("These models are now 100% compatible with 01_Predict.py")


if __name__ == "__main__":
    train_models()
