# train_models.py
# This file trains machine learning models for three diseases:
# 1. Diabetes
# 2. Heart Disease
# 3. Liver Disease
#
# After running this file, it will save trained models in the "models" folder.
# These models are then used by app.py to make predictions.
#
# How to run:
#   python train_models.py
#
# Required libraries:
#   pip install scikit-learn pandas numpy joblib flask

import os
import numpy as np
import pandas as pd
import joblib
import warnings

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings("ignore")

# -------------------------------------------------------
# FOLDER SETUP
# -------------------------------------------------------

# Get the folder where this file is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Folder paths for datasets and models
DATASETS_FOLDER = os.path.join(BASE_DIR, "datasets")
MODELS_FOLDER   = os.path.join(BASE_DIR, "models")

# Create models folder if it doesn't exist
os.makedirs(MODELS_FOLDER, exist_ok=True)


# =====================================================
# 1. DIABETES MODEL
# =====================================================

def train_diabetes():
    print("\n" + "=" * 50)
    print("  Training Diabetes Model...")
    print("=" * 50)

    # Load the dataset
    df = pd.read_csv(os.path.join(DATASETS_FOLDER, "diabetes.csv"))
    print(f"  Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # These columns have 0 as missing values (medically impossible to be 0)
    # So we replace 0 with the average value of that column
    fix_columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in fix_columns:
        avg_value = df[col][df[col] != 0].mean()
        df[col]   = df[col].replace(0, avg_value)

    print("  Replaced invalid 0 values with column averages")

    # Separate features (X) and target/label (y)
    feature_columns = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
    ]
    X = df[feature_columns]
    y = df["Outcome"]

    # Split data into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale the features (make all values in same range)
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Train the model
    model = RandomForestClassifier(
        n_estimators=200,  # 200 decision trees
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Check accuracy
    predictions = model.predict(X_test)
    accuracy    = accuracy_score(y_test, predictions)
    print(f"\n  Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, predictions, target_names=["No Diabetes", "Diabetes"]))

    # Save model and scaler to files
    joblib.dump(model,  os.path.join(MODELS_FOLDER, "diabetes_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_FOLDER, "diabetes_scaler.pkl"))
    print("  Saved: diabetes_model.pkl and diabetes_scaler.pkl")

    return accuracy


# =====================================================
# 2. HEART DISEASE MODEL
# =====================================================

def train_heart():
    print("\n" + "=" * 50)
    print("  Training Heart Disease Model...")
    print("=" * 50)

    # Load the dataset
    df = pd.read_csv(os.path.join(DATASETS_FOLDER, "heart.csv"))
    print(f"  Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # Fill any missing values with the median of each column
    df = df.fillna(df.median(numeric_only=True))

    # Separate features and target
    feature_columns = [
        "age", "sex", "chest pain type", "resting bp s", "cholesterol",
        "fasting blood sugar", "resting ecg", "max heart rate",
        "exercise angina", "oldpeak", "ST slope"
    ]
    X = df[feature_columns]
    y = df["target"]

    # Split into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler  = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Convert back to DataFrame so column names are preserved
    # (RandomForest needs this when trained with named columns)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_columns)
    X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=feature_columns)

    # Train the model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    # Check accuracy
    predictions = model.predict(X_test_scaled)
    accuracy    = accuracy_score(y_test, predictions)
    print(f"\n  Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, predictions, target_names=["No Disease", "Heart Disease"]))

    # Save model and scaler
    joblib.dump(model,  os.path.join(MODELS_FOLDER, "heart_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_FOLDER, "heart_scaler.pkl"))
    print("  Saved: heart_model.pkl and heart_scaler.pkl")

    return accuracy


# =====================================================
# 3. LIVER DISEASE MODEL
# =====================================================

def train_liver():
    print("\n" + "=" * 50)
    print("  Training Liver Disease Model...")
    print("=" * 50)

    # Load the dataset
    df = pd.read_csv(os.path.join(DATASETS_FOLDER, "indian_liver_patient.csv"))
    print(f"  Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # Convert Gender column from text to numbers (Male=1, Female=0)
    label_encoder  = LabelEncoder()
    df["Gender"]   = label_encoder.fit_transform(df["Gender"])

    # Convert target column: 1 = has disease, 0 = no disease
    # Original dataset: 1 = patient, 2 = non-patient
    df["Dataset"] = df["Dataset"].map({1: 1, 2: 0})

    # Fill any missing values with median
    df = df.fillna(df.median(numeric_only=True))

    # Separate features and target
    feature_columns = [
        "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
        "Alkaline_Phosphotase", "Alamine_Aminotransferase",
        "Aspartate_Aminotransferase", "Total_Protiens",
        "Albumin", "Albumin_and_Globulin_Ratio"
    ]
    X = df[feature_columns]
    y = df["Dataset"]

    # Split into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Train the model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Check accuracy
    predictions = model.predict(X_test)
    accuracy    = accuracy_score(y_test, predictions)
    print(f"\n  Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, predictions, target_names=["Healthy", "Liver Disease"]))

    # Save model and scaler
    joblib.dump(model,  os.path.join(MODELS_FOLDER, "liver_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_FOLDER, "liver_scaler.pkl"))
    print("  Saved: liver_model.pkl and liver_scaler.pkl")

    return accuracy


# =====================================================
# MAIN — Run all three trainings
# =====================================================

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  AI Healthcare — Model Training")
    print("=" * 50)

    diabetes_acc = train_diabetes()
    heart_acc    = train_heart()
    liver_acc    = train_liver()

    print("\n" + "=" * 50)
    print("  ALL MODELS TRAINED SUCCESSFULLY!")
    print("=" * 50)
    print(f"  Diabetes Model Accuracy  : {diabetes_acc * 100:.2f}%")
    print(f"  Heart Disease Accuracy   : {heart_acc    * 100:.2f}%")
    print(f"  Liver Disease Accuracy   : {liver_acc    * 100:.2f}%")
    print("=" * 50)
    print("\n  Models saved in: ./models/")
    print("  Now run:  python app.py")
    print("  Then open: http://localhost:5000\n")
