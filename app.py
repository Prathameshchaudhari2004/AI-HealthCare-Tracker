# app.py
# This is the main backend file for the AI Healthcare Prediction System.
# It runs a web server using Flask and handles prediction requests.
#
# How to run:
#   python app.py
#
# Then open your browser and go to: http://localhost:5000

from flask import Flask, request, jsonify, send_from_directory
import joblib
import numpy as np
import pandas as pd
import os
import warnings

warnings.filterwarnings("ignore")

# Create the Flask app
app = Flask(__name__, static_folder="static")

# Path to the models folder
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# -------------------------------------------------------
# DISEASE SETTINGS
# This dictionary contains all the info for each disease:
# - feature names (what inputs we need from the user)
# - labels for the input fields
# - min/max range for each input
# - accuracy of the model
# - risk factors and prevention tips
# -------------------------------------------------------

DISEASE_CONFIG = {
    "diabetes": {
        "name":     "Diabetes",
        "accuracy": 0.87,
        "positive_label": "Diabetes Risk Detected",
        "negative_label": "Low Diabetes Risk",

        # These are the input fields the user will fill in
        "features": [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
        ],

        # Labels shown to the user on the form
        "feature_labels": {
            "Pregnancies":              "Pregnancies",
            "Glucose":                  "Glucose Level (mg/dL)",
            "BloodPressure":            "Blood Pressure (mmHg)",
            "SkinThickness":            "Skin Thickness (mm)",
            "Insulin":                  "Insulin (µU/mL)",
            "BMI":                      "BMI",
            "DiabetesPedigreeFunction": "Diabetes Pedigree Function",
            "Age":                      "Age (years)"
        },

        # Min, max, step and default value for each input slider
        "feature_ranges": {
            "Pregnancies":              {"min": 0,    "max": 17,  "step": 1,    "default": 1},
            "Glucose":                  {"min": 0,    "max": 200, "step": 1,    "default": 120},
            "BloodPressure":            {"min": 0,    "max": 130, "step": 1,    "default": 70},
            "SkinThickness":            {"min": 0,    "max": 100, "step": 1,    "default": 20},
            "Insulin":                  {"min": 0,    "max": 900, "step": 1,    "default": 80},
            "BMI":                      {"min": 0,    "max": 70,  "step": 0.1,  "default": 25.0},
            "DiabetesPedigreeFunction": {"min": 0,    "max": 2.5, "step": 0.01, "default": 0.47},
            "Age":                      {"min": 1,    "max": 120, "step": 1,    "default": 33}
        },

        "risk_factors": [
            "Family history of diabetes",
            "Obesity and physical inactivity",
            "High blood pressure",
            "Age over 45",
            "History of gestational diabetes"
        ],
        "prevention_tips": [
            "Maintain healthy body weight",
            "Stay physically active — 30 min/day",
            "Eat a balanced, low-sugar diet",
            "Monitor blood glucose regularly",
            "Manage stress and get adequate sleep"
        ]
    },

    "heart": {
        "name":     "Heart Disease",
        "accuracy": 0.92,
        "positive_label": "Heart Disease Risk Detected",
        "negative_label": "Low Heart Disease Risk",

        "features": [
            "age", "sex", "chest pain type", "resting bp s", "cholesterol",
            "fasting blood sugar", "resting ecg", "max heart rate",
            "exercise angina", "oldpeak", "ST slope"
        ],

        "feature_labels": {
            "age":                "Age (years)",
            "sex":                "Sex",
            "chest pain type":    "Chest Pain Type",
            "resting bp s":       "Resting Blood Pressure (mmHg)",
            "cholesterol":        "Serum Cholesterol (mg/dL)",
            "fasting blood sugar":"Fasting Blood Sugar > 120 mg/dL",
            "resting ecg":        "Resting ECG Results",
            "max heart rate":     "Max Heart Rate Achieved",
            "exercise angina":    "Exercise Induced Angina",
            "oldpeak":            "Oldpeak (ST Depression)",
            "ST slope":           "ST Slope"
        },

        "feature_ranges": {
            "age":                {"min": 1,   "max": 120, "step": 1,   "default": 45},
            "sex":                {"min": 0,   "max": 1,   "step": 1,   "default": 1},
            "chest pain type":    {"min": 0,   "max": 3,   "step": 1,   "default": 0},
            "resting bp s":       {"min": 80,  "max": 220, "step": 1,   "default": 130},
            "cholesterol":        {"min": 100, "max": 600, "step": 1,   "default": 250},
            "fasting blood sugar":{"min": 0,   "max": 1,   "step": 1,   "default": 0},
            "resting ecg":        {"min": 0,   "max": 2,   "step": 1,   "default": 0},
            "max heart rate":     {"min": 60,  "max": 220, "step": 1,   "default": 150},
            "exercise angina":    {"min": 0,   "max": 1,   "step": 1,   "default": 0},
            "oldpeak":            {"min": 0,   "max": 10,  "step": 0.1, "default": 1.0},
            "ST slope":           {"min": 0,   "max": 2,   "step": 1,   "default": 1}
        },

        "risk_factors": [
            "High blood pressure and cholesterol",
            "Smoking and tobacco use",
            "Diabetes and obesity",
            "Physical inactivity",
            "Family history of heart disease"
        ],
        "prevention_tips": [
            "Exercise for 30 minutes daily",
            "Eat a heart-healthy, low-sodium diet",
            "Quit smoking and limit alcohol",
            "Manage stress and blood pressure",
            "Regular cardiovascular check-ups"
        ]
    },

    "liver": {
        "name":     "Liver Disease",
        "accuracy": 0.74,
        "positive_label": "Liver Disease Detected",
        "negative_label": "Healthy Liver Indicators",

        "features": [
            "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
            "Alkaline_Phosphotase", "Alamine_Aminotransferase",
            "Aspartate_Aminotransferase", "Total_Protiens",
            "Albumin", "Albumin_and_Globulin_Ratio"
        ],

        "feature_labels": {
            "Age":                        "Age (years)",
            "Gender":                     "Gender",
            "Total_Bilirubin":            "Total Bilirubin (mg/dL)",
            "Direct_Bilirubin":           "Direct Bilirubin (mg/dL)",
            "Alkaline_Phosphotase":       "Alkaline Phosphatase (IU/L)",
            "Alamine_Aminotransferase":   "ALT / SGPT (IU/L)",
            "Aspartate_Aminotransferase": "AST / SGOT (IU/L)",
            "Total_Protiens":             "Total Proteins (g/dL)",
            "Albumin":                    "Albumin (g/dL)",
            "Albumin_and_Globulin_Ratio": "Albumin / Globulin Ratio"
        },

        "feature_ranges": {
            "Age":                        {"min": 4,   "max": 90,   "step": 1,    "default": 40},
            "Gender":                     {"min": 0,   "max": 1,    "step": 1,    "default": 1},
            "Total_Bilirubin":            {"min": 0.1, "max": 75,   "step": 0.1,  "default": 1.0},
            "Direct_Bilirubin":           {"min": 0.1, "max": 20,   "step": 0.1,  "default": 0.3},
            "Alkaline_Phosphotase":       {"min": 60,  "max": 2200, "step": 1,    "default": 200},
            "Alamine_Aminotransferase":   {"min": 10,  "max": 2000, "step": 1,    "default": 30},
            "Aspartate_Aminotransferase": {"min": 10,  "max": 5000, "step": 1,    "default": 35},
            "Total_Protiens":             {"min": 2.0, "max": 10.0, "step": 0.1,  "default": 6.5},
            "Albumin":                    {"min": 0.5, "max": 6.0,  "step": 0.1,  "default": 3.2},
            "Albumin_and_Globulin_Ratio": {"min": 0.2, "max": 3.0,  "step": 0.01, "default": 0.9}
        },

        "risk_factors": [
            "Excessive alcohol consumption",
            "Obesity and high-fat diet",
            "Hepatitis B or C infection",
            "Certain medications and toxins",
            "Family history of liver disease"
        ],
        "prevention_tips": [
            "Limit alcohol to safe levels",
            "Maintain a healthy weight",
            "Get vaccinated for Hepatitis A & B",
            "Exercise regularly",
            "Avoid sharing needles; practise safe hygiene"
        ]
    }
}

# -------------------------------------------------------
# LOAD MODELS FROM DISK
# -------------------------------------------------------

models  = {}   # stores trained ML models
scalers = {}   # stores scalers (used to normalize inputs)

def load_all_models():
    for disease in ["diabetes", "heart", "liver"]:
        model_file  = os.path.join(MODELS_DIR, f"{disease}_model.pkl")
        scaler_file = os.path.join(MODELS_DIR, f"{disease}_scaler.pkl")

        if os.path.exists(model_file) and os.path.exists(scaler_file):
            models[disease]  = joblib.load(model_file)
            scalers[disease] = joblib.load(scaler_file)
            print(f"[OK] {disease} model and scaler loaded")
        else:
            print(f"[MISSING] Could not find model files for: {disease}")
            print(f"          Please run: python train_models.py")


# -------------------------------------------------------
# ROUTES (URL handlers)
# -------------------------------------------------------

# Serve the main HTML page when user opens the browser
@app.route("/")
def home():
    return send_from_directory("static", "index.html")

# Serve any other static files (CSS, JS, images)
@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory("static", filename)


# API route — returns disease info (features, labels, ranges)
# The frontend calls this to build the input form dynamically
@app.route("/api/diseases", methods=["GET"])
def get_diseases():
    result = {}
    for disease, config in DISEASE_CONFIG.items():
        result[disease] = {
            "name":           config["name"],
            "accuracy":       config["accuracy"],
            "features":       config["features"],
            "feature_labels": config["feature_labels"],
            "feature_ranges": config["feature_ranges"]
        }
    return jsonify(result)


# API route — receives user inputs and returns prediction
@app.route("/api/predict", methods=["POST"])
def predict():
    # Get the data sent from the frontend
    data    = request.json
    disease = data.get("disease")   # which disease to predict
    inputs  = data.get("inputs", {})# user's input values

    # Check if model is loaded for this disease
    if disease not in models:
        return jsonify({"error": f"Model not found for: {disease}"}), 400

    config        = DISEASE_CONFIG[disease]
    feature_names = config["features"]

    try:
        # Collect values in the correct order
        values = [float(inputs.get(feature, 0)) for feature in feature_names]

        # Create a DataFrame (needed so scaler uses correct column names)
        input_df = pd.DataFrame([values], columns=feature_names)

        # Scale the input (same way as during training)
        scaler        = scalers[disease]
        scaled_values = scaler.transform(input_df)

        # For heart model — pass as DataFrame with column names
        # (because it was trained with named columns)
        if disease == "heart":
            model_input = pd.DataFrame(scaled_values, columns=feature_names)
        else:
            model_input = scaled_values

        # Make the prediction
        model      = models[disease]
        prediction = int(model.predict(model_input)[0])
        proba      = model.predict_proba(model_input)[0]

        # proba[1] = probability of having the disease (class 1)
        # proba[0] = probability of not having it (class 0)
        disease_chance    = round(float(proba[1]) * 100, 1)
        no_disease_chance = round(float(proba[0]) * 100, 1)
        has_disease       = (prediction == 1)

        # Determine risk level based on probability
        if disease_chance >= 75:
            risk_level = "High"
            risk_color = "#ff4757"
            timeline   = "Immediate medical consultation recommended"
        elif disease_chance >= 50:
            risk_level = "Moderate"
            risk_color = "#ffa502"
            timeline   = "Consider scheduling a check-up within 1–2 weeks"
        elif disease_chance >= 25:
            risk_level = "Low-Moderate"
            risk_color = "#f9ca24"
            timeline   = "Routine check-up in 1–3 months recommended"
        else:
            risk_level = "Low"
            risk_color = "#2ed573"
            timeline   = "Continue healthy lifestyle — annual check-ups advised"

        # Send back the result to the frontend
        return jsonify({
            "success":                True,
            "disease":                config["name"],
            "has_disease":            has_disease,
            "label":                  config["positive_label"] if has_disease else config["negative_label"],
            "disease_probability":    disease_chance,
            "no_disease_probability": no_disease_chance,
            "risk_level":             risk_level,
            "risk_color":             risk_color,
            "timeline":               timeline,
            "risk_factors":           config["risk_factors"],
            "prevention_tips":        config["prevention_tips"],
            "model_accuracy":         config["accuracy"]
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 500


# -------------------------------------------------------
# START THE SERVER
# -------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  AI Healthcare Prediction System")
    print("=" * 50)

    # Load all models before starting the server
    load_all_models()

    print("\n  Server starting...")
    print("  Open this link in your browser:")
    print("  http://localhost:5000\n")

    app.run(debug=True, port=5000)
