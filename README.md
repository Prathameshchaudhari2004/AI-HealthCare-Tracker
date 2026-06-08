<div align="center">

# 🏥 AI Healthcare Prediction System

### Predict. Prevent. Protect.

A smart web application that uses **Machine Learning** to predict the risk of three major diseases — helping people take early action for better health.

<br>

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Backend-000000?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![HTML CSS JS](https://img.shields.io/badge/HTML%20CSS%20JS-Frontend-E34F26?style=for-the-badge&logo=html5&logoColor=white)

</div>

---

## 🔍 What Does This App Do?

This app predicts whether a person is at risk for:

| 🩸 Disease | 📊 Dataset Used | 🎯 Accuracy |
|---|---|---|
| **Diabetes** | Pima Indians Diabetes Dataset | ~75% |
| **Heart Disease** | Heart Disease UCI Dataset | ~92% |
| **Liver Disease** | Indian Liver Patient Dataset | ~74% |

The user fills in their medical values → the ML model predicts the risk → the app shows the result with risk level, prevention tips, and recommendations.

---

## ✨ Features

- 🎨 **Beautiful UI** — Animated, glassmorphism design
- ⚡ **Real-time Prediction** — Instant results after form submission
- 📊 **Risk Gauge** — Visual risk indicator (Low / Moderate / High)
- 💡 **Prevention Tips** — Personalized health advice
- 📱 **Responsive** — Works on desktop and mobile
- 🧠 **3 Disease Models** — Diabetes, Heart, Liver

---

## 🗂️ Project Structure

```
AI_HealthCare_Tracker_Project/
│
├── 📄 app.py                  → Main server file (run this to start)
├── 📄 train_models.py         → Train the ML models (run this first)
├── 📄 requirements.txt        → All required Python libraries
├── 📄 README.md               → You are reading this!
│
├── 📁 datasets/               → CSV files used for training
│   ├── diabetes.csv
│   ├── heart.csv
│   └── indian_liver_patient.csv
│
├── 📁 models/                 → Saved model files (auto-created)
│   ├── diabetes_model.pkl
│   ├── diabetes_scaler.pkl
│   ├── heart_model.pkl
│   ├── heart_scaler.pkl
│   ├── liver_model.pkl
│   └── liver_scaler.pkl
│
└── 📁 static/                 → Frontend files
    ├── index.html
    ├── style.css
    └── script.js
```

---

## 🚀 How to Run This Project

### Step 1 — Clone or Download the project

```bash
git clone https://github.com/Prathameshchaudhari2004/AI-HealthCare-Tracker.git
cd AI-HealthCare-Tracker
```

### Step 2 — Install required libraries

```bash
pip install -r requirements.txt
```

### Step 3 — Train the ML models

```bash
python train_models.py
```

> ✅ This will train all 3 models and save them in the `models/` folder.

### Step 4 — Start the web server

```bash
python app.py
```

### Step 5 — Open in your browser

```
http://localhost:5000
```

> 🎉 The app is now running!

---

## 🛠️ Technologies Used

| Layer | Technology |
|---|---|
| 🐍 Backend | Python 3, Flask |
| 🤖 Machine Learning | Scikit-learn (Random Forest Classifier) |
| 🎨 Frontend | HTML5, CSS3, JavaScript |
| 📦 Model Saving | Joblib |
| 📊 Data Processing | Pandas, NumPy |

---

## 📸 How It Works

```
User fills form
      ↓
Values sent to Flask backend (/api/predict)
      ↓
Scaler normalizes the input
      ↓
Random Forest model predicts
      ↓
Risk level calculated (Low / Moderate / High)
      ↓
Result shown with tips and gauge
```

---

## 👨‍💻 Made By

**Prathamesh Chaudhari**
B.Tech Student | Machine Learning Enthusiast

---

## ⚠️ Disclaimer

> This project is made for **educational purposes only**.
> It is **not** a substitute for professional medical advice, diagnosis, or treatment.
> Always consult a qualified doctor for medical decisions.

---

<div align="center">

⭐ **If you found this project helpful, please give it a star!** ⭐

</div>
