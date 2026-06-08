# AI Healthcare Prediction System

A web application that predicts the risk of three diseases using Machine Learning:

- Diabetes
- Heart Disease
- Liver Disease

Built with Python (Flask) for the backend and HTML, CSS, JavaScript for the frontend.

---

## Project Structure

```
AI_HealthCare_Tracker_Project/
│
├── app.py                  ← Main server file (run this to start the app)
├── train_models.py         ← Train the ML models (run this first)
├── requirements.txt        ← All required Python libraries
│
├── datasets/               ← CSV files used for training
│   ├── diabetes.csv
│   ├── heart.csv
│   └── indian_liver_patient.csv
│
├── models/                 ← Trained model files (created after running train_models.py)
│   ├── diabetes_model.pkl
│   ├── diabetes_scaler.pkl
│   ├── heart_model.pkl
│   ├── heart_scaler.pkl
│   ├── liver_model.pkl
│   └── liver_scaler.pkl
│
└── static/                 ← Frontend files (HTML, CSS, JavaScript)
    ├── index.html
    ├── style.css
    └── script.js
```

---

## How to Run

### Step 1 — Install required libraries

```bash
pip install -r requirements.txt
```

### Step 2 — Train the models

```bash
python train_models.py
```

This will train three ML models and save them in the `models/` folder.

### Step 3 — Start the web server

```bash
python app.py
```

### Step 4 — Open in browser

```
http://localhost:5000
```

---

## How to Upload on GitHub

### First time setup

```bash
git init
git add .
git commit -m "Initial commit - AI Healthcare Prediction System"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

### After making changes

```bash
git add .
git commit -m "Your message here"
git push
```

---

## Technologies Used

| Part       | Technology              |
|------------|-------------------------|
| Backend    | Python, Flask           |
| ML Models  | scikit-learn (Random Forest) |
| Frontend   | HTML, CSS, JavaScript   |
| Datasets   | Pima Diabetes, Heart Disease UCI, Indian Liver Patient |

---

## Models and Accuracy

| Disease       | Algorithm       | Accuracy |
|---------------|-----------------|----------|
| Diabetes      | Random Forest   | ~75%     |
| Heart Disease | Random Forest   | ~92%     |
| Liver Disease | Random Forest   | ~74%     |

---

## Note

This project is for educational purposes only.
It is not a substitute for professional medical advice.
