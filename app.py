"""
Smart Lender - Flask Web Application
Serves the home page and the loan-eligibility prediction form/result.
"""
import json
import pickle

import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load trained artifacts once at startup
# ---------------------------------------------------------------------------
with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)
with open("model/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open("model/encoders.pkl", "rb") as f:
    encoders = pickle.load(f)
with open("model/feature_cols.json") as f:
    feature_cols = json.load(f)
with open("model/results.json") as f:
    model_results = json.load(f)

CATEGORICAL_COLS = ["Gender", "Married", "Dependents", "Education",
                     "Self_Employed", "Property_Area"]
NUMERICAL_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                   "Loan_Amount_Term", "Credit_History"]


@app.route("/")
def home():
    return render_template("index.html", results=model_results)


@app.route("/predict", methods=["GET"])
def predict_form():
    return render_template("predict.html")


@app.route("/predict", methods=["POST"])
def predict():
    form = request.form

    raw = {
        "Gender": form.get("Gender"),
        "Married": form.get("Married"),
        "Dependents": form.get("Dependents"),
        "Education": form.get("Education"),
        "Self_Employed": form.get("Self_Employed"),
        "Property_Area": form.get("Property_Area"),
        "ApplicantIncome": float(form.get("ApplicantIncome", 0)),
        "CoapplicantIncome": float(form.get("CoapplicantIncome", 0)),
        "LoanAmount": float(form.get("LoanAmount", 0)),
        "Loan_Amount_Term": float(form.get("Loan_Amount_Term", 360)),
        "Credit_History": float(form.get("Credit_History", 1)),
    }

    # Encode categorical fields with the same encoders used in training
    row = []
    for col in feature_cols:
        if col in CATEGORICAL_COLS:
            le = encoders[col]
            value = raw[col]
            if value not in le.classes_:
                value = le.classes_[0]  # fallback for unseen categories
            row.append(le.transform([value])[0])
        else:
            row.append(raw[col])

    X = pd.DataFrame([row], columns=feature_cols)
    X_scaled = scaler.transform(X)

    pred = model.predict(X_scaled)[0]
    proba = None
    if hasattr(model, "predict_proba"):
        proba = round(float(np.max(model.predict_proba(X_scaled))) * 100, 1)

    label = encoders["Loan_Status"].inverse_transform([pred])[0]
    approved = label == "Y"

    return render_template(
        "result.html",
        approved=approved,
        confidence=proba,
        applicant=raw,
        best_model=model_results["best_model"],
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
