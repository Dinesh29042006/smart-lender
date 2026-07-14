"""
Smart Lender - Loan Eligibility Prediction
Trains Decision Tree, Random Forest, KNN and XGBoost, compares them,
and saves the best-performing model + preprocessing artifacts for the
Flask app to use.

Run:  python3 train_model.py
"""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[!] xgboost not installed -> falling back to GradientBoostingClassifier "
          "for this run. Run 'pip install xgboost' and re-run this script to use "
          "real XGBoost (recommended for your submission).")

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
df = pd.read_csv("dataset/loan_data.csv")
print("Dataset shape:", df.shape)

# ---------------------------------------------------------------------------
# 2. EDA - saved as PNGs
# ---------------------------------------------------------------------------
sns.set_theme(style="darkgrid")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
sns.countplot(data=df, x="Loan_Status", ax=axes[0, 0]).set_title("Loan Status Distribution")
sns.countplot(data=df, x="Gender", hue="Loan_Status", ax=axes[0, 1]).set_title("Gender vs Loan Status")
sns.countplot(data=df, x="Education", hue="Loan_Status", ax=axes[1, 0]).set_title("Education vs Loan Status")
sns.countplot(data=df, x="Property_Area", hue="Loan_Status", ax=axes[1, 1]).set_title("Property Area vs Loan Status")
plt.tight_layout()
plt.savefig("model/eda_countplots.png", dpi=110)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.histplot(df["ApplicantIncome"].dropna(), kde=True, ax=axes[0]).set_title("Applicant Income Distribution")
sns.histplot(df["LoanAmount"].dropna(), kde=True, ax=axes[1]).set_title("Loan Amount Distribution")
plt.tight_layout()
plt.savefig("model/eda_distributions.png", dpi=110)
plt.close()

plt.figure(figsize=(6, 4.5))
sns.barplot(data=df, x="Credit_History", y=(df["Loan_Status"] == "Y").astype(int))
plt.ylabel("Approval Rate")
plt.title("Approval Rate by Credit History")
plt.tight_layout()
plt.savefig("model/eda_credit_history_bar.png", dpi=110)
plt.close()

print("EDA plots saved to model/*.png")

# ---------------------------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------------------------
data = df.drop(columns=["Loan_ID"]).copy()

categorical_cols = ["Gender", "Married", "Dependents", "Education",
                     "Self_Employed", "Property_Area"]
numerical_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                  "Loan_Amount_Term", "Credit_History"]

# Fill categorical missing values with mode
for col in categorical_cols:
    data[col] = data[col].fillna(data[col].mode()[0])

# Fill numerical missing values with mean
for col in numerical_cols:
    data[col] = data[col].fillna(data[col].mean())

# Encode categorical variables into numbers, saving each encoder so the
# Flask app can transform new user input the exact same way
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

target_encoder = LabelEncoder()
data["Loan_Status"] = target_encoder.fit_transform(data["Loan_Status"])  # N=0, Y=1
encoders["Loan_Status"] = target_encoder

feature_cols = categorical_cols + numerical_cols
X = data[feature_cols]
y = data["Loan_Status"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------------------
# 4. Train & compare models
# ---------------------------------------------------------------------------
models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(n_neighbors=9),
}
if HAS_XGB:
    models["XGBoost"] = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.08,
        eval_metric="logloss", random_state=RANDOM_STATE
    )
else:
    models["XGBoost (fallback: GradientBoosting)"] = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.08, random_state=RANDOM_STATE
    )

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    results[name] = {"train_accuracy": round(train_acc * 100, 1),
                      "test_accuracy": round(test_acc * 100, 1)}
    print(f"{name:35s} | train: {train_acc*100:5.1f}%  | test: {test_acc*100:5.1f}%")

best_name = max(results, key=lambda k: results[k]["test_accuracy"])
best_model = models[best_name]
print(f"\nBest model: {best_name}  ({results[best_name]})")

print("\nClassification report for best model:")
print(classification_report(y_test, best_model.predict(X_test), target_names=["N", "Y"]))

cm = confusion_matrix(y_test, best_model.predict(X_test))
plt.figure(figsize=(4.5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["N", "Y"], yticklabels=["N", "Y"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()
plt.savefig("model/confusion_matrix.png", dpi=110)
plt.close()

# ---------------------------------------------------------------------------
# 5. Save artifacts for the Flask app
# ---------------------------------------------------------------------------
with open("model/model.pkl", "wb") as f:
    pickle.dump(best_model, f)
with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("model/encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)
with open("model/feature_cols.json", "w") as f:
    json.dump(feature_cols, f)
with open("model/results.json", "w") as f:
    json.dump({"results": results, "best_model": best_name}, f, indent=2)

print("\nSaved model.pkl, scaler.pkl, encoders.pkl, feature_cols.json, results.json to /model")
