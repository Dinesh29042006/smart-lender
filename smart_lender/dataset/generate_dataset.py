"""
Generates a synthetic loan-eligibility dataset that mirrors the structure
of the classic 'Loan Prediction' dataset (Gender, Married, Dependents,
Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount,
Loan_Amount_Term, Credit_History, Property_Area, Loan_Status).

If you have your own dataset (e.g. from the Google Sheet your assignment
references), just drop it in as dataset/loan_data.csv with the same column
names and skip running this script.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 614  # same size as the classic Kaggle Loan Prediction dataset

gender = np.random.choice(["Male", "Female"], N, p=[0.8, 0.2])
married = np.random.choice(["Yes", "No"], N, p=[0.65, 0.35])
dependents = np.random.choice(["0", "1", "2", "3+"], N, p=[0.58, 0.17, 0.17, 0.08])
education = np.random.choice(["Graduate", "Not Graduate"], N, p=[0.78, 0.22])
self_employed = np.random.choice(["Yes", "No"], N, p=[0.14, 0.86])
property_area = np.random.choice(["Urban", "Semiurban", "Rural"], N, p=[0.38, 0.38, 0.24])

applicant_income = np.random.lognormal(mean=8.4, sigma=0.55, size=N).astype(int)
coapplicant_income = np.where(
    married == "Yes",
    np.random.lognormal(mean=7.6, sigma=0.8, size=N).astype(int),
    0
)
loan_amount_term = np.random.choice([360, 180, 120, 300, 84, 60], N, p=[0.75, 0.08, 0.06, 0.06, 0.03, 0.02])
credit_history = np.random.choice([1.0, 0.0], N, p=[0.84, 0.16])
loan_amount = ((applicant_income + coapplicant_income) / np.random.uniform(4.5, 7.5, N) / 10).astype(int)
loan_amount = np.clip(loan_amount, 9, 700)

# introduce some missing values, like a real-world messy dataset
def sprinkle_nans(arr, frac=0.03):
    arr = arr.astype(object)
    idx = np.random.choice(len(arr), int(len(arr) * frac), replace=False)
    arr[idx] = np.nan
    return arr

gender = sprinkle_nans(gender)
married = sprinkle_nans(married, 0.01)
dependents = sprinkle_nans(dependents)
self_employed = sprinkle_nans(self_employed, 0.05)
loan_amount_f = sprinkle_nans(loan_amount.astype(float), 0.035)
loan_amount_term_f = sprinkle_nans(loan_amount_term.astype(float), 0.02)
credit_history_f = sprinkle_nans(credit_history.astype(float), 0.08)

# Approval logic: credit history is the dominant driver (as in real data),
# plus income, education and loan amount play a role, with noise for realism.
score = (
    (pd.to_numeric(pd.Series(credit_history_f), errors="coerce").fillna(0.5) * 4.0) +
    (np.log1p(applicant_income + coapplicant_income) * 0.55) -
    (loan_amount / 90.0) +
    np.where(education == "Graduate", 0.4, -0.2) +
    np.where(property_area == "Semiurban", 0.3, 0.0) +
    np.random.normal(0, 1.1, N)
)
threshold = np.percentile(score, 32)  # roughly matches ~69% approval rate in the classic dataset
loan_status = np.where(score > threshold, "Y", "N")

df = pd.DataFrame({
    "Loan_ID": [f"LP{str(i).zfill(6)}" for i in range(1, N + 1)],
    "Gender": gender,
    "Married": married,
    "Dependents": dependents,
    "Education": education,
    "Self_Employed": self_employed,
    "ApplicantIncome": applicant_income,
    "CoapplicantIncome": coapplicant_income,
    "LoanAmount": loan_amount_f,
    "Loan_Amount_Term": loan_amount_term_f,
    "Credit_History": credit_history_f,
    "Property_Area": property_area,
    "Loan_Status": loan_status,
})

df.to_csv("/home/claude/smart_lender/dataset/loan_data.csv", index=False)
print(df.shape)
print(df["Loan_Status"].value_counts(normalize=True))
print(df.isna().sum())
