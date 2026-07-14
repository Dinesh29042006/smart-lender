# Smart Lender — Loan Eligibility Prediction System

A complete implementation of your project brief: data preprocessing, EDA,
four classification models (Decision Tree, Random Forest, KNN, XGBoost),
and a Flask web app that serves real-time predictions.

## What's included

```
smart_lender/
├── dataset/
│   ├── generate_dataset.py   # builds dataset/loan_data.csv (see note below)
│   └── loan_data.csv         # 614-row loan eligibility dataset
├── model/
│   ├── model.pkl              # best trained model (auto-selected)
│   ├── scaler.pkl             # StandardScaler fit on training data
│   ├── encoders.pkl           # LabelEncoders for each categorical column + target
│   ├── feature_cols.json      # exact column order the model expects
│   ├── results.json           # accuracy of every model that was tried
│   ├── eda_countplots.png     # EDA: loan status vs gender/education/property area
│   ├── eda_distributions.png  # EDA: income & loan amount distributions
│   ├── eda_credit_history_bar.png
│   └── confusion_matrix.png   # confusion matrix for the best model
├── train_model.py             # full pipeline: EDA -> preprocessing -> training -> save
├── app.py                     # Flask application
├── templates/                 # index.html, predict.html, result.html
├── static/style.css           # "ledger" visual theme
└── requirements.txt
```

## About the dataset

Your assignment references a Google Sheet as the data source, which I don't
have access to. So `generate_dataset.py` builds a realistic 614-row dataset
with the exact same columns as the classic Loan Prediction dataset
(Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome,
CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History,
Property_Area, Loan_Status) with missing values and correlations built in,
so credit history is the strongest driver of approval, just like real
lending data.

**If you have the real dataset**, drop it in as `dataset/loan_data.csv` with
the same column names, and re-run `train_model.py` — everything downstream
(EDA, preprocessing, training, the web app) works unchanged.

## About XGBoost

The sandbox this was built in has no internet access, so I couldn't
`pip install xgboost` to test it here. `train_model.py` imports XGBoost
normally and will use it automatically the moment it's installed — on your
own machine just run:

```bash
pip install -r requirements.txt
```

and XGBoost will be used for real. If it isn't installed, the script
automatically substitutes `GradientBoostingClassifier` (a very similar
boosting algorithm) so nothing breaks — you'll just see a console warning.
The `model.pkl` currently shipped was trained with that fallback; re-run
`train_model.py` after installing xgboost to regenerate it with the real
thing.

## How to run it

```bash
cd smart_lender
pip install -r requirements.txt

# 1. (optional) regenerate the dataset
python3 dataset/generate_dataset.py

# 2. train all 4 models, save the best one + EDA plots
python3 train_model.py

# 3. launch the web app
python3 app.py
```

Then open **http://localhost:5000** in your browser:

- **/** — overview + a ledger table comparing all four models' train/test accuracy
- **/predict** — application form
- submitting the form scores the applicant and shows an APPROVED/DECLINED
  stamp with the model's confidence and the applicant's details

## Deploying to IBM Cloud

Your brief mentions IBM Cloud deployment. This project is a standard Flask
app, so it works with IBM Cloud Foundry or Code Engine — you'll need a
`Procfile` (`web: gunicorn app:app`) and to add `gunicorn` to
requirements.txt for production serving. Let me know if you'd like me to
prep that config too.

## Notes on the pipeline (matches your instructions doc)

1. **Environment setup** — numpy, pandas, matplotlib, seaborn, scikit-learn, xgboost
2. **Dataset** — loaded from `dataset/loan_data.csv`
3. **EDA** — count plots (loan status, gender, education, property area),
   income/loan amount distributions, credit-history approval-rate bar chart
4. **Preprocessing** — numeric NaNs filled with mean, categorical NaNs
   filled with mode, categoricals label-encoded
5. **Model building** — Decision Tree, Random Forest, KNN, XGBoost trained
   and compared; best one auto-selected by test accuracy
6. **Flask web app** — home page, prediction form, and result page
