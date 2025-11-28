📘 Loan Default Prediction – FinSecure

A Machine Learning Pipeline for Predicting Loan Repayment Probability

📌 Overview

This project builds a complete machine learning system to predict whether a borrower will fully repay a loan or default. The goal is to help FinSecure replace its manual loan approval process with a data-driven, automated, and fair decision-support model.

The provided dataset loan_data.csv contains historical loan applications along with whether each loan was paid back (1) or defaulted (0).

This project produces:

A trained ML model

Probability predictions for the test set

Subgroup fairness analysis

A complete preprocessing + modeling pipeline

🎯 Objectives
✔ 1. Problem Formulation

Loan default prediction is framed as a binary classification task using the target variable:

loan_paid_back = 1 → Borrower repaid the loan

loan_paid_back = 0 → Borrower defaulted

The objective is to predict P(loan_paid_back = 1) for each loan.

✔ 2. Feature Engineering & Preprocessing

A robust preprocessing pipeline was implemented using ColumnTransformer:

Numerical Features

annual_income

debt_to_income_ratio

credit_score

loan_amount

interest_rate

Processing:

Missing value imputation (median)

Standard scaling

Categorical Features

gender

marital_status

education_level

employment_status

loan_purpose

grade_subgrade

Processing:

Missing value imputation (most frequent)

One-Hot Encoding (handle_unknown='ignore')

The preprocessing is automatically applied during training and inference.

✔ 3. Model Development & Hyperparameter Tuning

The model used is:

XGBoost (if installed)

Otherwise, RandomForest

A RandomizedSearchCV was used to optimize hyperparameters:

12 random combinations

3-fold cross-validation

Scoring metric: ROC-AUC

📈 Final Model Performance

⭐ Test AUC: 0.9203

This represents strong predictive ability.

✔ 4. Subgroup Fairness Analysis

To ensure fairness, AUC scores were evaluated across subgroups.

AUC by Education Level
Education Level	AUC
Bachelor's	0.9214
High School	0.9175
Master's	0.9183
Other	0.9322
PhD	0.9177
Top 3 Loan Purposes by AUC
Loan Purpose	AUC
Education	0.9308
Medical	0.9271
Vacation	0.9249
Bottom 3 Loan Purposes by AUC
Loan Purpose	AUC
Other	0.9205
Debt Consolidation	0.9196
Car	0.9106

The model demonstrates consistent fairness across groups, with only minor variations.

📁 Project Structure
OPEN BOOK TEST-2/
│
├── train_and_evaluate.py        # Main ML pipeline script
├── loan_data.csv                # Input dataset
│
├── model_pipeline.joblib        # Saved trained model
├── predictions.csv              # Predicted probabilities for test set
├── education_level_auc.csv      # Fairness metrics by education level
├── loan_purpose_auc.csv         # Fairness metrics by loan purpose
│
└── README.md                    # Documentation

▶️ How to Run the Project
1. Install dependencies
pip install -r requirements.txt

2. Run the training pipeline
python train_and_evaluate.py


This will:

Train the model

Run hyperparameter tuning

Save predictions

Save subgroup fairness results

Save the trained model

🛠 Technologies Used

Python

Scikit-learn

XGBoost (optional)

Pandas, NumPy

Joblib

RandomizedSearchCV

🏁 Conclusion

This project provides a complete, production-ready machine learning pipeline for predicting loan defaults. It includes:

Comprehensive preprocessing

Cross-validated hyperparameter tuning

Fairness evaluation

Exported model + predictions

The final model performs strongly with AUC = 0.9203 and shows fair performance across demographic and purpose-based subgroups.