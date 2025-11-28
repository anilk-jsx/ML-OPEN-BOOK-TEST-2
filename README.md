# Loan Default Prediction

Files created:
- `train_and_evaluate.py`: trains a model, evaluates AUC, and performs subgroup analysis.
- `requirements.txt`: Python dependencies.

How to run (PowerShell):
```
python train_and_evaluate.py
```

Outputs produced in the same folder:
- `predictions.csv` — probabilities for test set with true labels.
- `education_level_auc.csv` — AUC per education level.
- `loan_purpose_auc.csv` — AUC per loan purpose (sorted).
- `model_pipeline.joblib` — saved trained pipeline.

Notes:
- Script will try to use `xgboost` if installed; otherwise falls back to `RandomForestClassifier`.
- AUC is threshold-independent, so subgroup metrics report AUC per group.