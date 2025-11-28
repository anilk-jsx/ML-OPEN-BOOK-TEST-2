import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import joblib

try:
    from xgboost import XGBClassifier
    has_xgb = True
except Exception:
    has_xgb = False


def build_pipeline(numeric_features, categorical_features):
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
        ]
    )

    if has_xgb:
        clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    else:
        clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)

    pipe = Pipeline(steps=[('preprocessor', preprocessor), ('clf', clf)])
    return pipe


def main():
    root = os.path.dirname(__file__)
    data_path = os.path.join(root, 'loan_data.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError('loan_data.csv not found in script folder')

    df = pd.read_csv(data_path)

    # Basic cleaning: split id (keep for outputs)
    if 'id' in df.columns:
        ids = df['id']
        df = df.drop(columns=['id'])
    else:
        ids = np.arange(len(df))

    # Target column might be named 'loan_paid_back'
    target = 'loan_paid_back'
    if target not in df.columns:
        raise ValueError('Target column loan_paid_back not found')

    X = df.drop(columns=[target])
    y = df[target]

    # Feature lists
    numeric_features = ['annual_income', 'debt_to_income_ratio', 'credit_score', 'loan_amount', 'interest_rate']
    categorical_features = [c for c in X.columns if c not in numeric_features]

    # Train-test split (stratify to keep class balance)
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, ids, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_pipeline(numeric_features, categorical_features)

    # Hyperparameter search for chosen classifier
    if has_xgb:
        param_dist = {
            'clf__n_estimators': [100, 200, 300],
            'clf__max_depth': [3, 5, 7],
            'clf__learning_rate': [0.01, 0.05, 0.1],
            'clf__subsample': [0.6, 0.8, 1.0]
        }
    else:
        param_dist = {
            'clf__n_estimators': [100, 200, 400],
            'clf__max_depth': [5, 10, None],
            'clf__max_features': ['sqrt', 'log2', None]
        }

    search = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=12, scoring='roc_auc',
                                cv=3, random_state=42, n_jobs=-1, verbose=1)

    print('Fitting model (this may take a bit)...')
    search.fit(X_train, y_train)

    print('Best params:', search.best_params_)

    best = search.best_estimator_

    # Predict probabilities
    proba = best.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f'Test AUC: {auc:.4f}')

    # Save predictions with ids
    preds_df = pd.DataFrame({'id': id_test, 'loan_paid_back_proba': proba, 'loan_paid_back_true': y_test.values})
    preds_df.to_csv(os.path.join(root, 'predictions.csv'), index=False)

    # Subgroup analysis: AUC by education_level
    subgroup_results = []
    if 'education_level' in X_test.columns:
        test_with_meta = X_test.copy()
        test_with_meta['proba'] = proba
        test_with_meta['true'] = y_test.values
        for level in test_with_meta['education_level'].unique():
            sub = test_with_meta[test_with_meta['education_level'] == level]
            if sub['true'].nunique() < 2:
                # AUC undefined when only one class present
                auc_sub = np.nan
            else:
                auc_sub = roc_auc_score(sub['true'], sub['proba'])
            subgroup_results.append((level, len(sub), auc_sub))

    subgroup_df = pd.DataFrame(subgroup_results, columns=['education_level', 'count', 'auc']).sort_values('education_level')
    subgroup_df.to_csv(os.path.join(root, 'education_level_auc.csv'), index=False)
    print('\nAUC by education_level:')
    print(subgroup_df.to_string(index=False))

    # loan_purpose top/bottom 3
    if 'loan_purpose' in X_test.columns:
        pur = X_test.copy()
        pur['proba'] = proba
        pur['true'] = y_test.values
        purpose_scores = []
        for p in pur['loan_purpose'].unique():
            g = pur[pur['loan_purpose'] == p]
            if g['true'].nunique() < 2:
                auc_p = np.nan
            else:
                auc_p = roc_auc_score(g['true'], g['proba'])
            purpose_scores.append((p, len(g), auc_p))

        purpose_df = pd.DataFrame(purpose_scores, columns=['loan_purpose', 'count', 'auc']).sort_values('auc', ascending=False)
        purpose_df.to_csv(os.path.join(root, 'loan_purpose_auc.csv'), index=False)
        print('\nTop 3 loan_purpose by AUC:')
        print(purpose_df.head(3).to_string(index=False))
        print('\nBottom 3 loan_purpose by AUC:')
        print(purpose_df.tail(3).to_string(index=False))

    # Save model
    model_path = os.path.join(root, 'model_pipeline.joblib')
    joblib.dump(search.best_estimator_, model_path)
    print(f'Model pipeline saved to {model_path}')


if __name__ == '__main__':
    main()
