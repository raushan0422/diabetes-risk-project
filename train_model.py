# train_model.py
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier
import joblib
import json
import warnings
warnings.filterwarnings("ignore")

DATA_PATH = "diabetes_data_upload.csv"  # put Kaggle CSV here
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "pipeline.joblib")

def read_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

def normalize_column_names(df):
    # unify column names
    df.columns = [c.strip().replace(" ", "_").lower() for c in df.columns]
    return df

def prepare_data(df):
    df = normalize_column_names(df)
    # try to detect label column (common names)
    label_candidates = ['diabetes', 'class', 'is_diabetic', 'status', 'outcome', 'label']
    label_col = None
    for c in label_candidates:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        # fallback: last column as label
        label_col = df.columns[-1]
    print("Using label column:", label_col)

    X = df.drop(columns=[label_col])
    y = df[label_col]

    # Convert common text values to numeric
    # many Kaggle diabetes datasets have 'Yes'/'No' or 'Male'/'Female'
    mapping = {
        'yes': 1, 'no': 0,
        'male': 1, 'female': 0,
        'm': 1, 'f': 0
    }
    X = X.applymap(lambda v: mapping.get(str(v).strip().lower(), v) if pd.notna(v) else v)

    # For y, try to convert to 0/1
        # For y, try to convert to 0/1
    if y.dtype == object:
        y = y.str.strip().str.lower()
        # map common text classes
        y = y.replace({
            'positive': 1,
            'negative': 0,
            'yes': 1,
            'no': 0,
            'true': 1,
            'false': 0
        })

    # convert to numeric safely
    y = pd.to_numeric(y, errors='coerce')

    # handle any NaN (drop or fill)
    y = y.fillna(0).astype(int)


    # Split numeric vs categorical
    numeric_cols = X.select_dtypes(include=['int64','float64','int32','float32']).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    # But some categorical columns are encoded as numbers (0/1) - keep them numeric if only 0/1
    # detect binary-coded columns that should be numeric
    for c in categorical_cols[:]:
        unique_vals = X[c].dropna().unique()
        if all(str(v).isdigit() or isinstance(v, (int,float)) for v in unique_vals) and len(unique_vals) <= 10:
            numeric_cols.append(c)
            categorical_cols.remove(c)

    return X, y, numeric_cols, categorical_cols

def build_pipeline(numeric_cols, categorical_cols):
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))

    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='drop'
    )

    model = XGBClassifier(
        objective='binary:logistic',
        use_label_encoder=False,
        eval_metric='logloss',
        n_jobs=4,
        verbosity=0
    )

    pipe = Pipeline(steps=[('preprocessor', preprocessor),
                           ('clf', model)])
    return pipe

def train_and_save(X, y, numeric_cols, categorical_cols):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.18, random_state=42, stratify=y)
    pipe = build_pipeline(numeric_cols, categorical_cols)

    param_dist = {
        'clf__n_estimators': [50, 100, 150, 250],
        'clf__max_depth': [3, 4, 6, 8],
        'clf__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'clf__subsample': [0.6, 0.8, 1.0],
        'clf__colsample_bytree': [0.6, 0.8, 1.0],
        'clf__gamma': [0, 0.1, 0.2]
    }

    # RandomizedSearchCV for speed (n_iter small)
    search = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=25,
                                scoring='f1', n_jobs=4, cv=4, random_state=42, verbose=1)

    print("Starting hyperparameter search...")
    search.fit(X_train, y_train)

    print("Best params:", search.best_params_)

    # evaluate
    y_pred = search.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification report:\n", classification_report(y_test, y_pred))

    # Save pipeline
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(search.best_estimator_, MODEL_PATH)
    print("Saved pipeline to:", MODEL_PATH)

    # Save columns info to JSON for frontend validation
    preprocessor = search.best_estimator_.named_steps['preprocessor']
    col_info = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols
    }
    with open(os.path.join(MODEL_DIR, "cols.json"), "w") as f:
        json.dump(col_info, f)
    print("Saved column info.")

if __name__ == "__main__":
    df = read_data(DATA_PATH)
    X, y, numeric_cols, categorical_cols = prepare_data(df)
    train_and_save(X, y, numeric_cols, categorical_cols)
