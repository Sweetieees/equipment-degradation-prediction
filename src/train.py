from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

def train_random_forest(df: pd.DataFrame, target_col: str = "failure_soon"):
    excluded = ["unit_number", "time_in_cycles", "RUL", target_col]
    feature_cols = [c for c in df.columns if c not in excluded]

    X = df[feature_cols]
    y = df[target_col]

    groups = df["unit_number"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    train_idx, test_idx = next(gss.split(df, groups=groups))

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        ))
    ])

    pipeline.fit(X_train, y_train)
    
    model = pipeline.named_steps["model"]
    importances = model.feature_importances_

    feature_importance = pd.Series(importances, index=feature_cols)\
        .sort_values(ascending=False)
    
    feature_importance.to_csv("results/metrics/feature_importance.csv")
    
    print("\nTop 10 Important Features:")
    print(feature_importance.head(10))

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    return pipeline, report, roc_auc, cm, feature_cols