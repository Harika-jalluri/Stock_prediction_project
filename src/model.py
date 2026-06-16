"""
src/model.py
------------
Train, evaluate, and return predictions.
"""
 
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix,
)
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import TEST_SIZE, RANDOM_STATE
from src.features import FEATURE_COLS
 
 
def train_and_evaluate(df: pd.DataFrame) -> dict:
    """
    Train two classifiers on df (which already has feature columns + Target).
    Returns a results dict with metrics and predictions for both models.
    """
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].values
    y = df["Target"].values
 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, shuffle=False
    )
    test_dates = df.index[len(X_train):]
 
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
 
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    }
 
    results = {
        "test_dates": test_dates,
        "y_test":     y_test,
        "close_test": df["Close"].iloc[len(X_train):].values,
        "models":     {},
    }
 
    for name, clf in models.items():
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_test_s)
        y_prob = clf.predict_proba(X_test_s)[:, 1]  # probability of UP
 
        results["models"][name] = {
            "y_pred": y_pred,
            "y_prob": y_prob,
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall":    recall_score(y_test, y_pred, zero_division=0),
            "f1":        f1_score(y_test, y_pred, zero_division=0),
            "confusion": confusion_matrix(y_test, y_pred),
        }
 
    # Best model = highest F1
    best_name = max(results["models"], key=lambda n: results["models"][n]["f1"])
    results["best_model"] = best_name
 
    # Tomorrow's prediction from the best model
    last_features = scaler.transform(X[-1:])
    best_clf = models[best_name]
    results["next_day_direction"] = best_clf.predict(last_features)[0]
    results["next_day_prob"]      = best_clf.predict_proba(last_features)[0][1]
 
    return results