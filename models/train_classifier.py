"""
models/train_classifier.py

Trains a Random Forest classifier (mandatory baseline) on the T0 time
bucket, and provides a helper to evaluate it on any other bucket.
Logistic Regression is included as an optional, simpler comparison model.
"""

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# ✅ ADDED: XGBoost
from xgboost import XGBClassifier


FEATURE_COLUMNS = [
    "packet_count", "duration",
    "mean_pkt_size", "std_pkt_size", "min_pkt_size", "max_pkt_size",
    "mean_iat", "std_iat", "min_iat", "max_iat",
    "bytes_per_sec", "packets_per_sec",
]


def fit_label_encoder(full_df: pd.DataFrame) -> LabelEncoder:
    """
    Fit the LabelEncoder on the FULL dataset's label column (all time
    buckets), not just T0.
    """
    return LabelEncoder().fit(full_df["label"].values)


def prepare_xy(df: pd.DataFrame, label_encoder: LabelEncoder = None,
               scaler: StandardScaler = None, fit_scaler=False):

    X = df[FEATURE_COLUMNS].values
    y_raw = df["label"].values

    if fit_scaler:
        scaler = StandardScaler().fit(X)

    y = label_encoder.transform(y_raw)
    X_scaled = scaler.transform(X)

    return X_scaled, y, label_encoder, scaler


# =========================
# MODELS
# =========================

def train_random_forest(X_train, y_train, random_state=42):
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)
    return clf


def train_logistic_regression(X_train, y_train, random_state=42):
    clf = LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        class_weight="balanced"
    )
    clf.fit(X_train, y_train)
    return clf


# ✅ ADDED: XGBoost model
def train_xgboost(X_train, y_train, random_state=42):
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        eval_metric="mlogloss",
        use_label_encoder=False
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate(clf, X, y, label_encoder, verbose=True):
    y_pred = clf.predict(X)
    acc = accuracy_score(y, y_pred)

    if verbose:
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(
            y, y_pred,
            target_names=label_encoder.classes_,
            zero_division=0
        ))

    return acc, y_pred


# =========================
# SANITY CHECK
# =========================
if __name__ == "__main__":
    df = pd.read_csv("data/processed/flows_features.csv")

    le = fit_label_encoder(df)
    X, y, le, scaler = prepare_xy(df, label_encoder=le, fit_scaler=True)

    # 🔁 SWITCH MODEL HERE
    clf = train_random_forest(X, y)
    # clf = train_xgboost(X, y)

    evaluate(clf, X, y, le)

    joblib.dump(clf, "models/random_forest_baseline.joblib")
    joblib.dump(le, "models/label_encoder.joblib")
    joblib.dump(scaler, "models/scaler.joblib")

    print("Saved model artifacts to models/")