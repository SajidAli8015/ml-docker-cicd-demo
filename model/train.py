"""
train.py — Trains a RandomForest churn classifier and saves artifacts.

Loads the synthetic dataset, preprocesses it, trains the model, evaluates
accuracy, and saves three artifacts to model/artifacts/:
  - churn_model.pkl  : the trained classifier
  - scaler.pkl       : the fitted StandardScaler
  - label_encoder.pkl: the fitted LabelEncoder for the 'contract' column

These artifacts are loaded by the FastAPI backend at startup.
Run this script before building Docker images (or let CI do it).
"""

import os
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# --- Load data ---
data_path = os.path.join("data", "churn.csv")
df = pd.read_csv(data_path)
print(f"Loaded {len(df)} rows from {data_path}")

# --- Encode categorical feature ---
# ML models require numeric input; 'contract' is a string category.
# LabelEncoder maps: "Month-to-month"→0, "One year"→1, "Two year"→2
# (alphabetical order). We save the encoder so the backend can apply
# the exact same mapping at inference time.
le = LabelEncoder()
df["contract"] = le.fit_transform(df["contract"])

# --- Features and target ---
feature_cols = ["tenure", "monthly_charges", "total_charges", "contract", "support_calls"]
X = df[feature_cols]
y = df["churn"]

# --- Train / test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Scale features ---
# RandomForest is tree-based and doesn't require scaling for accuracy,
# but including a scaler is best practice for production pipelines:
# it keeps the preprocessing logic in one place and makes it trivial
# to swap in a distance-based model (SVM, KNN) later without reworking
# the backend. The scaler is fitted on training data only to prevent
# data leakage.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Train model ---
# n_estimators=100: 100 trees give a good bias-variance trade-off
#   without excessive training time.
# random_state=42: reproducible tree construction.
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# --- Evaluate ---
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

# --- Save artifacts ---
# .pkl (pickle) files serialise Python objects to disk so they can be
# loaded in a different process (the backend container) without retraining.
# Three files are saved because the backend needs all three to reproduce
# the exact same preprocessing at inference time.
artifacts_dir = os.path.join("model", "artifacts")
os.makedirs(artifacts_dir, exist_ok=True)

# The trained classifier — used to call .predict() and .predict_proba()
with open(os.path.join(artifacts_dir, "churn_model.pkl"), "wb") as f:
    pickle.dump(model, f)

# The fitted scaler — transforms raw input features before prediction
with open(os.path.join(artifacts_dir, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)

# The fitted label encoder — converts the 'contract' string to an integer
with open(os.path.join(artifacts_dir, "label_encoder.pkl"), "wb") as f:
    pickle.dump(le, f)

print(f"\nArtifacts saved to {artifacts_dir}/")
print("  churn_model.pkl  — trained RandomForestClassifier")
print("  scaler.pkl       — fitted StandardScaler")
print("  label_encoder.pkl— fitted LabelEncoder")
