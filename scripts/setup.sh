#!/bin/bash
#
# setup.sh — Trains the ML model using data/churn.csv and saves artifacts.
#
# IMPORTANT: This script does NOT generate synthetic data. It expects
# data/churn.csv to already exist in the data/ folder.
#
# The synthetic dataset is committed to this repo so it is always
# available on first clone. If you want to retrain on new or updated
# data, simply replace data/churn.csv with your own CSV file (keeping
# the same column names: tenure, monthly_charges, total_charges,
# contract, support_calls, churn) and run this script again.
#
# Run this BEFORE 'docker compose up --build' so the .pkl artifact
# files exist and can be baked into the backend Docker image at build time.

set -e  # exit immediately if any command fails

# ── Step 1: Verify data file exists before attempting to train ──────────────
# There is no point running training if the input data is missing.
# This gives the user a clear, actionable error rather than a confusing
# Python traceback.
if [ ! -f "data/churn.csv" ]; then
  echo ""
  echo "ERROR: data/churn.csv not found."
  echo "Please add your CSV file to the data/ folder and try again."
  echo "Required columns: tenure, monthly_charges, total_charges,"
  echo "                  contract, support_calls, churn"
  echo ""
  exit 1
fi

echo "Found data/churn.csv — proceeding with training..."

# ── Step 2: Install model training dependencies ─────────────────────────────
# These are only needed to run train.py locally. Inside the Docker container
# the backend/requirements.txt handles dependencies separately.
echo "Installing model training dependencies..."
pip install -r model/requirements.txt -q

# ── Step 3: Train the model ─────────────────────────────────────────────────
# Reads data/churn.csv, trains a RandomForestClassifier, and saves three
# artifact files to model/artifacts/:
#   - churn_model.pkl   (the trained model)
#   - scaler.pkl        (the StandardScaler fitted on training data)
#   - label_encoder.pkl (the LabelEncoder for the contract column)
echo "Training model..."
python model/train.py

# ── Step 4: Verify artifacts were produced successfully ─────────────────────
# If train.py exited without error but the file is still missing,
# something unexpected happened. Catch it here before docker build fails.
if [ ! -f "model/artifacts/churn_model.pkl" ]; then
  echo ""
  echo "ERROR: Training completed but model/artifacts/churn_model.pkl"
  echo "was not found. Check the output of train.py above for errors."
  echo ""
  exit 1
fi

# ── Done ────────────────────────────────────────────────────────────────────
echo ""
echo "Setup complete!"
echo "Artifacts saved to model/artifacts/"
echo "Next step: run 'docker compose up --build -d' to build and start containers."
echo ""
