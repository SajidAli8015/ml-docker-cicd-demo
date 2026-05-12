"""
generate_data.py — Synthetic customer churn dataset generator.

Generates a realistic-looking churn dataset without requiring any external
data source, so the repo is fully self-contained and works out of the box.
Synthetic data also means no privacy or licensing concerns.

Output: data/churn.csv (1000 rows)
"""

import numpy as np
import pandas as pd
import os

# Seed 42 is a convention in the ML community (from "The Hitchhiker's Guide
# to the Galaxy"). The key point: any fixed seed gives reproducible results —
# everyone who runs this script gets the exact same dataset.
np.random.seed(42)

N = 1000  # number of customer records to generate

# --- Feature generation ---

# Tenure: how many months the customer has been with the company.
# Range 1–72 (up to 6 years). Short tenure customers churn more.
tenure = np.random.randint(1, 73, size=N)

# Monthly charges: the customer's monthly bill.
# Range $20–$100. Higher charges increase churn risk.
monthly_charges = np.round(np.random.uniform(20.0, 100.0, size=N), 2)

# Total charges: roughly tenure × monthly rate plus small noise.
# The noise simulates plan changes, discounts, one-time fees, etc.
noise = np.random.normal(0, 50, size=N)
total_charges = np.round(tenure * monthly_charges + noise, 2)
total_charges = np.clip(total_charges, 0, None)  # no negative balances

# Contract type: the single strongest predictor of churn.
# Month-to-month customers have no commitment and churn most.
# Distribution: 60% month-to-month, 25% one year, 15% two year.
contract_choices = np.random.choice(
    ["Month-to-month", "One year", "Two year"],
    size=N,
    p=[0.60, 0.25, 0.15],
)

# Support calls: how many times the customer contacted support.
# High support call volume is a strong churn signal (frustrated customers).
support_calls = np.random.randint(0, 11, size=N)

# --- Churn label derivation ---
# Churn probability is built from a weighted combination of risk factors.
# Each factor contributes a score; the total drives the final probability.
# This mirrors how real churn models work conceptually.

churn_score = np.zeros(N)

# Month-to-month customers are ~2x more likely to churn than one-year,
# and ~4x more likely than two-year contract holders.
churn_score += (contract_choices == "Month-to-month") * 0.35
churn_score += (contract_choices == "One year") * 0.15

# New customers (< 12 months) haven't yet built loyalty/inertia.
churn_score += (tenure < 12) * 0.25

# Frustrated customers (many support calls) often leave.
churn_score += (support_calls > 5) * 0.20

# Price-sensitive segment: high bills without perceived value.
churn_score += (monthly_charges > 70) * 0.15

# Add randomness so the relationship isn't perfectly deterministic —
# real customer behaviour always has an unexplained component.
churn_score += np.random.uniform(0, 0.1, size=N)

# Convert score to binary label with a threshold tuned to hit ~27% churn rate.
churn = (churn_score > 0.60).astype(int)

# --- Assemble and save ---
df = pd.DataFrame({
    "tenure": tenure,
    "monthly_charges": monthly_charges,
    "total_charges": total_charges,
    "contract": contract_choices,
    "support_calls": support_calls,
    "churn": churn,
})

# Save to the data/ directory relative to the project root.
# The script is designed to be run from the project root (python model/generate_data.py).
output_path = os.path.join("data", "churn.csv")
os.makedirs("data", exist_ok=True)
df.to_csv(output_path, index=False)

churn_rate = churn.mean() * 100
print(f"Dataset saved to {output_path}")
print(f"Rows: {len(df)}")
print(f"Churn rate: {churn_rate:.1f}%")
