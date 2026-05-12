"""
app.py — Streamlit frontend for the Customer Churn Predictor.

Provides a simple web UI that collects customer feature inputs and sends them
to the FastAPI backend for inference. The result is displayed with colour-coded
risk indicators and a recommendation message.

This is a portfolio project — the UI keeps things simple and clear to
demonstrate the end-to-end Docker + CI/CD pipeline rather than UI complexity.
"""

import os
import requests
import streamlit as st

# API_URL comes from an environment variable so the same Docker image works
# in every environment without rebuilding:
#   - Locally via docker-compose: API_URL=http://backend:8000
#   - In production:              same (containers share a Docker network)
#   - Developer machine (no Docker): API_URL=http://localhost:8000
# This pattern is 12-factor app principle III: store config in the environment.
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="🔄",
    layout="wide",
)


# --- Main area ---
st.title("🔄 Customer Churn Predictor")
st.subheader("Enter customer details to predict churn risk")

# Two-column input layout for a cleaner form
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider(
        "Tenure (months)",
        min_value=0, max_value=72, value=12,
        help="How long the customer has been with the company",
    )
    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0, max_value=200.0, value=50.0, step=1.0,
    )
    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0, value=float(tenure * monthly_charges), step=10.0,
    )

with col2:
    # Contract encoding must match the LabelEncoder used during training.
    # LabelEncoder sorts alphabetically: Month-to-month→0, One year→1, Two year→2
    contract_display = st.selectbox(
        "Contract Type",
        options=["Month-to-month", "One year", "Two year"],
    )
    contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
    contract_encoded = contract_map[contract_display]

    support_calls = st.slider(
        "Support Calls",
        min_value=0, max_value=20, value=2,
        help="Number of times the customer contacted support",
    )

# --- Prediction ---
if st.button("🔍 Predict Churn", type="primary"):
    payload = {
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "contract": contract_encoded,
        "support_calls": support_calls,
    }

    # Handle connection errors explicitly — the backend container may still
    # be starting up, or the user may be running the frontend standalone.
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()

        # --- Results display ---
        st.divider()
        st.subheader("Prediction Result")

        prob_pct = result["churn_probability"] * 100
        risk = result["risk_level"]

        st.metric(
            label="Churn Probability",
            value=f"{prob_pct:.1f}%",
        )

        # Colour-coded risk indicator with emoji
        risk_display = {
            "High":   "🔴 High Risk",
            "Medium": "🟡 Medium Risk",
            "Low":    "🟢 Low Risk",
        }
        st.markdown(f"### Risk Level: {risk_display[risk]}")

        # Recommendation message matching risk tier
        if risk == "High":
            st.error(
                "⚠️ **Immediate action recommended.** "
                "This customer is very likely to churn. "
                "Consider a proactive retention offer or account review."
            )
        elif risk == "Medium":
            st.warning(
                "🔔 **Monitor closely.** "
                "There is a moderate churn risk. "
                "A targeted incentive or check-in call may prevent churn."
            )
        else:
            st.success(
                "✅ **Low risk.** "
                "This customer shows strong retention signals. "
                "Standard engagement is sufficient."
            )

    except requests.exceptions.ConnectionError:
        st.error(
            "❌ Cannot connect to backend. "
            f"Make sure the API is running at {API_URL}."
        )
    except requests.exceptions.Timeout:
        st.error("❌ Request timed out. The backend may be starting up — try again in a moment.")
    except requests.exceptions.HTTPError as e:
        st.error(f"❌ API error: {e}")
