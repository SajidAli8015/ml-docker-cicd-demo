"""
main.py — FastAPI prediction service for customer churn.

This API sits between the trained ML model (stored as .pkl artifacts) and
the Streamlit frontend. Its role in the pipeline:
  1. Load model artifacts once at startup (fast inference, no cold load per request)
  2. Validate incoming customer feature data via Pydantic
  3. Run the preprocessing + prediction pipeline
  4. Return a structured prediction response with risk classification

Endpoints:
  GET  /        — API info
  GET  /health  — Docker/orchestrator health probe
  POST /predict — churn prediction
"""

import logging
import os
import pickle
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Configure logging so every prediction request is traceable in container logs.
# In production, these logs are collected by log aggregators (Datadog, Loki, etc.).
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Churn Prediction API",
    description="Predicts customer churn probability using a RandomForest classifier.",
    version="1.0.0",
)

# CORS middleware allows the Streamlit frontend (running on a different port /
# origin) to call this API from a browser. Without it, browsers block
# cross-origin requests. "allow_origins=['*']" is fine for a demo; in
# production you'd restrict to specific frontend domains.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load artifacts at MODULE LEVEL (startup), not inside the endpoint ---
# Loading once at startup means:
#   - First request is just as fast as the thousandth request
#   - No disk I/O or deserialisation overhead per prediction
#   - Container fails loudly at boot if artifacts are missing (fail-fast)
artifacts_dir = Path("model/artifacts")

try:
    with open(artifacts_dir / "churn_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(artifacts_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(artifacts_dir / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    model_loaded = True
    logger.info("Model artifacts loaded successfully from %s", artifacts_dir)
except FileNotFoundError as e:
    logger.error("Could not load model artifacts: %s", e)
    model_loaded = False


# --- Input schema ---
class CustomerFeatures(BaseModel):
    """Validated input for a single customer prediction request."""

    # ge / le set inclusive lower and upper bounds on each field.
    # Pydantic enforces these automatically and returns HTTP 422 if violated —
    # no manual validation code needed.
    tenure: int = Field(..., ge=0, le=72, description="Months as a customer (0–72)")
    monthly_charges: float = Field(..., ge=0.0, le=200.0, description="Monthly bill in USD")
    total_charges: float = Field(..., ge=0.0, description="Cumulative charges in USD")
    # contract is pre-encoded: 0=Month-to-month, 1=One year, 2=Two year
    # (matching the LabelEncoder's alphabetical ordering from training)
    contract: int = Field(..., ge=0, le=2, description="Contract type: 0=Month-to-month, 1=One year, 2=Two year")
    support_calls: int = Field(..., ge=0, le=20, description="Number of support calls made")


# --- Endpoints ---

@app.get("/")
def root():
    """API entry point — useful for a quick sanity check."""
    return {
        "message": "Churn Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health")
def health(response: Response):
    if not model_loaded:
        # Tell Docker this container is NOT ready
        # 503 = "Service Unavailable"
        response.status_code = 503
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "error": "Model artifacts failed to load"
        }

    return {
        "status": "ok",
        "model_loaded": True
    }


@app.post("/predict")
def predict(features: CustomerFeatures):
    """
    Predict churn probability for a single customer.

    Applies the same preprocessing as training (scaling) then runs inference.
    Returns a probability, binary label, risk tier, and human-readable confidence.
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded")

    # Assemble feature vector in the same column order used during training.
    # Order matters: the scaler was fitted on [tenure, monthly_charges,
    # total_charges, contract, support_calls].
    feature_vector = np.array([[
        features.tenure,
        features.monthly_charges,
        features.total_charges,
        features.contract,
        features.support_calls,
    ]])

    # Apply the fitted scaler — transforms raw values to zero-mean, unit-variance.
    scaled = scaler.transform(feature_vector)

    # predict_proba returns [[prob_no_churn, prob_churn]]; we want column 1.
    churn_probability = float(model.predict_proba(scaled)[0][1])
    churn_label = bool(model.predict(scaled)[0])

    # Risk thresholds chosen to give actionable business tiers:
    #   High   (≥ 0.70): immediate intervention recommended
    #   Medium (≥ 0.40): monitor and offer retention incentive
    #   Low    (< 0.40): low priority, standard engagement
    if churn_probability >= 0.70:
        risk_level = "High"
    elif churn_probability >= 0.40:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    logger.info(
        "Prediction — tenure=%d, charges=%.2f, contract=%d, calls=%d → "
        "churn=%s, prob=%.4f, risk=%s",
        features.tenure,
        features.monthly_charges,
        features.contract,
        features.support_calls,
        churn_label,
        churn_probability,
        risk_level,
    )

    return {
        "churn": churn_label,
        "churn_probability": round(churn_probability, 4),
        "risk_level": risk_level,
        "confidence": f"{churn_probability * 100:.1f}%",
    }
