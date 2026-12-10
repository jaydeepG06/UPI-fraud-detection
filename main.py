
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from pathlib import Path
import joblib

MODEL_PATH = Path("upi_fraud_model.joblib")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found at: {MODEL_PATH.resolve()}"
    )

model_package = joblib.load(MODEL_PATH)

model = model_package["model"]
FEATURES = model_package["features"]
MODEL_NAME = model_package["model_name"]

print("Model loaded successfully:", MODEL_NAME)
# --------------------------------------------------
# 1. INITIALISE FASTAPI
# --------------------------------------------------

app = FastAPI(
    title="UPI Fraud Detection API",
    description="Real-time UPI transaction fraud risk assessment",
    version="1.0.0"
)

# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

MODEL_PATH = Path("upi_fraud_model.joblib")
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model_package = joblib.load(MODEL_PATH)

model = model_package["model"]
FEATURES = model_package["features"]
MODEL_NAME = model_package["model_name"]

# --------------------------------------------------
# 3. DEFINE INCOMING TRANSACTION FORMAT
# --------------------------------------------------

class Transaction(BaseModel):

    transaction_amount_inr: float = Field(gt=0)

    avg_transaction_amount_30d_inr: float = Field(gt=0)

    ip_risk_score_0_100: float = Field(ge=0, le=100)

    location_mismatch_flag: int = Field(ge=0, le=1)

    failed_attempts_last_24h: int = Field(ge=0)

    failed_attempts_last_1h: int = Field(ge=0)

    transactions_last_24h: int = Field(ge=0)

    minutes_since_previous_transaction: float = Field(ge=0)

    beneficiary_age_days: int = Field(ge=0)

    account_age_days: int = Field(ge=0)

    device_changed_last_7d: int = Field(ge=0, le=1)

    collect_request_flag: int = Field(ge=0, le=1)

    qr_payment_flag: int = Field(ge=0, le=1)


# --------------------------------------------------
# 4. HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "UPI Fraud Detection API is running",
        "model": MODEL_NAME,
        "status": "active"
    }


# --------------------------------------------------
# 5. FEATURE ENGINEERING
# --------------------------------------------------

def create_features(transaction):

    row = transaction.model_dump()

    amount = row["transaction_amount_inr"]

    average = row["avg_transaction_amount_30d_inr"]

    row["amount_ratio"] = amount / average

    row["amount_deviation_pct"] = (
        (amount - average) / average
    ) * 100

    # Preserve exactly the feature order used in training
    input_data = pd.DataFrame(
        [row],
        columns=FEATURES
    )

    return input_data, row


# --------------------------------------------------
# 6. EXPLAINABLE RISK INDICATORS
# --------------------------------------------------

def generate_reasons(row):

    reasons = []

    if row["amount_ratio"] > 2:

        reasons.append(
            "Transaction amount is more than twice "
            "the supplied 30-day average."
        )

    if row["ip_risk_score_0_100"] >= 70:

        reasons.append(
            "High IP risk score."
        )

    if row["location_mismatch_flag"] == 1:

        reasons.append(
            "Transaction location mismatch detected."
        )

    if row["failed_attempts_last_1h"] >= 2:

        reasons.append(
            "Multiple failed attempts within the last hour."
        )

    if row["failed_attempts_last_24h"] > 3:

        reasons.append(
            "More than three failed attempts in the last 24 hours."
        )

    if row["device_changed_last_7d"] == 1:

        reasons.append(
            "Device changed within the last seven days."
        )

    if row["beneficiary_age_days"] <= 7:

        reasons.append(
            "Beneficiary is relatively new."
        )

    if row["transactions_last_24h"] >= 8:

        reasons.append(
            "Unusually high transaction frequency."
        )

    return reasons


# --------------------------------------------------
# 7. REAL-TIME PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict_fraud(transaction: Transaction):

    try:

        # Create model input
        input_data, row = create_features(transaction)

        # Predict probability of fraud
        fraud_probability = float(
            model.predict_proba(input_data)[0][1]
        )

        # Convert probability into a percentage
        risk_score = round(
            fraud_probability * 100,
            2
        )

        # Initial demonstration threshold
        prediction = int(
            fraud_probability >= 0.50
        )

        # Risk category
        if risk_score < 30:

            risk_level = "LOW"

        elif risk_score < 70:

            risk_level = "MEDIUM"

        else:

            risk_level = "HIGH"

        # Explainable indicators
        reasons = generate_reasons(row)

        # Recommended action
        if prediction == 1:

            action = "FLAG_FOR_ADDITIONAL_VERIFICATION"

        else:

            action = "NO_MODEL_ALERT"

        return {

            "model": MODEL_NAME,

            "fraud_probability": round(
                fraud_probability, 4
            ),

            "risk_score": risk_score,

            "risk_level": risk_level,

            "prediction": (
                "POTENTIAL_FRAUD"
                if prediction == 1
                else "GENUINE"
            ),

            "reasons": reasons,

            "recommended_action": action

        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
