
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from datetime import datetime

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="UPI Fraud Intelligence",
    page_icon="🛡️",
    layout="wide"
)

API_URL ="https://upi-fraud-detection-y6gy.onrender.com/predict"

# -----------------------------------
# SESSION HISTORY
# -----------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------------
# DASHBOARD HEADER
# -----------------------------------

st.title("🛡️ UPI Fraud Intelligence Dashboard")

st.caption(
    "Machine Learning Based Transaction Risk Monitoring System"
)

st.info(
    "This is a simulated fraud-detection prototype. "
    "Predictions are based on your trained synthetic-data model."
)

# -----------------------------------
# SIDEBAR - TRANSACTION INPUT
# -----------------------------------

st.sidebar.header("Transaction Details")

with st.sidebar.form("transaction_form"):

    amount = st.number_input(
        "Transaction Amount (₹)",
        min_value=1.0,
        value=500.0
    )

    avg_amount = st.number_input(
        "Average Amount - Last 30 Days (₹)",
        min_value=1.0,
        value=600.0
    )

    ip_risk = st.slider(
        "IP Risk Score",
        min_value=0,
        max_value=100,
        value=10
    )

    location_mismatch = st.selectbox(
        "Location Mismatch",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    failed_24h = st.number_input(
        "Failed Attempts - Last 24 Hours",
        min_value=0,
        value=0,
        step=1
    )

    failed_1h = st.number_input(
        "Failed Attempts - Last 1 Hour",
        min_value=0,
        value=0,
        step=1
    )

    transactions_24h = st.number_input(
        "Transactions - Last 24 Hours",
        min_value=0,
        value=2,
        step=1
    )

    previous_transaction = st.number_input(
        "Minutes Since Previous Transaction",
        min_value=0.0,
        value=240.0
    )

    beneficiary_age = st.number_input(
        "Beneficiary Age (Days)",
        min_value=0,
        value=180,
        step=1
    )

    account_age = st.number_input(
        "Account Age (Days)",
        min_value=0,
        value=900,
        step=1
    )

    device_changed = st.selectbox(
        "Device Changed in Last 7 Days",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    collect_request = st.selectbox(
        "Collect Request",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    qr_payment = st.selectbox(
        "QR Payment",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    submitted = st.form_submit_button(
        "Analyse Transaction",
        use_container_width=True
    )

# -----------------------------------
# SEND TRANSACTION TO FASTAPI
# -----------------------------------

if submitted:

    payload = {
        "transaction_amount_inr": amount,
        "avg_transaction_amount_30d_inr": avg_amount,
        "ip_risk_score_0_100": ip_risk,
        "location_mismatch_flag": location_mismatch,
        "failed_attempts_last_24h": failed_24h,
        "failed_attempts_last_1h": failed_1h,
        "transactions_last_24h": transactions_24h,
        "minutes_since_previous_transaction": previous_transaction,
        "beneficiary_age_days": beneficiary_age,
        "account_age_days": account_age,
        "device_changed_last_7d": device_changed,
        "collect_request_flag": collect_request,
        "qr_payment_flag": qr_payment
    }

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=15
        )

        response.raise_for_status()

        result = response.json()

        record = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "amount": amount,
            "fraud_probability": float(result["fraud_probability"]),
            "risk_score": float(result["risk_score"]),
            "risk_level": result["risk_level"],
            "prediction": result["prediction"],
            "reasons": result.get("reasons", []),
            "recommended_action": result.get(
                "recommended_action", "Review manually"
            )
        }

        st.session_state.history.append(record)

        st.session_state.latest_result = record

        st.success("Transaction analysed successfully!")

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Start your API server in Jupyter first."
        )

    except requests.exceptions.RequestException as error:
        st.error(f"API request failed: {error}")

    except (KeyError, ValueError, TypeError) as error:
        st.error(f"Unexpected API response: {error}")

# -----------------------------------
# LATEST TRANSACTION RESULT
# -----------------------------------

st.header("Transaction Risk Assessment")

if "latest_result" in st.session_state:

    result = st.session_state.latest_result

    probability = result["fraud_probability"]

    # Accommodate either 0-1 or 0-100 probability formats
    probability_pct = (
        probability * 100 if probability <= 1 else probability
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Fraud Probability",
        f"{probability_pct:.2f}%"
    )

    col2.metric(
        "Risk Score",
        f"{result['risk_score']:.2f}/100"
    )

    col3.metric(
        "Risk Level",
        result["risk_level"]
    )

    col4.metric(
        "Transaction Amount",
        f"₹{result['amount']:,.2f}"
    )

    if result["risk_level"].upper() == "HIGH":
        st.error("🚨 POTENTIAL HIGH-RISK TRANSACTION")

    elif result["risk_level"].upper() == "MEDIUM":
        st.warning("⚠️ MEDIUM-RISK TRANSACTION")

    else:
        st.success("✅ LOW-RISK TRANSACTION")

    st.subheader("Model Prediction")
    st.write(result["prediction"])

    st.subheader("Reasons for Flagging")

    if result["reasons"]:
        for reason in result["reasons"]:
            st.markdown(f"- {reason}")
    else:
        st.write("No rule-based warning was returned.")

    st.subheader("Recommended Action")
    st.info(result["recommended_action"])

else:
    st.info(
        "Enter transaction details in the sidebar "
        "and click Analyse Transaction."
    )

# -----------------------------------
# TRANSACTION MONITORING
# -----------------------------------

st.divider()
st.header("Transaction Monitoring")

if st.session_state.history:

    history_df = pd.DataFrame(
        st.session_state.history
    )

    total = len(history_df)

    fraud_count = (
        history_df["prediction"]
        .astype(str)
        .str.upper()
        .str.contains("FRAUD")
        .sum()
    )

    genuine_count = total - fraud_count

    avg_risk = history_df["risk_score"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Transactions Analysed", total)
    col2.metric("Predicted Fraud", int(fraud_count))
    col3.metric("Predicted Genuine", int(genuine_count))
    col4.metric("Average Risk Score", f"{avg_risk:.2f}")

    # -----------------------------------
    # RISK DISTRIBUTION
    # -----------------------------------

    st.subheader("Risk Level Distribution")

    risk_counts = (
        history_df["risk_level"]
        .value_counts()
        .rename_axis("Risk Level")
        .reset_index(name="Transactions")
    )

    fig_risk = px.pie(
        risk_counts,
        names="Risk Level",
        values="Transactions",
        hole=0.45,
        title="Distribution of Predicted Risk Levels"
    )

    st.plotly_chart(fig_risk, use_container_width=True)

    # -----------------------------------
    # TRANSACTION RISK SCORES
    # -----------------------------------

    st.subheader("Transaction Risk Scores")

    fig_scores = px.bar(
        history_df,
        x="time",
        y="risk_score",
        color="risk_level",
        hover_data=["amount", "prediction"],
        title="Risk Score by Submitted Transaction",
        labels={
            "time": "Analysis Time",
            "risk_score": "Risk Score",
            "amount": "Amount (₹)"
        }
    )

    fig_scores.update_layout(
        yaxis_range=[0, 100]
    )

    st.plotly_chart(fig_scores, use_container_width=True)

    # -----------------------------------
    # FLAGGING REASONS
    # -----------------------------------

    st.subheader("Frequently Reported Risk Indicators")

    all_reasons = []

    for reasons in history_df["reasons"]:
        all_reasons.extend(reasons)

    if all_reasons:

        reason_df = (
            pd.Series(all_reasons)
            .value_counts()
            .reset_index()
        )

        reason_df.columns = ["Reason", "Occurrences"]

        fig_reasons = px.bar(
            reason_df,
            x="Occurrences",
            y="Reason",
            orientation="h",
            title="Rule-Based Risk Indicators"
        )

        st.plotly_chart(
            fig_reasons,
            use_container_width=True
        )

    # -----------------------------------
    # TRANSACTION TABLE
    # -----------------------------------

    st.subheader("Transaction Analysis History")

    display_df = history_df.drop(columns=["reasons"])

    st.dataframe(
        display_df,
        use_container_width=True
    )

    csv_data = history_df.to_csv(index=False)

    st.download_button(
        "Download Transaction Report (CSV)",
        data=csv_data,
        file_name="upi_fraud_analysis_report.csv",
        mime="text/csv"
    )

else:
    st.info(
        "No transactions have been analysed in this dashboard session yet. "
        "Submit transactions to populate the charts."
    )

# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "UPI Fraud Detection | Portfolio Prototype | "
    "Predictions are not proof of fraud."
)
