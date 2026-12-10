# UPI Fraud Detection & Real-Time Risk Monitoring System

A Machine Learning-based UPI Fraud Detection prototype designed to analyse transaction behaviour, identify suspicious patterns, predict potential fraud, and provide explainable transaction risk assessments through an interactive dashboard.

## Project Overview

Digital payment systems have made financial transactions faster and more convenient, but they also introduce risks associated with fraudulent transactions.

This project demonstrates an end-to-end fraud detection workflow using Python, Machine Learning, FastAPI, and Streamlit.

The system evaluates transaction characteristics, identifies unusual behaviour, estimates fraud probability, assigns a risk level, and provides reasons for flagging suspicious transactions.

**Note:** This is a simulated portfolio prototype trained on synthetic transaction data. It is not connected to any real UPI payment network or banking system.

## Project Objectives

- Identify suspicious transaction patterns using statistical techniques.
- Perform anomaly detection using IQR and Isolation Forest.
- Analyse transaction frequency, amount variations, and behavioural indicators.
- Train and evaluate supervised Machine Learning classification models.
- Predict the probability of a transaction being fraudulent.
- Generate explainable risk indicators for suspicious transactions.
- Build a REST API for transaction risk assessment.
- Develop an interactive dashboard for transaction monitoring.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Anomaly Detection | IQR, Isolation Forest |
| Backend | FastAPI |
| Dashboard | Streamlit |
| Model Serialization | Joblib |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Project Workflow

### 1. Data Collection and Preprocessing
- Created a synthetic UPI transaction dataset containing 1,000 records.
- Checked missing values and data consistency.
- Prepared transaction features for statistical analysis and Machine Learning.

### 2. Exploratory Data Analysis
- Analysed transaction amount distributions.
- Investigated transaction frequency and behavioural patterns.
- Examined relationships between transaction characteristics and fraud labels.
- Visualized suspicious transaction indicators.

### 3. Anomaly Detection
Applied two techniques:

- **Interquartile Range (IQR):** Identifies statistical outliers in transaction features.
- **Isolation Forest:** Detects unusual transaction patterns using an unsupervised learning approach.

### 4. Machine Learning Models

Developed and evaluated classification models:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Model evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

The model selection process considers fraud detection performance rather than accuracy alone.

### 5. Fraud Prediction API

Developed a FastAPI backend that accepts transaction information and returns:

- Fraud probability
- Risk score (0–100)
- Risk level (LOW / MEDIUM / HIGH)
- Prediction (NORMAL / POTENTIAL_FRAUD)
- Reasons for flagging
- Recommended action

### 6. Interactive Dashboard

Developed a Streamlit dashboard to provide an interface for entering transaction details and viewing risk assessment results.

The dashboard is designed to support transaction-level analysis and monitoring.

## Transaction Risk Indicators

The prototype evaluates features such as:

- Transaction amount
- Average transaction amount over the last 30 days
- IP risk score
- Location mismatch
- Failed payment attempts
- Transaction frequency
- Time since previous transaction
- Beneficiary account age
- Account age
- Device changes
- Collect request and QR payment indicators

## Project Structure

```text
UPI-Fraud-Detection/
│
├── main.py
├── streamlit_app.py
├── requirements.txt
├── upi_fraud_model.joblib
├── README.md
├── .gitignore
│
└── notebooks/
    └── Fraud Transaction analysis.ipynb
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/jaydeepG06/UPI-Fraud-Detection.git
```

### 2. Navigate to the project directory

```bash
cd UPI-Fraud-Detection
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the FastAPI backend

```bash
uvicorn main:app --reload
```

Open the API documentation:

http://127.0.0.1:8000/docs

### 5. Run the Streamlit dashboard

Open another terminal in the project directory and execute:

```bash
streamlit run streamlit_app.py
```

The dashboard will open in your browser.

## Model Limitations

- The dataset is synthetic and does not represent actual banking transactions.
- Model performance on synthetic data may not reflect performance on real-world transactions.
- The current prototype uses supplied transaction-history indicators rather than retrieving actual historical customer transaction records.
- Risk explanations are based on configured indicators and are not proof of fraudulent activity.
- The system is intended for demonstration, experimentation, and portfolio purposes.

## Future Improvements

- Integrate persistent transaction history using a database.
- Calculate customer-specific rolling transaction averages.
- Implement SHAP-based model explanations.
- Integrate anomaly detection into the real-time prediction pipeline.
- Add transaction history and alert management.
- Improve model validation using realistic, time-ordered transaction data.
- Deploy the dashboard and API to cloud hosting.

## Author

**Joydeep Ghanti**

Aspiring Data Analyst | Machine Learning Enthusiast

GitHub: https://github.com/jaydeepG06

---

*This project is developed for educational and portfolio demonstration purposes.*
