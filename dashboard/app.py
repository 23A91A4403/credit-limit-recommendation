import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

st.set_page_config(page_title="Credit Limit Recommendation", layout="wide")

st.title("💳 Credit Limit Recommendation System")

# Load data
df = pd.read_csv("../data/credit_card.csv")

# Feature engineering
df["credit_utilization"] = df["BALANCE"] / df["CREDIT_LIMIT"]
df["payment_ratio"] = df["PAYMENTS"] / df["MINIMUM_PAYMENTS"]
df["installment_ratio"] = df["INSTALLMENTS_PURCHASES"] / df["PURCHASES"]
df["cash_advance_ratio"] = df["CASH_ADVANCE"] / df["CREDIT_LIMIT"]
df["spending_activity"] = df["PURCHASES"] / df["TENURE"]

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(df.median(numeric_only=True), inplace=True)

features = [
    "credit_utilization",
    "payment_ratio",
    "installment_ratio",
    "cash_advance_ratio",
    "spending_activity"
]

X = df[features]
y = df["CREDIT_LIMIT"]

# Train model
model = XGBRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model.fit(X, y)

# Sidebar
st.sidebar.header("Customer Selection")
customer_index = st.sidebar.slider(
    "Select Customer Index",
    min_value=0,
    max_value=len(df) - 1,
    value=0
)

customer = X.iloc[[customer_index]]

# Prediction
predicted_limit = model.predict(customer)[0]

# Display
st.subheader("📊 Customer Information")
st.write(df.iloc[customer_index])

st.subheader("✅ Recommended Credit Limit")
st.metric(
    label="Predicted Credit Limit",
    value=f"{predicted_limit:,.0f}"
)

st.subheader("ℹ️ Model Explanation")
st.write(
    "The recommendation is based on customer credit utilization, repayment behavior, "
    "installment usage, cash advance dependency, and overall spending activity."
)
