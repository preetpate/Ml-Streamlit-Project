import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Predictor", page_icon="??")

model = joblib.load("churn_model.pkl")

st.title("Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave.")

with st.form("customer_form"):
    tenure = st.number_input("Tenure (months)", 1, 72, 12)
    monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 75.0)
    total_charges = st.number_input("Total Charges", 0.0, 10000.0, 900.0)

    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Credit card", "Bank transfer", "Mailed check"
    ])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    support_calls = st.number_input("Support Calls", 0, 20, 2)

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    customer = pd.DataFrame([{
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "contract": contract,
        "internet_service": internet_service,
        "tech_support": tech_support,
        "payment_method": payment_method,
        "paperless_billing": paperless_billing,
        "support_calls": support_calls
    }])

    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]

    if prediction == 1:
        st.error("Customer is likely to churn!")
    else:
        st.success("Customer is likely to stay!")

    st.metric("Churn Probability", f"{probability:.2%}")
